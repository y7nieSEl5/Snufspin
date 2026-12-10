use burn::{
    prelude::*,
    tensor::activation::{sigmoid, softmax},
};
use serde_json::{Value, json};

use crate::{
    Decoded, category,
    data::{Detection, Example, STROKES, detection_frames},
    error_summary,
    geometry::{Vec3, norm, sub, turn_point},
    model::{Batch, Normalization, ShotModel},
    motion::{FlightKind, sample_node_path, tensor, values},
    ray_spline::{
        CONTROLS, Controls, FitGrid, Settings, Span, reliable_evidence, sample, support,
        vertical_acceleration_rmse,
    },
    two_arc::{self, RefineInput, SharedFit},
};

#[derive(Clone, Copy)]
pub(super) struct Curve {
    span: Span,
    controls: Controls,
}

impl Curve {
    pub(super) fn at(&self, t: f32) -> (Vec3, Vec3) {
        sample(&self.controls, t, self.span)
    }

    fn contains(&self, t: f32) -> bool {
        (self.span.0..=self.span.1).contains(&t)
    }
}

pub struct Inference {
    depth: Vec<f32>,
    confidence: Vec<f32>,
    supported: Result<Curve, &'static str>,
    raw: Option<Curve>,
    oracle: Option<Curve>,
    spin: [f32; 2],
    stroke: [f32; STROKES.len()],
    rebound: Option<Rebound>,
}

impl Inference {
    pub fn spin_features(
        &self,
        input: &crate::data::ShotInput,
        settings: Settings,
    ) -> Option<crate::spin_class::Features> {
        use crate::spin_class::{Features, image_arc};
        let pre: Vec<_> = input
            .detections
            .iter()
            .zip(&self.confidence)
            .filter(|(_, w)| **w >= settings.confidence)
            .map(|(d, _)| d)
            .collect();
        if pre.len() < 4 || pre.last()?.time_s - pre.first()?.time_s < 0.10 {
            return None;
        }
        let mut incoming = image_arc(&pre, input, 8);
        incoming.extend(self.spin);
        let rb = self.rebound.as_ref();
        let post: Vec<_> = input
            .outgoing_detections
            .iter()
            .filter(|d| {
                rb.is_some_and(|r| {
                    r.selected_times
                        .binary_search_by(|t| t.total_cmp(&d.time_s))
                        .is_ok()
                })
            })
            .collect();
        let rebound = (post.len() >= 4 && post.last()?.time_s - post.first()?.time_s >= 0.045)
            .then(|| image_arc(&post, input, 4));
        let fit = rb.and_then(|r| r.fit.as_ref().ok());
        let velocities = fit.map(|f| {
            let vi = f.incoming_velocity_m_s;
            let vo = f.outgoing_velocity_m_s;
            let h = vi[0].hypot(vi[1]);
            let denom = h.max(1e-6);
            vec![
                h,
                vi[2],
                (vi[0] * vo[0] + vi[1] * vo[1]) / denom,
                (vi[0] * vo[1] - vi[1] * vo[0]) / denom,
                vo[2],
            ]
        });
        Some(Features {
            incoming,
            rebound,
            velocities,
            speed_supported: fit.is_some_and(|f| f.outgoing_speed_supported),
        })
    }
}

struct Rebound {
    fit: Result<SharedFit, &'static str>,
    measured: usize,
    selected: usize,
    span_s: f32,
    selected_times: Vec<f32>,
    estimates: Vec<(f32, f32, f32)>,
}

pub fn predict(
    model: &ShotModel,
    examples: &[Example],
    normalization: &Normalization,
    settings: Settings,
    device: &Device,
    diagnose: bool,
) -> Vec<Inference> {
    let selected: Vec<_> = examples
        .iter()
        .map(|ex| {
            let input = &ex.input;
            input.bounce.map(|mark| {
                two_arc::select(
                    &input.outgoing_detections[input.rebound_range()],
                    mark.time_s,
                    input.camera.image_size_px[0],
                    two_arc::cadence(&input.detections),
                )
            })
        })
        .collect();
    let prepared = selected
        .iter()
        .any(|s| s.as_ref().is_some_and(Vec::is_empty))
        .then(|| {
            let mut prepared = examples.to_vec();
            for (ex, selected) in prepared.iter_mut().zip(&selected) {
                if selected.as_ref().is_some_and(Vec::is_empty) {
                    ex.input.outgoing_detections.clear();
                }
            }
            prepared
        });
    let batch = Batch::with_ray_inputs(
        prepared.as_deref().unwrap_or(examples),
        FlightKind::RaySpline,
        model.ray_inputs(),
        device,
    );
    let prediction = model.forward(&batch);
    let ray = prediction.ray.unwrap();
    let confidence = sigmoid(ray.confidence_logit);
    let [count, tokens] = confidence.dims();
    let depth = values(ray.depth_m.clone());
    let weights = values(confidence.clone());
    let spin = values(normalization.spin(prediction.spin));
    let strokes = values(softmax(prediction.stroke_logits, 1));
    let candidates = batch.ray_candidates(ray.depth_m);
    let origins = batch.camera_origins();
    let supported: Vec<_> = examples
        .iter()
        .enumerate()
        .map(|(i, example)| support(&example.input, &weights[i * tokens..], settings))
        .collect();
    let fit = |spans: &[Option<Span>], confidence: Tensor<2>| -> Vec<Option<Curve>> {
        let grid = FitGrid::new(examples, spans, tokens, device);
        court_curves(
            examples,
            spans,
            grid.solve(candidates.clone(), confidence, settings.jerk) + origins.clone(),
        )
    };
    let supported_curves = if supported.iter().any(Result::is_ok) {
        fit(
            &supported.iter().map(|s| s.ok()).collect::<Vec<_>>(),
            confidence.clone(),
        )
    } else {
        vec![None; count]
    };
    let (raw, oracle) = if diagnose {
        let spans: Vec<_> = examples.iter().map(|ex| ex.input.span()).collect();
        let mut masks = vec![0.; count * tokens];
        for (i, example) in examples.iter().enumerate() {
            if let Some(labels) = example
                .ray_truth
                .as_ref()
                .and_then(|truth| truth.clean.as_ref())
            {
                for (j, &clean) in labels.iter().enumerate() {
                    masks[i * tokens + j] = f32::from(clean);
                }
            }
        }
        (
            fit(&spans, confidence),
            fit(&spans, tensor(masks, [count, tokens], device)),
        )
    } else {
        (vec![None; count], vec![None; count])
    };
    (0..count)
        .map(|i| {
            let end = i * tokens + examples[i].input.detections.len();
            let incoming = supported[i].and_then(|_| supported_curves[i].ok_or("nonfinite_curve"));
            let input = &examples[i].input;
            let spin = spin[i * 2..(i + 1) * 2].try_into().unwrap();
            let rebound = selected[i].as_ref().map(|indices| {
                let observed = &input.outgoing_detections[input.rebound_range()];
                let encoded = if indices.is_empty() { &[] } else { observed };
                let estimates = encoded
                    .iter()
                    .zip(&depth[end..])
                    .zip(&weights[end..])
                    .map(|((d, &depth), &confidence)| (d.time_s, depth, confidence))
                    .collect();
                let (mut used, confidence): (Vec<_>, Vec<_>) = indices
                    .iter()
                    .filter_map(|&j| {
                        (weights[end + j] >= settings.confidence)
                            .then(|| (observed[j].clone(), weights[end + j]))
                    })
                    .unzip();
                let span = |points: &[Detection]| {
                    points
                        .first()
                        .zip(points.last())
                        .map_or(0., |(a, b)| b.time_s - a.time_s)
                };
                let refine = |used: &[Detection], confidence: &[f32]| {
                    if used.len() < 4 || span(used) < 0.045 {
                        Err("insufficient_outgoing_evidence")
                    } else {
                        incoming
                            .and_then(|curve| {
                                two_arc::fit(&RefineInput {
                                    camera: &input.camera,
                                    span: curve.span,
                                    controls: curve.controls,
                                    incoming: &input.detections,
                                    incoming_confidence: &weights[i * tokens..end],
                                    outgoing: used,
                                    outgoing_confidence: confidence,
                                    mark: input.bounce.unwrap(),
                                    spin,
                                })
                            })
                            .and_then(|fit| {
                                (fit.outgoing_rms_px
                                    <= f64::from((input.camera.image_size_px[0] / 240.).max(3.)))
                                .then_some(fit)
                                .ok_or("outgoing_reprojection_error")
                            })
                    }
                };
                let mut fit = refine(&used, &confidence);
                let full = &input.outgoing_detections[input.rebound_range_for(0.300)];
                // Later points are geometric observations only: no untrained long-window
                // encoder tokens or invented neural confidence values are introduced.
                if used.len() >= 4 && span(&used) >= 0.045 && full.len() > observed.len() {
                    let cadence = two_arc::cadence(&input.detections);
                    let trusted: Vec<_> = indices
                        .iter()
                        .copied()
                        .filter(|&j| weights[end + j] >= settings.confidence)
                        .collect();
                    let extended =
                        two_arc::extend(full, &trusted, input.camera.image_size_px[0], cadence);
                    let mut longer = used.clone();
                    let mut longer_weights = confidence.clone();
                    for j in extended.into_iter().filter(|&j| j >= observed.len()) {
                        if full[j].time_s - longer.last().unwrap().time_s > 2.05 * cadence {
                            break;
                        }
                        longer.push(full[j].clone());
                        longer_weights.push(1.); // Equal geometric weight; not model confidence.
                    }
                    if span(&longer) >= span(&used) + 0.045 {
                        if let Ok(extended_fit) = refine(&longer, &longer_weights) {
                            fit = Ok(extended_fit);
                            used = longer;
                        }
                    }
                }
                Rebound {
                    fit,
                    measured: full.len(),
                    selected: used.len(),
                    span_s: span(&used),
                    selected_times: used.iter().map(|d| d.time_s).collect(),
                    estimates,
                }
            });
            Inference {
                depth: depth[i * tokens..end].to_vec(),
                confidence: weights[i * tokens..end].to_vec(),
                supported: incoming,
                raw: raw[i],
                oracle: oracle[i],
                spin,
                stroke: strokes[i * STROKES.len()..(i + 1) * STROKES.len()]
                    .try_into()
                    .unwrap(),
                rebound,
            }
        })
        .collect()
}

pub(super) fn court_curves(
    examples: &[Example],
    spans: &[Option<Span>],
    controls: Tensor<3>,
) -> Vec<Option<Curve>> {
    let controls = values(controls);
    spans
        .iter()
        .enumerate()
        .map(|(i, span)| {
            let span = (*span)?;
            let points = &controls[i * CONTROLS * 3..(i + 1) * CONTROLS * 3];
            if !points.iter().all(|x| x.is_finite()) {
                return None;
            }
            let controls = std::array::from_fn(|j| {
                let point = points[j * 3..(j + 1) * 3].try_into().unwrap();
                if examples[i].input.camera.opposite_end() {
                    turn_point(point)
                } else {
                    point
                }
            });
            Some(Curve { span, controls })
        })
        .collect()
}

pub(super) fn speed(positions: &[Vec3], elapsed: f32) -> f32 {
    positions
        .windows(2)
        .map(|w| norm(sub(w[1], w[0])))
        .sum::<f32>()
        * 3.6
        / elapsed
}

pub fn output(example: &Example, decoded: &Inference, joint: bool, settings: Settings) -> Value {
    let input = &example.input;
    let frames = if input.score_frames.is_empty() {
        detection_frames(input)
    } else {
        input.score_frames.clone()
    };
    let mut samples = Vec::new();
    let mut path = Vec::new();
    let mut reported_speed = None;
    let mut reason = decoded.supported.err();
    let shared = decoded.rebound.as_ref().and_then(|r| r.fit.as_ref().ok());
    if let Ok(mut curve) = decoded.supported {
        if let Some(fit) = shared {
            curve.controls = fit.controls;
        }
        let mut first = None;
        let mut last = None;
        for frame in frames.iter().filter(|f| curve.contains(f.time_s)) {
            let time = frame.time_s;
            let (p, v) = curve.at(time);
            let observed = input
                .detections
                .binary_search_by(|d| d.time_s.total_cmp(&time))
                .is_ok_and(|i| decoded.confidence[i] >= settings.confidence);
            samples.push(json!({"frame":frame.frame,"time_s":time,"x_m":p[0],"y_m":p[1],"z_m":p[2],
                "velocity_m_s":v,"provenance":if observed {"detection_supported"} else {"inferred"}}));
            path.push(p);
            first.get_or_insert(time);
            last = Some(time);
        }
        if let (Some(start), Some(end)) = (first, last)
            && start < end
        {
            reported_speed = Some(json!({
                "average_speed_kmh":speed(&path, end-start),"start_s":start,"end_s":end
            }));
        } else {
            reason = Some("insufficient_supported_frame_timestamps");
            samples.clear();
        }
    }
    let candidates: Vec<_> = input.detections.iter().zip(&decoded.depth).zip(&decoded.confidence)
        .map(|((d, depth), confidence)| json!({"time_s":d.time_s,"depth_m":depth,"confidence":confidence}))
        .collect();
    let mut output = json!({
        "metric_track":{"method":if shared.is_some() { "burn_two_arc_shared" } else { "burn_ray_spline_6" },
            "samples":samples,"unresolved_reason":reason},
        "speed":reported_speed,
        "detection_estimates":candidates,
        "spin":joint.then(||json!({"topspin_rad_s":decoded.spin[0],"left_sidespin_rad_s":decoded.spin[1]})),
        "stroke":joint.then(||json!({"category":STROKES[category(&decoded.stroke)],"categories":STROKES,
            "probabilities":decoded.stroke,"has_pre_contact":input.pre_contact.as_ref().is_some_and(
                |p| !p.detections.is_empty() || p.preceding_bounce.is_some() || p.toss.is_some())})),
    });
    if let Some(rebound) = &decoded.rebound {
        let incoming = decoded.supported.ok();
        let mark = input.bounce.unwrap();
        let candidate = incoming.map(|c| two_arc::tangent(&c.controls, c.span, mark.time_s));
        let reliable_incoming = input
            .detections
            .iter()
            .zip(&decoded.confidence)
            .filter(|(d, w)| {
                incoming.is_some_and(|curve| curve.contains(d.time_s)) && **w >= settings.confidence
            })
            .count();
        let outgoing_path = shared.map(|fit| {
            rebound
                .selected_times
                .iter()
                .map(|&time| {
                    let (position, velocity) = fit.outgoing_at(time);
                    json!({"time_s":time,"position_m":position,"velocity_m_s":velocity})
                })
                .collect::<Vec<_>>()
        });
        output["bounce"] = json!({
            "estimate_used": if shared.is_some() { "shared" } else if incoming.is_some() { "incoming_only" } else { "unresolved" },
            "marked_time_s":mark.time_s,"fallback_reason":rebound.fit.as_ref().err(),
            "incoming_support":{"observations":input.detections.len(),"selected":reliable_incoming,"span_s":incoming.map(|c| c.span)},
            "outgoing_support":{"observations":rebound.measured,"selected":rebound.selected,"span_s":rebound.span_s,
                "detection_estimates":rebound.estimates.iter().map(|&(t,d,c)| json!({"time_s":t,"depth_m":d,"confidence":c})).collect::<Vec<_>>()},
            "time_s":shared.map_or(mark.time_s, |f| f.time_s),
            "contact_m":shared.map(|f| f.contact_m).or_else(||candidate.map(|c| c.0)),
            "incoming_velocity_m_s":shared.map(|f| f.incoming_velocity_m_s).or_else(||candidate.map(|c| c.1)),
            "outgoing_velocity_m_s":shared.map(|f| f.outgoing_velocity_m_s),
            "outgoing_path":outgoing_path,
            "outgoing_impact_speed_kmh":shared.filter(|f| f.outgoing_speed_supported).map(|f| norm(f.outgoing_velocity_m_s)*3.6),
            "outgoing_speed_supported":shared.is_some_and(|f| f.outgoing_speed_supported),
            "outgoing_rms_px":shared.map(|f| f.outgoing_rms_px),"timing_boundary":shared.map(|f| f.timing_boundary),
            "seed_separation_m":shared.and_then(|f| f.seed_separation_m),
        });
    }
    output
}

#[derive(Default)]
struct CurveScores {
    path: Vec<f32>,
    axis: [Vec<f32>; 3],
    gap: Vec<f32>,
    velocity: Vec<f32>,
    speed: Vec<f32>,
    signed_speed: Vec<f32>,
    vertical_acceleration: Vec<f32>,
    lob: Vec<f32>,
    serve: Vec<f32>,
    direction: [[usize; 2]; 2],
}

impl CurveScores {
    fn add(&mut self, example: &Example, curve: Curve) -> bool {
        if !self.add_samples(example, curve.span, |time| curve.at(time)) {
            return false;
        }
        self.vertical_acceleration
            .push(vertical_acceleration_rmse(&curve.controls, curve.span));
        true
    }

    fn add_samples(
        &mut self,
        example: &Example,
        (start, end): Span,
        sample: impl Fn(f32) -> (Vec3, Vec3),
    ) -> bool {
        let Some(truth) = &example.ray_truth else {
            return false;
        };
        let mut error = 0.;
        let mut axis_error = [0.; 3];
        let mut velocity = 0.;
        let mut gap_error = 0.;
        let mut gap_frames = 0;
        let mut path = Vec::new();
        let mut reference = Vec::new();
        let mut times = Vec::new();
        for ((frame, &p), &v) in truth
            .frames
            .iter()
            .zip(&truth.positions)
            .zip(&truth.velocities)
        {
            if !(start..=end).contains(&frame.time_s) {
                continue;
            }
            let (estimate, estimate_v) = sample(frame.time_s);
            let delta = sub(estimate, p);
            let distance = norm(delta).powi(2);
            error += distance;
            for (sum, delta) in axis_error.iter_mut().zip(delta) {
                *sum += delta * delta;
            }
            velocity += norm(sub(estimate_v, v)).powi(2);
            if example
                .input
                .detections
                .binary_search_by(|d| d.time_s.total_cmp(&frame.time_s))
                .is_err()
            {
                gap_error += distance;
                gap_frames += 1;
            }
            path.push(estimate);
            reference.push(p);
            times.push(frame.time_s);
        }
        if times.len() < 2 {
            return false;
        }
        let last = times.len() - 1;
        let elapsed = times[last] - times[0];
        let dx = reference[last][0] - reference[0][0];
        if dx != 0. {
            let direction = &mut self.direction[usize::from(dx < 0.)];
            direction[0] += 1;
            direction[1] += usize::from(dx * (path[last][0] - path[0][0]) > 0.);
        }
        let rmse = (error / times.len() as f32).sqrt();
        self.path.push(rmse);
        for (scores, error) in self.axis.iter_mut().zip(axis_error) {
            scores.push((error / times.len() as f32).sqrt());
        }
        if example.stroke.is_some_and(|i| STROKES[i] == "lob") {
            self.lob.push(rmse);
        }
        if example.stroke.is_some_and(|i| STROKES[i] == "serve") {
            self.serve.push(rmse);
        }
        self.velocity.push((velocity / times.len() as f32).sqrt());
        let speed_error = speed(&path, elapsed) - speed(&reference, elapsed);
        self.speed.push(speed_error.abs());
        self.signed_speed.push(speed_error);
        if gap_frames > 0 {
            self.gap.push((gap_error / gap_frames as f32).sqrt());
        }
        true
    }

    fn json(&mut self) -> Value {
        let [x, y, z] = self.axis.each_mut().map(|scores| error_summary(scores));
        json!({
            "path_rmse_m":error_summary(&mut self.path),
            "axis_rmse_m":{"x":x,"y":y,"z":z},
            "gap_path_rmse_m":error_summary(&mut self.gap),
            "velocity_rmse_m_s":error_summary(&mut self.velocity),
            "average_speed_absolute_error_kmh":error_summary(&mut self.speed),
            "average_speed_signed_error_kmh":error_summary(&mut self.signed_speed),
            "vertical_acceleration_residual_rmse_m_s2":error_summary(&mut self.vertical_acceleration),
            "lob_path_rmse_m":error_summary(&mut self.lob),
            "serve_path_rmse_m":error_summary(&mut self.serve),
            "direction":{"increasing_x":{"views":self.direction[0][0],"correct":self.direction[0][1]},
                "decreasing_x":{"views":self.direction[1][0],"correct":self.direction[1][1]}},
        })
    }
}

#[derive(Default)]
pub struct Evaluation {
    metric_views: usize,
    wrong_views: usize,
    missing_observations: usize,
    support_failures: std::collections::BTreeMap<&'static str, usize>,
    depth_error: Vec<f32>,
    predicted_depth_change: Vec<f32>,
    true_depth_change: Vec<f32>,
    depth_change_error: Vec<f32>,
    depth_direction: [[usize; 2]; 2],
    clean_confidence: Vec<f32>,
    wrong_confidence: Vec<f32>,
    support_fraction: Vec<f32>,
    gap_bins: [Vec<f32>; 6],
    supported: CurveScores,
    raw: CurveScores,
    baseline: CurveScores,
    wrong_predicted: CurveScores,
    wrong_oracle: CurveScores,
    stroke_correct: usize,
    stroke_views: usize,
    spin_error: [Vec<f32>; 2],
}

impl Evaluation {
    pub fn add_baseline(&mut self, example: &Example, inference: &Inference, baseline: &Decoded) {
        if let Some(curve) = inference.raw {
            self.baseline.add_samples(example, curve.span, |time| {
                sample_node_path(
                    &baseline.positions,
                    &baseline.velocities,
                    example.input.duration_s,
                    time,
                )
            });
        }
    }

    pub fn add(
        &mut self,
        example: &Example,
        inference: &Inference,
        joint: bool,
        settings: Settings,
    ) {
        self.missing_observations += example.missing_count;
        if joint {
            if let Some(label) = example.stroke {
                self.stroke_views += 1;
                self.stroke_correct += usize::from(category(&inference.stroke) == label);
            }
            if let Some(label) = example.spin {
                for (i, &target) in label.iter().enumerate() {
                    self.spin_error[i].push((inference.spin[i] - target).abs());
                }
            }
        }
        let Some(truth) = &example.ray_truth else {
            return;
        };
        self.metric_views += 1;
        self.wrong_views += usize::from(example.wrong_track);
        if let Some(clean) = &truth.clean {
            let mut first = None;
            let mut last = None;
            for (i, &correct) in clean.iter().enumerate() {
                if correct {
                    let label = truth.depth(&example.input, i).unwrap();
                    let depth = inference.depth[i];
                    self.depth_error.push((depth - label).abs());
                    self.clean_confidence.push(inference.confidence[i]);
                    first.get_or_insert((depth, label));
                    last = Some((depth, label));
                } else {
                    self.wrong_confidence.push(inference.confidence[i]);
                }
            }
            if let (Some((a, true_a)), Some((b, true_b))) = (first, last)
                && true_a != true_b
            {
                let change = b - a;
                let truth = true_b - true_a;
                self.predicted_depth_change.push(change.abs());
                self.true_depth_change.push(truth.abs());
                self.depth_change_error.push((change - truth).abs());
                let group = &mut self.depth_direction[usize::from(truth > 0.)];
                group[0] += 1;
                group[1] += usize::from(change * truth > 0.);
            }
        }
        if let Ok(curve) = inference.supported {
            if self.supported.add(example, curve) {
                let (a, b) = example.input.span().unwrap();
                self.support_fraction
                    .push((curve.span.1 - curve.span.0) / (b - a));
            } else {
                *self
                    .support_failures
                    .entry("insufficient_supported_frame_timestamps")
                    .or_default() += 1;
            }
        } else if let Err(reason) = inference.supported {
            *self.support_failures.entry(reason).or_default() += 1;
        }
        if let Some(raw) = inference.raw {
            if self.raw.add(example, raw)
                && let Some(evidence) =
                    reliable_evidence(&example.input, &inference.confidence, settings.confidence)
            {
                let bin = [0.05, 0.10, 0.15, 0.20, 0.30]
                    .partition_point(|edge| *edge < evidence.max_gap_s);
                self.gap_bins[bin].push(*self.raw.path.last().unwrap());
            }
            // Both fits use the same rays, candidate depths, interval, and scoring grid.
            if example.wrong_track
                && let Some(oracle) = inference.oracle
            {
                self.wrong_predicted.add(example, raw);
                self.wrong_oracle.add(example, oracle);
            }
        }
    }

    pub fn json(&mut self, settings: Settings) -> Value {
        let acceptance = |confidence: &[f32]| {
            (!confidence.is_empty()).then(|| {
                confidence
                    .iter()
                    .filter(|&&w| w >= settings.confidence)
                    .count() as f32
                    / confidence.len() as f32
            })
        };
        let by_gap: Vec<_> = [
            "0–0.05",
            ">0.05–0.10",
            ">0.10–0.15",
            ">0.15–0.20",
            ">0.20–0.30",
            ">0.30",
        ]
        .into_iter()
        .zip(&mut self.gap_bins)
        .map(|(bin, scores)| json!({"gap_interval_s":bin,"path_rmse_m":error_summary(scores)}))
        .collect();
        json!({
            "metric_views":self.metric_views,
            "wrong_track_views":self.wrong_views,
            "masked_observations":self.missing_observations,
            "resolved_metric_views":self.supported.path.len(),
            "unresolved":self.support_failures,
            "supported_span_fraction":error_summary(&mut self.support_fraction),
            "depth_absolute_error_m":error_summary(&mut self.depth_error),
            "endpoint_depth_change":{
                "predicted_magnitude_m":error_summary(&mut self.predicted_depth_change),
                "true_magnitude_m":error_summary(&mut self.true_depth_change),
                "absolute_error_m":error_summary(&mut self.depth_change_error),
                "approaching":{"views":self.depth_direction[0][0],"correct":self.depth_direction[0][1]},
                "receding":{"views":self.depth_direction[1][0],"correct":self.depth_direction[1][1]},
            },
            "clean_acceptance":acceptance(&self.clean_confidence),
            "wrong_acceptance":acceptance(&self.wrong_confidence),
            "clean_confidence":error_summary(&mut self.clean_confidence),
            "wrong_confidence":error_summary(&mut self.wrong_confidence),
            "supported":self.supported.json(),
            "observed_interval_diagnostic":self.raw.json(),
            "matched_baseline":(!self.baseline.path.is_empty()).then(|| self.baseline.json()),
            "observed_interval_path_rmse_by_largest_reliable_gap_s":by_gap,
            "wrong_track_paired":{"predicted_confidence":self.wrong_predicted.json(),"oracle_mask":self.wrong_oracle.json()},
            "stroke_views":self.stroke_views,
            "stroke_accuracy":(self.stroke_views>0).then(||self.stroke_correct as f32/self.stroke_views as f32),
            "spin_absolute_error_rad_s":self.spin_error.each_mut().map(|e|error_summary(e)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Curve, Inference, Settings, output};
    use crate::{
        data::{Detection, Example, ScoreFrame, ShotInput},
        geometry::camera_pair,
    };
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn output_uses_actual_frame_times_and_marks_inferred_positions() {
        let (camera, _) = camera_pair(0, true, false, &mut ChaCha8Rng::seed_from_u64(42));
        let example = Example {
            render_camera: None,
            id: String::new(),
            input: ShotInput {
                bounce: None,
                outgoing_detections: vec![],
                duration_s: 2.,
                camera,
                detections: [0.5, 1.5]
                    .map(|time_s| Detection {
                        time_s,
                        pixel: [0., 0.],
                    })
                    .to_vec(),
                pre_contact: None,
                score_frames: [0.0, 0.5, 0.57, 1.5, 2.0]
                    .into_iter()
                    .enumerate()
                    .map(|(frame, time_s)| ScoreFrame { frame, time_s })
                    .collect(),
            },
            path: None,
            spin: None,
            stroke: None,
            region: 0,
            missing_count: 1,
            wrong_track: false,
            bounce_truth: None,
            ray_truth: None,
        };
        let inference = Inference {
            depth: vec![1., 1.],
            confidence: vec![0.9, 0.9],
            supported: Ok(Curve {
                span: (0.5, 1.5),
                controls: [0., 1. / 9., 1. / 3., 2. / 3., 8. / 9., 1.].map(|x| [x, 0., 0.]),
            }),
            raw: None,
            oracle: None,
            spin: [0.; 2],
            stroke: [0.; crate::data::STROKES.len()],
            rebound: None,
        };
        let result = output(&example, &inference, false, Settings::default());
        let samples = result["metric_track"]["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 3);
        assert_eq!(samples[0]["provenance"], "detection_supported");
        assert_eq!(samples[1]["provenance"], "inferred");
        assert_eq!(samples[1]["frame"], 2);
        assert!((samples[1]["x_m"].as_f64().unwrap() - 0.07).abs() < 1e-6);
        assert_eq!(result["speed"]["start_s"], 0.5);
        assert_eq!(result["speed"]["end_s"], 1.5);
        assert!((result["speed"]["average_speed_kmh"].as_f64().unwrap() - 3.6).abs() < 1e-6);
    }
}

/// Frozen checkpoint output and independent references for the contact-time experiment.
pub fn bounce_record(ex: &Example, pred: &Inference) -> Option<Value> {
    let truth = ex.ray_truth.as_ref()?;
    let curve = |c: Curve| json!({"span": c.span, "controls": c.controls});
    Some(json!({
        "id": ex.id, "region": ex.region, "camera": ex.input.camera,
        "detections": ex.input.detections, "confidence": pred.confidence,
        "spin_label": ex.spin, "spin_predicted": pred.spin,
        "render_camera": ex.render_camera, "last_detection": ex.input.detections.last()?.time_s,
        "raw": pred.raw.map(curve), "supported": pred.supported.ok().map(curve),
        "times": truth.frames.iter().map(|f| f.time_s).collect::<Vec<_>>(),
        "reference": truth.positions
    }))
}
