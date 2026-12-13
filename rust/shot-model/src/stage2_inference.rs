//! Unmarked neural inference, automatic phase split, and physics refinement.

use anyhow::{Context, Result, ensure};
use burn::{
    prelude::*,
    tensor::activation::{sigmoid, softmax},
};
use clap::Args;
use serde::{Deserialize, Serialize};
use snufspin_shot::physics::{AeroParams, BALL_RADIUS_M, FlightState};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

use crate::{
    coupled_spline::{ArcSpans, CONTROLS, Controls, TwoArcFitGrid, position_row, velocity_row},
    data::{Detection, Example, STROKES, ShotInput},
    geometry::{Vec3, add, turn_direction, turn_point},
    model::{Batch, RayInputs, ShotModel},
    motion::{FlightKind, tensor, values},
    stage2::{SPIN_SCALE, chronological, load_model},
    two_arc, two_arc_ode,
};

const CONFIDENCE: f32 = 0.45;

#[derive(Args)]
pub struct InferArgs {
    checkpoint: PathBuf,
    /// JSONL rows with id and input. All detections share one clip clock.
    inputs: PathBuf,
    output: PathBuf,
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    /// Retry failed automatic fits across a supported bounce gap of up to 400 ms.
    #[arg(long)]
    adaptive_bounce_gaps: bool,
}

#[derive(Deserialize)]
struct Input {
    id: String,
    input: ShotInput,
    /// Optional experimental bounce proposal on the shot-local clock.
    proposal_s: Option<f32>,
}

struct Neural {
    depth: Vec<f32>,
    confidence: Vec<f32>,
    phase: Vec<f32>,
    spin: [f32; 2],
    stroke: usize,
}

fn predict(model: &ShotModel, examples: &[Example], dev: &Device) -> Vec<Neural> {
    let batch = Batch::with_ray_inputs(examples, FlightKind::RaySpline, RayInputs::Coupled, dev);
    let predicted = model.forward(&batch);
    let ray = predicted.ray.unwrap();
    let tokens = ray.depth_m.dims()[1];
    let depth = values(ray.depth_m);
    let confidence = values(sigmoid(ray.confidence_logit));
    let phase = values(ray.phase_logit.unwrap());
    let spin = values(predicted.spin);
    let stroke = values(softmax(predicted.stroke_logits, 1));
    examples
        .iter()
        .enumerate()
        .map(|(i, example)| {
            let slice = i * tokens..i * tokens + example.input.detections.len();
            let label = &stroke[i * STROKES.len()..(i + 1) * STROKES.len()];
            let best = label
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            Neural {
                depth: depth[slice.clone()].to_vec(),
                confidence: confidence[slice.clone()].to_vec(),
                phase: phase[slice].to_vec(),
                spin: [spin[i * 2] * SPIN_SCALE[0], spin[i * 2 + 1] * SPIN_SCALE[1]],
                stroke: best,
            }
        })
        .collect()
}

#[derive(Clone, Copy, Serialize)]
struct Bounce {
    time_s: f32,
    bracket_s: [f32; 2],
}

fn reliable(neural: &Neural) -> Vec<usize> {
    neural
        .confidence
        .iter()
        .zip(&neural.depth)
        .enumerate()
        .filter_map(|(i, (&p, &d))| (p >= CONFIDENCE && d.is_finite() && d > 0.).then_some(i))
        .collect()
}

fn max_gap(detections: &[Detection]) -> f32 {
    (3.5 * two_arc::cadence(detections)).clamp(0.07, 0.15)
}

const MAX_BOUNCE_GAP: f32 = 0.400;

// Permit one bounded period of weak visibility, never 400 ms per interval.
// The four edges cover the crossing and the first four rebound observations.
fn bridge_width(edges: [f32; 4], limit: f32) -> Option<f32> {
    let missing: f32 = edges.iter().filter(|&&dt| dt > limit).sum();
    (missing > 0. && missing <= MAX_BOUNCE_GAP).then_some(missing)
}

fn detect_bounce(
    detections: &[Detection],
    neural: &Neural,
    inliers: &[usize],
    retry: bool,
) -> Option<Bounce> {
    if inliers.len() < 10 {
        return None;
    }
    let time = |index: usize| detections[inliers[index]].time_s;
    let phase = |index: usize| neural.phase[inliers[index]];
    let gap = max_gap(detections);
    let mut suffix = vec![0.; inliers.len() + 1];
    for i in (0..inliers.len()).rev() {
        suffix[i] = suffix[i + 1] + phase(i).clamp(-12., 12.);
    }
    let best = (6..=inliers.len() - 4)
        .filter(|&i| {
            let (a, b) = (time(i - 1), time(i));
            time(i - 1) - time(0) >= 0.10
                && time(i + 3) - b >= 0.045
                && (if retry {
                    let edges = std::array::from_fn(|j| time(i + j) - time(i + j - 1));
                    bridge_width(edges, gap).is_some()
                        && (i - 3..i - 1).all(|k| time(k + 1) - time(k) <= gap)
                        && (b - a <= gap || (phase(i - 1) < 0. && phase(i) > 0.))
                } else {
                    b - a <= gap && (i..i + 3).all(|k| time(k + 1) - time(k) <= gap)
                })
                && (i - 3..i).filter(|&k| phase(k) < 0.).count() >= 2
                && (i..i + 4).filter(|&k| phase(k) > 0.).count() >= 3
                && suffix[i] >= 4.
        })
        .max_by(|&i, &j| suffix[i].total_cmp(&suffix[j]))?;
    let (a, b) = (time(best - 1), time(best));
    let (pa, pb) = (phase(best - 1), phase(best));
    let fraction = if pa < 0. && pb > 0. {
        -pa / (pb - pa)
    } else {
        0.5
    };
    Some(Bounce {
        time_s: a + fraction.clamp(0.05, 0.95) * (b - a),
        bracket_s: [a, b],
    })
}

fn support(
    detections: &[Detection],
    inliers: &[usize],
    bounce: Option<Bounce>,
    retry: bool,
) -> ArcSpans {
    let time = |i: usize| detections[i].time_s;
    let Some(&first) = inliers.first() else {
        return [None, None];
    };
    let end = bounce.map_or_else(|| time(*inliers.last().unwrap()), |event| event.time_s);
    let pre = inliers.partition_point(|&i| time(i) <= end);
    if pre < 6 || end - time(first) < 0.10 {
        return [None, None];
    }
    if let Some(event) = bounce {
        let gap = max_gap(detections);
        let mut last = event.time_s;
        for (j, &i) in inliers[pre..].iter().enumerate() {
            let t = time(i);
            let limit = if retry && j < 4 { MAX_BOUNCE_GAP } else { gap };
            if t - last > limit || t - event.time_s > 0.60 {
                break;
            }
            last = t;
        }
        [
            Some((time(first), event.time_s)),
            (last - event.time_s >= 0.055).then_some((event.time_s, last)),
        ]
    } else {
        [Some((time(first), end)), None]
    }
}

struct Plan {
    bridge: Option<f32>,
    event: Option<Bounce>,
    spans: ArcSpans,
    fallback: Option<(f32, f32)>,
}

fn plan(example: &Example, neural: &Neural, proposal: Option<f32>, retry: bool) -> Plan {
    let detections = &example.input.detections;
    let inliers = reliable(neural);
    let event = match proposal {
        None => detect_bounce(detections, neural, &inliers, retry),
        Some(t) => {
            let i = inliers.partition_point(|&j| detections[j].time_s <= t);
            if i < 6 || inliers.len() - i < 4 {
                None
            } else {
                let a = detections[inliers[i - 1]].time_s;
                let b = detections[inliers[i]].time_s;
                (b - a <= max_gap(detections)).then_some(Bounce {
                    time_s: t,
                    bracket_s: [a, b],
                })
            }
        }
    };
    let spans = support(detections, &inliers, event, retry);
    let fallback = spans[0].and_then(|(first, end)| {
        let last = inliers
            .iter()
            .map(|&i| detections[i].time_s)
            .take_while(|&t| t <= end)
            .last()?;
        (last - first >= 0.10).then_some((first, last))
    });
    let bridge = event.filter(|_| retry).and_then(|bounce| {
        let i = inliers.partition_point(|&k| detections[k].time_s < bounce.bracket_s[1]);
        let time = |j: usize| detections[inliers[j]].time_s;
        let edges = std::array::from_fn(|j| time(i + j) - time(i + j - 1));
        bridge_width(edges, max_gap(detections))
    });
    Plan {
        bridge,
        event,
        spans,
        fallback,
    }
}

/// Seed and one-arc fallback share a batched call so per-shot token counts
/// do not lead to separate CUDA launches or compilations.
fn fit_controls(
    examples: &[Example],
    neural: &[Neural],
    plans: &[Plan],
    device: &Device,
) -> Vec<(Controls, Controls)> {
    let b = examples.len();
    let tokens = examples
        .iter()
        .map(|e| e.input.detections.len())
        .max()
        .unwrap()
        .div_ceil(16)
        * 16;
    let cameras: Vec<_> = examples
        .iter()
        .map(|e| {
            let camera = &e.input.camera;
            if camera.opposite_end() {
                camera.half_turn()
            } else {
                camera.clone()
            }
        })
        .collect();
    let mut targets = vec![0.; b * tokens * 3];
    let mut weights = vec![0.; b * tokens];
    for (i, ((example, prediction), camera)) in
        examples.iter().zip(neural).zip(&cameras).enumerate()
    {
        for (j, d) in example.input.detections.iter().enumerate() {
            let depth = prediction.depth[j];
            let p = prediction.confidence[j];
            if p >= CONFIDENCE && depth.is_finite() && depth > 0. {
                let row = i * tokens + j;
                targets[3 * row..3 * row + 3]
                    .copy_from_slice(&camera.ray(d.pixel).map(|v| v * depth));
                weights[row] = p;
            }
        }
    }
    let grid = TwoArcFitGrid::new(
        (0..2)
            .flat_map(|mode| (0..b).map(move |i| (mode, i)))
            .map(|(mode, i)| {
                let spans = if mode == 0 {
                    plans[i].spans
                } else {
                    [plans[i].fallback, None]
                };
                (examples[i].input.detections.as_slice(), &cameras[i], spans)
            }),
        2 * b,
        tokens,
        device,
    );
    let x = tensor(targets, [b, tokens, 3], device);
    let w = tensor(weights, [b, tokens], device);
    let values = values(grid.solve(
        Tensor::cat(vec![x.clone(), x], 0),
        Tensor::cat(vec![w.clone(), w], 0),
    ));
    let rows = values.as_chunks::<{ CONTROLS * 3 }>().0;
    let controls = |i: usize| rows[i].as_chunks::<3>().0.try_into().unwrap();
    (0..b).map(|i| (controls(i), controls(b + i))).collect()
}

struct Curve {
    camera: crate::geometry::Camera,
    controls: Controls,
    spans: ArcSpans,
}

impl Curve {
    fn apply(&self, row: [f32; CONTROLS]) -> Vec3 {
        std::array::from_fn(|axis| {
            row.iter()
                .zip(&self.controls)
                .map(|(w, p)| w * p[axis])
                .sum()
        })
    }

    fn point(&self, t: f32, arc: usize) -> Vec3 {
        let local = self.apply(position_row(t, self.spans[arc].unwrap(), arc));
        if self.camera.opposite_end() {
            turn_point(add(local, self.camera.half_turn().position_m))
        } else {
            add(local, self.camera.position_m)
        }
    }

    fn velocity(&self, t: f32, arc: usize) -> Vec3 {
        let v = self.apply(velocity_row(t, self.spans[arc].unwrap(), arc));
        if self.camera.opposite_end() {
            turn_direction(v)
        } else {
            v
        }
    }
}

fn ode_case(example: &Example, neural: &Neural, curve: &Curve, event: Bounce) -> two_arc_ode::Case {
    let pre = curve.spans[0].unwrap();
    let post = curve.spans[1].unwrap();
    let t = event.time_s;
    let point = curve.point(t, 0);
    let incoming_v = curve.velocity(t, 0);
    let outgoing_v = curve.velocity(t, 1);
    let midpoint = (pre.0 + pre.1) * 0.5;
    let depth = example
        .input
        .detections
        .iter()
        .zip(&neural.confidence)
        .zip(&neural.depth)
        .filter(|&((_, &p), &depth)| p >= CONFIDENCE && depth.is_finite() && depth > 0.)
        .min_by(|((a, _), _), ((b, _), _)| {
            (a.time_s - midpoint)
                .abs()
                .total_cmp(&(b.time_s - midpoint).abs())
        })
        .map(|(_, d)| f64::from(*d));
    let mut view = two_arc_ode::View {
        camera: example.input.camera.clone(),
        incoming: Vec::new(),
        outgoing: Vec::new(),
    };
    for (d, &p) in example.input.detections.iter().zip(&neural.confidence) {
        if p < CONFIDENCE || d.time_s < pre.0 || d.time_s > post.1 {
            continue;
        }
        let dest = if d.time_s <= t {
            &mut view.incoming
        } else {
            &mut view.outgoing
        };
        dest.push(two_arc_ode::Pixel {
            time_s: f64::from(d.time_s),
            pixel: d.pixel.map(f64::from),
            confidence: f64::from(p),
        });
    }
    two_arc_ode::Case {
        id: example.id.clone(),
        views: vec![view],
        seed: two_arc_ode::Seed {
            time_s: f64::from(t),
            landing_xy_m: [f64::from(point[0]), f64::from(point[1])],
            incoming_velocity_m_s: incoming_v.map(f64::from),
            outgoing_velocity_m_s: Some(outgoing_v.map(f64::from)),
            spin_rad_s: neural
                .spin
                .map(|s| f64::from(s * (-0.05 * (t - pre.0)).exp())),
            depth_m: depth,
        },
        rebound_window_s: None,
    }
}

fn infer_landing(curve: &Curve, spin: [f32; 2]) -> Option<Vec3> {
    let end = curve.spans[0]?.1;
    let pos = curve.point(end, 0).map(f64::from);
    let velocity = curve.velocity(end, 0).map(f64::from);
    let h = velocity[0].hypot(velocity[1]);
    if pos[2] < BALL_RADIUS_M || h <= 0.5 || velocity.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut state = FlightState {
        position_m: pos,
        velocity_m_s: velocity,
        spin_rad_s: [
            -velocity[1] / h * f64::from(spin[0]),
            velocity[0] / h * f64::from(spin[0]),
            f64::from(spin[1]),
        ],
    };
    let aero = AeroParams::default();
    for _ in 0..75 {
        let next = aero.integrate(state, 0.02);
        if next.position_m[2] <= BALL_RADIUS_M {
            let fraction =
                (state.position_m[2] - BALL_RADIUS_M) / (state.position_m[2] - next.position_m[2]);
            let p = std::array::from_fn(|j| {
                (state.position_m[j] + fraction * (next.position_m[j] - state.position_m[j])) as f32
            });
            return p.iter().all(|x| x.is_finite()).then_some(p);
        }
        state = next;
    }
    None
}

#[derive(Serialize)]
struct Sample {
    time_s: f32,
    position_m: Vec3,
}

#[derive(Serialize)]
struct ResultRow {
    id: String,
    method: &'static str,
    reason: Option<&'static str>,
    detected_bounce: Option<Bounce>,
    refined_bounce_s: Option<f64>,
    /// Sum of extended gaps around a recovered bounce, not a statistical CI.
    #[serde(skip_serializing_if = "Option::is_none")]
    bridged_gap_s: Option<f32>,
    landing_m: Option<Vec3>,
    incoming_span_s: Option<[f32; 2]>,
    speed_kmh: Option<f32>,
    spin: two_arc_ode::SpinReport,
    neural_spin_rad_s: [f32; 2],
    stroke: &'static str,
    confidence: Vec<f32>,
    phase_logit: Vec<f32>,
    samples: Vec<Sample>,
}

fn metric(
    row: &mut ResultRow,
    example: &Example,
    first: f32,
    last: f32,
    incoming_end: f32,
    point: impl Fn(f32) -> Vec3,
) {
    let input = &example.input;
    let mut times: Vec<_> = if input.score_frames.is_empty() {
        input.detections.iter().map(|d| d.time_s).collect()
    } else {
        input
            .score_frames
            .iter()
            .map(|frame| frame.time_s)
            .collect()
    };
    times.retain(|&t| (first..=last).contains(&t));
    row.samples = times
        .into_iter()
        .map(|time_s| Sample {
            time_s,
            position_m: point(time_s),
        })
        .collect();
    row.incoming_span_s = Some([first, incoming_end]);
    if incoming_end > first {
        let samples: [Vec3; 33] =
            std::array::from_fn(|i| point(first + (incoming_end - first) * i as f32 / 32.));
        let distance: f32 = samples
            .windows(2)
            .map(|p| crate::geometry::norm(crate::geometry::sub(p[1], p[0])))
            .sum();
        let kmh = 3.6 * distance / (incoming_end - first);
        row.speed_kmh = kmh.is_finite().then_some(kmh);
    }
}

fn reconstruct(
    example: &Example,
    neural: &Neural,
    plan: &Plan,
    controls: (Controls, Controls),
    spin_sigma_scale: f64,
) -> ResultRow {
    let input = &example.input;
    let mut row = ResultRow {
        id: example.id.clone(),
        method: "unresolved",
        reason: Some("insufficient_incoming_support"),
        detected_bounce: plan.event,
        refined_bounce_s: None,
        bridged_gap_s: None,
        landing_m: None,
        incoming_span_s: None,
        speed_kmh: None,
        spin: two_arc_ode::spin_report(0., None),
        neural_spin_rad_s: neural.spin,
        stroke: STROKES[neural.stroke],
        confidence: neural.confidence.clone(),
        phase_logit: neural.phase.clone(),
        samples: Vec::new(),
    };
    if plan.spans[0].is_none() {
        return row;
    }
    if let Some(event) = plan.event.filter(|_| plan.spans[1].is_some()) {
        let curve = Curve {
            camera: input.camera.clone(),
            controls: controls.0,
            spans: plan.spans,
        };
        let case = ode_case(example, neural, &curve, event);
        let result = if plan.bridge.is_some() {
            two_arc_ode::fit_across_gap(&case, f64::from(MAX_BOUNCE_GAP))
        } else {
            two_arc_ode::fit(&case)
        };
        match result {
            Ok(fit) => {
                let (first, last) = fit.support();
                metric(
                    &mut row,
                    example,
                    first as f32,
                    last as f32,
                    fit.time_s as f32,
                    |t| fit.at(f64::from(t)).map(|p| p as f32),
                );
                row.method = "two_arc_ode";
                row.reason = None;
                row.refined_bounce_s = Some(fit.time_s);
                row.landing_m = Some(fit.contact_m.map(|x| x as f32));
                // The local covariance can be optimistic across missing frames.
                // This monotone safety factor is a heuristic, not re-calibration.
                let inflation = if let Some(width) = plan.bridge {
                    let limit = max_gap(&input.detections);
                    row.bridged_gap_s = Some(width);
                    f64::from(width / limit).sqrt()
                } else {
                    1.
                };
                row.spin = fit.spin_with_sigma_scale(spin_sigma_scale * inflation);
                return row;
            }
            Err(reason) => row.reason = Some(reason),
        }
    } else {
        row.reason = Some(if plan.event.is_some() {
            "insufficient_rebound_support"
        } else {
            "no_bounce_detected"
        });
    }
    let Some((first, last)) = plan.fallback else {
        return row;
    };
    if controls.1.iter().flatten().any(|v| !v.is_finite()) {
        return row;
    }
    let curve = Curve {
        camera: input.camera.clone(),
        controls: controls.1,
        spans: [plan.fallback, None],
    };
    row.method = "one_arc_spline";
    row.landing_m = infer_landing(&curve, neural.spin);
    metric(&mut row, example, first, last, last, |t| curve.point(t, 0));
    row
}

pub(crate) fn infer(args: InferArgs, dev: &Device) -> Result<()> {
    ensure!(args.batch_size > 0, "batch size must be positive");
    let (model, spin_sigma_scale) = load_model(&args.checkpoint, dev)?;
    let inputs = BufReader::new(File::open(&args.inputs)?).lines();
    let mut output = BufWriter::new(File::create_new(&args.output)?);
    let mut examples = Vec::with_capacity(args.batch_size);
    let mut timings = [0.0; 2];
    let mut n = 0;
    let mut batch_count = 0;
    let mut proposals = Vec::new();
    let mut run = |examples: &[Example], proposals: &[Option<f32>]| -> Result<()> {
        if examples.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        let predictions = predict(&model, examples, dev);
        let inference = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let plans: Vec<_> = examples
            .iter()
            .zip(&predictions)
            .zip(proposals)
            .map(|((e, p), &proposal)| plan(e, p, proposal, false))
            .collect();
        let controls = fit_controls(examples, &predictions, &plans, dev);
        let mut rows: Vec<_> = examples
            .iter()
            .zip(&predictions)
            .zip(&plans)
            .zip(controls)
            .map(|(((e, p), plan), c)| reconstruct(e, p, plan, c, spin_sigma_scale))
            .collect();
        if args.adaptive_bounce_gaps {
            let retries: Vec<_> = examples
                .iter()
                .zip(&predictions)
                .enumerate()
                .map(|(i, (e, p))| {
                    let mut retry = plan(e, p, None, true);
                    if proposals[i].is_some() || rows[i].method == "two_arc_ode" {
                        retry.spans = [None, None];
                    }
                    retry
                })
                .collect();
            if retries.iter().any(|p| p.spans[1].is_some()) {
                let controls = fit_controls(examples, &predictions, &retries, dev);
                for (i, (retry, c)) in retries.iter().zip(controls).enumerate() {
                    if retry.spans[1].is_none() || retry.bridge.is_none() {
                        continue;
                    }
                    let candidate =
                        reconstruct(&examples[i], &predictions[i], retry, c, spin_sigma_scale);
                    if candidate.method == "two_arc_ode" {
                        rows[i] = candidate;
                    }
                }
            }
        }
        for row in rows {
            serde_json::to_writer(&mut output, &row)?;
            output.write_all(b"\n")?;
        }
        if batch_count >= 1 {
            timings[0] += inference;
            timings[1] += start.elapsed().as_secs_f64();
            n += examples.len();
        }
        batch_count += 1;
        Ok(())
    };
    for (line, input) in inputs.enumerate() {
        let row: Input = serde_json::from_str(&input?)
            .with_context(|| format!("inference input line {}", line + 1))?;
        let mut example = Example::observations(chronological(row.input));
        ensure!(
            example.input.detections.len() >= 2,
            "shot {} needs two detections",
            row.id
        );
        example
            .input
            .camera
            .validate()
            .with_context(|| format!("camera on {}", row.id))?;
        example.id = row.id;
        proposals.push(row.proposal_s);
        examples.push(example);
        if examples.len() == args.batch_size {
            run(&examples, &proposals)?;
            examples.clear();
            proposals.clear();
        }
    }
    run(&examples, &proposals)?;
    output.flush()?;
    if n > 0 {
        println!(
            "warm mean ms per shot at batch <= {}: neural {:.3}, refinement and output {:.3} ({} shots)",
            args.batch_size,
            1000. * timings[0] / n as f64,
            1000. * timings[1] / n as f64,
            n
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatically_brackets_the_phase_change_and_abstains_on_single_arcs() {
        let detections: Vec<_> = (0..24)
            .map(|j| Detection {
                time_s: j as f32 / 60.0,
                pixel: [50., 50.],
            })
            .collect();
        let mut neural = Neural {
            depth: vec![10.; 24],
            confidence: vec![0.95; 24],
            phase: [-5.; 12].into_iter().chain([5.; 12]).collect(),
            spin: [0.; 2],
            stroke: 0,
        };
        let bounce = detect_bounce(&detections, &neural, &reliable(&neural), false).unwrap();
        assert_eq!(
            bounce.bracket_s,
            [detections[11].time_s, detections[12].time_s]
        );
        neural.phase.fill(-5.);
        assert!(detect_bounce(&detections, &neural, &reliable(&neural), false).is_none());
        neural.phase[12..].fill(5.);
        neural.confidence[14..].fill(0.1);
        assert!(detect_bounce(&detections, &neural, &reliable(&neural), false).is_none());
    }

    #[test]
    fn retry_requires_a_supported_reversal_and_one_shared_budget() {
        assert_eq!(bridge_width([0.02; 4], 0.07), None);
        assert_eq!(bridge_width([0.21, 0.02, 0.21, 0.02], 0.07), None);
        let neural = Neural {
            depth: vec![10.; 24],
            confidence: vec![0.95; 24],
            phase: [-5.; 12].into_iter().chain([5.; 12]).collect(),
            spin: [0.; 2],
            stroke: 0,
        };
        let ids = reliable(&neural);
        let make = |at: usize, gap: f32| -> Vec<Detection> {
            (0..24).map(|i| Detection {
                time_s: i as f32 / 60. + if i >= at { gap } else { 0. },
                pixel: [50., 50.],
            }).collect()
        };
        let ds = make(12, 0.24);
        // The strict phase vote can still pick the first short interval after
        // the reversal. Only a retry can use the actual crossing.
        let strict = detect_bounce(&ds, &neural, &ids, false).unwrap();
        let retry = detect_bounce(&ds, &neural, &ids, true).unwrap();
        assert_eq!(strict.bracket_s, [ds[12].time_s, ds[13].time_s]);
        assert_eq!(retry.bracket_s, [ds[11].time_s, ds[12].time_s]);
        assert!(detect_bounce(&make(13, 0.19), &neural, &ids, true).is_some());
        assert!(detect_bounce(&make(12, 0.42), &neural, &ids, true).is_none());
        let mut interrupted = ds;
        for d in &mut interrupted[18..] {
            d.time_s += 0.12;
        }
        let bounce = detect_bounce(&interrupted, &neural, &ids, true);
        let span = support(&interrupted, &ids, bounce, true)[1].unwrap();
        assert_eq!(span.1, interrupted[17].time_s);
    }
}
