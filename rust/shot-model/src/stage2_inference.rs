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
    #[command(flatten)]
    surface: two_arc_ode::Surface,
    /// Include the neural midpoint range for optional single-flight refinement.
    #[arg(long)]
    one_arc_seed: bool,
    checkpoint: PathBuf,
    /// JSONL rows with id and input. All detections share one clip clock.
    inputs: PathBuf,
    output: PathBuf,
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    /// Override the checkpoint's incoming range prior for a validation sweep.
    #[arg(long)]
    depth_anchor_sigma_m: Option<f64>,
}

#[derive(Deserialize)]
struct Input {
    id: String,
    input: ShotInput,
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

fn detect_bounce(detections: &[Detection], neural: &Neural, inliers: &[usize]) -> Option<Bounce> {
    if inliers.len() < 10 {
        return None;
    }
    let time = |index: usize| detections[inliers[index]].time_s;
    let phase = |index: usize| neural.phase[inliers[index]];
    let ordinary_gap = (3.5 * two_arc::cadence(detections)).clamp(0.07, 0.15);
    let mut suffix = vec![0.; inliers.len() + 1];
    for i in (0..inliers.len()).rev() {
        suffix[i] = suffix[i + 1] + phase(i).clamp(-12., 12.);
    }
    let best = (6..=inliers.len() - 4)
        .filter(|&i| {
            let (a, b) = (time(i - 1), time(i));
            let (pa, pb) = (phase(i - 1), phase(i));
            // Never slide the split forward onto two rising observations just
            // because the preceding phase transition was partially occluded.
            // A boundary token can be close to zero. Require strong evidence
            // on both sides of a long gap using the same local voting windows.
            let wide = b - a > ordinary_gap;
            pa <= 0.
                && pb > 0.
                && a - time(0) >= 0.10
                && time(i + 3) - b >= 0.045
                && b - a <= two_arc_ode::IMPACT_GAP_S as f32
                && (i..i + 3).all(|k| time(k + 1) - time(k) <= two_arc_ode::REBOUND_GAP_S as f32)
                && (i - 3..i)
                    .filter(|&k| if wide { phase(k) <= -1. } else { phase(k) < 0. })
                    .count()
                    >= 2
                && (i..i + 4)
                    .filter(|&k| if wide { phase(k) >= 1. } else { phase(k) > 0. })
                    .count()
                    >= 3
                && suffix[i] >= 4.
        })
        .max_by(|&i, &j| suffix[i].total_cmp(&suffix[j]))?;
    let (a, b) = (time(best - 1), time(best));
    let (pa, pb) = (phase(best - 1), phase(best));
    let fraction = -pa / (pb - pa);
    Some(Bounce {
        time_s: a + fraction.clamp(0.05, 0.95) * (b - a),
        bracket_s: [a, b],
    })
}

fn support(detections: &[Detection], inliers: &[usize], bounce: Option<Bounce>) -> ArcSpans {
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
        let mut gap = two_arc_ode::IMPACT_GAP_S as f32;
        let mut last = time(inliers[pre - 1]);
        for &i in &inliers[pre..] {
            let t = time(i);
            if t - last > gap || t - event.time_s > 0.60 {
                break;
            }
            last = t;
            gap = two_arc_ode::REBOUND_GAP_S as f32;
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
    event: Option<Bounce>,
    spans: ArcSpans,
    fallback: Option<(f32, f32)>,
    retry: bool,
}

// Short rebounds sometimes have a strong phase change but only two trusted
// post-bounce depths. Use the other pixels for an ODE check, retaining their
// original confidence and an incoming-only fallback if refinement fails.
fn rebound_pixel(neural: &Neural, index: usize) -> bool {
    neural.confidence[index] >= 0.15 && neural.phase[index] >= 1.0
}

fn retry_bounce(detections: &[Detection], neural: &Neural) -> Option<(Bounce, ArcSpans)> {
    let mut candidates: Vec<_> = (0..detections.len())
        .filter(|&i| neural.confidence[i] >= CONFIDENCE || rebound_pixel(neural, i))
        .collect();
    let event = detect_bounce(detections, neural, &candidates)?;
    let after = candidates.partition_point(|&i| detections[i].time_s <= event.time_s);
    let first = candidates.get(after..after + 4)?;
    if first
        .iter()
        .filter(|&&i| neural.confidence[i] >= CONFIDENCE)
        .count()
        < 2
        || detections[first[3]].time_s - detections[first[0]].time_s
            > two_arc_ode::REBOUND_GAP_S as f32 + 2. * two_arc::cadence(detections)
    {
        return None;
    }
    candidates
        .retain(|&i| detections[i].time_s > event.time_s || neural.confidence[i] >= CONFIDENCE);
    let spans = support(detections, &candidates, Some(event));
    spans[1]?;
    Some((event, spans))
}

fn fallback_span(
    detections: &[Detection],
    neural: &Neural,
    inliers: &[usize],
    event: Option<Bounce>,
) -> Option<(f32, f32)> {
    // Two consecutive positive phases end the incoming arc even when the
    // rebound is too short for an ODE fit. Mask isolated positives separately.
    let limit = event.map_or(f32::INFINITY, |bounce| bounce.time_s);
    let end = inliers
        .windows(2)
        .position(|w| neural.phase[w[0]] > 0. && neural.phase[w[1]] > 0.)
        .unwrap_or(inliers.len());
    let incoming: Vec<_> = inliers[..end]
        .iter()
        .copied()
        .take_while(|&i| detections[i].time_s <= limit)
        .filter(|&i| neural.phase[i] <= 0.)
        .collect();
    support(detections, &incoming, None)[0]
}

fn plan(example: &Example, neural: &Neural) -> Plan {
    let detections = &example.input.detections;
    let inliers = reliable(neural);
    let mut event = detect_bounce(detections, neural, &inliers);
    let mut spans = support(detections, &inliers, event);
    let mut retry = false;
    if event.is_none()
        && spans[0].is_some()
        && let Some((bounce, retry_spans)) = retry_bounce(detections, neural)
    {
        event = Some(bounce);
        spans = retry_spans;
        retry = true;
    }
    Plan {
        event,
        spans,
        fallback: fallback_span(detections, neural, &inliers, event),
        retry,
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
    let mut weights = vec![0.; 2 * b * tokens];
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
                if prediction.phase[j] <= 0. {
                    weights[b * tokens + row] = p;
                }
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
    let w = tensor(weights, [2 * b, tokens], device);
    let values = values(grid.solve(Tensor::cat(vec![x.clone(), x], 0), w));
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

fn ode_case(
    example: &Example,
    neural: &Neural,
    curve: &Curve,
    event: Bounce,
    retry: bool,
) -> two_arc_ode::Case {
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
    for (i, d) in example.input.detections.iter().enumerate() {
        let p = neural.confidence[i];
        let extra = retry && d.time_s > t && rebound_pixel(neural, i);
        if (p < CONFIDENCE && !extra) || d.time_s < pre.0 || d.time_s > post.1 {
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
        depth_anchor_sigma_m: None,
    }
}

fn infer_landing(curve: &Curve, spin: [f32; 2]) -> Option<Vec3> {
    let end = curve.spans[0]?.1;
    let pos = curve.point(end, 0).map(f64::from);
    let velocity = curve.velocity(end, 0).map(f64::from);
    extrapolate_landing(pos, velocity, spin)
}

fn extrapolate_landing(pos: [f64; 3], velocity: [f64; 3], spin: [f32; 2]) -> Option<Vec3> {
    let h = velocity[0].hypot(velocity[1]);
    if pos[2] < BALL_RADIUS_M
        || velocity[2] >= -0.5
        || h <= 0.5
        || pos.iter().chain(&velocity).any(|v| !v.is_finite())
    {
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
    // At most 240 ms of unobserved descent. A longer projection can turn
    // an unobserved rebound into a plausible-looking second landing.
    for _ in 0..12 {
        let next = aero.integrate(state, 0.02);
        if next.position_m[2] <= BALL_RADIUS_M {
            let fraction =
                (state.position_m[2] - BALL_RADIUS_M) / (state.position_m[2] - next.position_m[2]);
            let p = std::array::from_fn(|j| {
                (state.position_m[j] + fraction * (next.position_m[j] - state.position_m[j])) as f32
            });
            return ((-5.0..=29.0).contains(&p[0])
                && (-4.0..=15.0).contains(&p[1])
                && p[2].is_finite())
            .then_some(p);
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
    #[serde(skip_serializing_if = "Option::is_none")]
    midpoint: Option<[f64; 2]>,
    id: String,
    method: &'static str,
    reason: Option<&'static str>,
    detected_bounce: Option<Bounce>,
    refined_bounce_s: Option<f64>,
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
    neural: Neural,
    plan: &Plan,
    controls: (Controls, Controls),
    spin_sigma_scale: f64,
    depth_anchor_sigma_m: Option<f64>,
    surface: two_arc_ode::Surface,
    one_arc_seed: bool,
) -> ResultRow {
    let input = &example.input;
    let mut row = ResultRow {
        midpoint: None,
        id: example.id.clone(),
        method: "unresolved",
        reason: Some("insufficient_incoming_support"),
        detected_bounce: plan.event,
        refined_bounce_s: None,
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
        let mut case = ode_case(example, &neural, &curve, event, plan.retry);
        case.depth_anchor_sigma_m = depth_anchor_sigma_m;
        match two_arc_ode::fit_surface(&case, surface) {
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
                row.spin = fit.spin_with_sigma_scale(spin_sigma_scale);
                return row;
            }
            Err(_) if plan.retry => {
                row.detected_bounce = None;
                row.reason = Some("no_bounce_detected");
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
    if one_arc_seed {
        let mid = (first + last) * 0.5;
        row.midpoint = input
            .detections
            .iter()
            .zip(&neural.depth)
            .zip(&neural.confidence)
            .filter(|&((d, &depth), &p)| {
                d.time_s >= first
                    && d.time_s <= last
                    && p >= CONFIDENCE
                    && depth.is_finite()
                    && depth > 0.
            })
            .map(|((d, &depth), _)| [d.time_s as f64, depth as f64])
            .min_by(|a, b| {
                (a[0] - mid as f64)
                    .abs()
                    .total_cmp(&(b[0] - mid as f64).abs())
            });
    }
    row.method = "one_arc_spline";
    row.landing_m = infer_landing(&curve, neural.spin);
    metric(&mut row, example, first, last, last, |t| curve.point(t, 0));
    row
}

pub(crate) fn infer(args: InferArgs, dev: &Device) -> Result<()> {
    ensure!(
        (0.0..=1.0).contains(&args.surface.friction)
            && (0.0..=1.0).contains(&args.surface.tangential_restitution)
            && args.surface.forward_sigma.is_finite()
            && args.surface.forward_sigma > 0.,
        "invalid bounce parameters"
    );
    ensure!(args.batch_size > 0, "batch size must be positive");
    let (model, spin_sigma_scale, saved_sigma) = load_model(&args.checkpoint, dev)?;
    let depth_anchor_sigma_m = args.depth_anchor_sigma_m.or(saved_sigma);
    ensure!(
        depth_anchor_sigma_m.is_none_or(|s| s.is_finite() && s > 0.0),
        "depth anchor sigma must be positive and finite"
    );
    let inputs = BufReader::new(File::open(&args.inputs)?).lines();
    let mut output = BufWriter::new(File::create_new(&args.output)?);
    let mut examples = Vec::with_capacity(args.batch_size);
    let mut timings = [0.0; 2];
    let mut n = 0;
    let mut batch_count = 0;
    let mut run = |examples: &[Example]| -> Result<()> {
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
            .map(|(e, p)| plan(e, p))
            .collect();
        let controls = fit_controls(examples, &predictions, &plans, dev);
        for (((example, prediction), plan), controls) in
            examples.iter().zip(predictions).zip(&plans).zip(controls)
        {
            let row = reconstruct(
                example,
                prediction,
                plan,
                controls,
                spin_sigma_scale,
                depth_anchor_sigma_m,
                args.surface,
                args.one_arc_seed,
            );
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
        examples.push(example);
        if examples.len() == args.batch_size {
            run(&examples)?;
            examples.clear();
        }
    }
    run(&examples)?;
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

    fn track() -> (Vec<Detection>, Neural) {
        let detections: Vec<_> = (0..24)
            .map(|j| Detection {
                time_s: j as f32 / 60.0,
                pixel: [50., 50.],
            })
            .collect();
        let neural = Neural {
            depth: vec![10.; 24],
            confidence: vec![0.95; 24],
            phase: [-5.; 12].into_iter().chain([5.; 12]).collect(),
            spin: [0.; 2],
            stroke: 0,
        };
        (detections, neural)
    }

    #[test]
    fn automatically_brackets_the_phase_change_and_abstains_on_single_arcs() {
        let (detections, mut neural) = track();
        let bounce = detect_bounce(&detections, &neural, &reliable(&neural)).unwrap();
        assert_eq!(
            bounce.bracket_s,
            [detections[11].time_s, detections[12].time_s]
        );
        neural.phase.fill(-5.);
        assert!(detect_bounce(&detections, &neural, &reliable(&neural)).is_none());
        neural.phase[12..].fill(5.);
        neural.confidence[14..].fill(0.1);
        assert!(detect_bounce(&detections, &neural, &reliable(&neural)).is_none());
        assert!(retry_bounce(&detections, &neural).is_none());
        neural.confidence[14..16].fill(0.25);
        let (retry, _) = retry_bounce(&detections, &neural).unwrap();
        assert_eq!(retry.bracket_s, bounce.bracket_s);
        neural.confidence[13] = 0.25;
        assert!(retry_bounce(&detections, &neural).is_none());
    }

    #[test]
    fn strong_phase_flip_bridges_occlusions_without_sliding_the_split() {
        let (mut detections, mut neural) = track();
        let trusted = reliable(&neural);
        for d in &mut detections[12..] {
            d.time_s += 0.20; // 217 ms across impact
        }
        for d in &mut detections[14..] {
            d.time_s += 0.10; // 117 ms after two rebound frames
        }
        let event = detect_bounce(&detections, &neural, &trusted).unwrap();
        assert_eq!(
            event.bracket_s,
            [detections[11].time_s, detections[12].time_s]
        );
        let spans = support(&detections, &trusted, Some(event));
        assert_eq!(spans[1], Some((event.time_s, detections[23].time_s)));

        neural.phase[12..16].fill(0.2);
        assert!(detect_bounce(&detections, &neural, &trusted).is_none());
        neural.phase[12..].fill(5.);
        for d in &mut detections[12..] {
            d.time_s += 0.04;
        }
        assert!(detect_bounce(&detections, &neural, &trusted).is_none());
    }

    #[test]
    fn cannot_borrow_a_negative_phase_to_make_four_rebound_points() {
        let (detections, mut neural) = track();
        neural.phase[..21].fill(-5.);
        assert!(detect_bounce(&detections, &neural, &reliable(&neural)).is_none());
    }

    #[test]
    fn fallback_ends_before_a_short_rebound_even_without_a_proposal() {
        let (detections, mut neural) = track();
        neural.phase[4] = 3.; // isolated positive does not end a flight
        neural.phase[14..].fill(-5.);
        let trusted = reliable(&neural);
        assert!(detect_bounce(&detections, &neural, &trusted).is_none());
        assert_eq!(
            fallback_span(&detections, &neural, &trusted, None),
            Some((0., detections[11].time_s))
        );
        neural.phase[..6].fill(5.);
        assert!(fallback_span(&detections, &neural, &trusted, None).is_none());
    }

    #[test]
    fn fallback_landing_requires_nearby_descent_and_plausible_coordinates() {
        let estimate = |x, y, z, vz| extrapolate_landing([x, y, z], [12., 0., vz], [0.; 2]);
        let p = estimate(18., 5., 0.5, -3.).unwrap();
        assert!((18.0..21.0).contains(&p[0]));
        assert!((p[2] - BALL_RADIUS_M as f32).abs() < 1e-6);
        assert!(estimate(18., 5., 0.05, 0.8).is_none());
        assert!(estimate(18., 5., 0.05, -0.5).is_none());
        assert!(estimate(18., 5., 2., -3.).is_none());
        for (x, y) in [(-9., 5.), (28.9, 5.), (18., -4.1), (18., 15.1)] {
            assert!(estimate(x, y, 0.5, -3.).is_none());
        }
    }
}
