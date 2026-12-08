use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use clap::Args;
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

use crate::{
    adamw,
    data::{
        BounceMark, BounceTruth, Detection, Example, RayTruth, ScoreFrame, ShotInput, Trajectory,
    },
    geometry::{Camera, Vec3, norm, sub, turn_direction, turn_point},
    load,
    model::{Batch, RayTraining, ShotModel, huber},
    motion::{DRAG, FlightKind, GRAVITY, tensor},
    optimize, ray_inference,
    ray_spline::{CONTROLS, MIN_SPAN_S},
    two_arc::contact_basis,
    write_json,
};

/// Differentiable supervision for the marked geometry. Each arc has its own
/// velocity target. The outgoing fit uses only clean outgoing ray candidates.
pub struct BounceBatch {
    basis: Tensor<3>,
    derivative: Tensor<3>,
    contact: Tensor<3>,
    before: Tensor<3>,
    after: Tensor<3>,
    mask_contact: Tensor<3>,
    mask_before: Tensor<3>,
    mask_after: Tensor<3>,
    elapsed: Tensor<3>,
    target_out: Tensor<3>,
    mask_out: Tensor<3>,
}

impl BounceBatch {
    pub fn new(examples: &[Example], tokens: usize, device: &Device) -> Option<Self> {
        if !examples.iter().any(|e| e.bounce_truth.is_some()) {
            return None;
        }
        let n = examples.len();
        let mut basis = vec![0.; n * CONTROLS];
        let mut derivative = basis.clone();
        let mut contact = vec![0.; n * 3];
        let mut before = contact.clone();
        let mut after = contact.clone();
        let mut mask_contact = vec![0.; n];
        let mut mask_before = mask_contact.clone();
        let mut mask_after = mask_contact.clone();
        let mut elapsed = vec![0.; n * tokens];
        let mut target_out = vec![0.; n * tokens * 3];
        let mut mask_out = elapsed.clone();
        for (i, e) in examples.iter().enumerate() {
            let Some(truth) = &e.bounce_truth else {
                continue;
            };
            let Some(span) = e.input.span() else { continue };
            if span.1 - span.0 < MIN_SPAN_S || truth.time_s < span.0 || truth.time_s > span.1 + 0.12
            {
                continue;
            }
            let opposite = e.input.camera.opposite_end();
            let p = |v| if opposite { turn_point(v) } else { v };
            let v = |v| if opposite { turn_direction(v) } else { v };
            let (position, velocity) = contact_basis(span, truth.time_s);
            basis[i * CONTROLS..(i + 1) * CONTROLS].copy_from_slice(&position);
            derivative[i * CONTROLS..(i + 1) * CONTROLS].copy_from_slice(&velocity);
            contact[i * 3..i * 3 + 3].copy_from_slice(&p(truth.contact_m));
            mask_contact[i] = 1.;
            if let Some(valid) = truth.before_m_s {
                before[i * 3..i * 3 + 3].copy_from_slice(&v(valid));
                mask_before[i] = 1.;
            }
            let mut count = 0;
            let mut first = None;
            let mut last = None;
            for (j, detection) in e.input.rebound_range().enumerate() {
                let t = e.input.outgoing_detections[detection].time_s - truth.time_s;
                if !truth.outgoing_clean[detection] || t <= 0. {
                    continue;
                }
                let bin = i * tokens + e.input.detections.len() + j;
                elapsed[bin] = t;
                mask_out[bin] = 1.;
                target_out[bin * 3..bin * 3 + 3]
                    .copy_from_slice(&p(truth.outgoing_positions_m[detection]));
                count += 1;
                first.get_or_insert(t);
                last = Some(t);
            }
            if count >= 3
                && last.unwrap() - first.unwrap() >= 0.025
                && let Some(valid) = truth.after_m_s
            {
                after[i * 3..i * 3 + 3].copy_from_slice(&v(valid));
                mask_after[i] = 1.;
            }
        }
        Some(Self {
            basis: tensor(basis, [n, 1, CONTROLS], device),
            derivative: tensor(derivative, [n, 1, CONTROLS], device),
            contact: tensor(contact, [n, 1, 3], device),
            before: tensor(before, [n, 1, 3], device),
            after: tensor(after, [n, 1, 3], device),
            mask_contact: tensor(mask_contact, [n, 1, 1], device),
            mask_before: tensor(mask_before, [n, 1, 1], device),
            mask_after: tensor(mask_after, [n, 1, 1], device),
            elapsed: tensor(elapsed, [n, tokens, 1], device),
            target_out: tensor(target_out, [n, tokens, 3], device),
            mask_out: tensor(mask_out, [n, tokens, 1], device),
        })
    }

    pub fn loss(
        &self,
        controls: Tensor<3>,
        origins: Tensor<3>,
        candidates: Tensor<3>,
    ) -> Tensor<1> {
        let mean = |error: Tensor<3>, mask: Tensor<3>| {
            (huber(error).mean_dim(2) * mask.clone()).sum() / mask.sum().clamp_min(1.)
        };
        let contact = self.basis.clone().matmul(controls.clone()) + origins.clone();
        let before = self.derivative.clone().matmul(controls);
        let mut result = mean(
            contact.clone() - self.contact.clone(),
            self.mask_contact.clone(),
        ) + mean(
            (before - self.before.clone()) / 10.,
            self.mask_before.clone(),
        );
        let observed = candidates + origins;
        result = result
            + mean(
                observed.clone() - self.target_out.clone(),
                self.mask_out.clone(),
            );
        let elapsed = self.elapsed.clone();
        let displacement = observed - contact.clone();
        let gravity = tensor(vec![0., 0., GRAVITY], [1, 1, 3], &elapsed.device());
        let t_squared = elapsed.clone().square();
        let estimate = |acceleration: Tensor<3>| {
            ((displacement.clone() - acceleration * t_squared.clone() * 0.5) * elapsed.clone())
                .sum_dim(1)
                / t_squared.clone().sum_dim(1).clamp_min(1e-6)
        };
        let v = estimate(gravity.clone());
        let speed = (v.clone().square().sum_dim(2) + 1e-8).sqrt();
        // One force update is sufficient for the short differentiable training
        // surrogate. Inference integrates the same force with RK4.
        let after = estimate(gravity.clone() - v * speed * DRAG);
        let speed = (after.clone().square().sum_dim(2) + 1e-8).sqrt();
        let path = contact
            + after.clone() * elapsed
            + (gravity - after.clone() * speed * DRAG) * t_squared * 0.5;
        result
            + mean((after - self.after.clone()) / 10., self.mask_after.clone())
            + mean(
                path - self.target_out.clone(),
                self.mask_out.clone() * self.mask_after.clone(),
            )
    }
}

#[derive(Args)]
pub struct TrainArgs {
    checkpoint: PathBuf,
    examples: PathBuf,
    output: PathBuf,
    #[arg(long, default_value_t = 3)]
    epochs: usize,
    #[arg(long, default_value_t = 128)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.00005)]
    learning_rate: f64,
}

#[derive(Args)]
pub struct EvaluateArgs {
    checkpoint: PathBuf,
    examples: PathBuf,
    output: PathBuf,
    #[arg(long, default_value = "test", value_parser = ["train","validation","test"])]
    split: String,
    #[arg(long, default_value_t = 128)]
    batch_size: usize,
    #[arg(long, default_value_t = 32)]
    latency_views: usize,
    #[arg(long, default_value = "jitter", value_parser = ["exact","jitter"])]
    clock: String,
    #[arg(long, default_value = "clean", value_parser = ["clean","wrong-track"])]
    condition: String,
}

#[derive(Deserialize)]
struct Outgoing {
    frame: usize,
    #[serde(flatten)]
    detection: Detection,
}
#[derive(Deserialize)]
struct Tracks {
    clean: Vec<Outgoing>,
    wrong_track: Vec<Outgoing>,
}
#[derive(Deserialize)]
struct Marks {
    exact: BounceMark,
    jitter: BounceMark,
}
#[derive(Deserialize)]
struct Observation {
    id: String,
    region: usize,
    eligible: bool,
    camera: Camera,
    detections: Vec<Detection>,
    marks: Marks,
    outgoing: Tracks,
}
#[derive(Deserialize)]
struct ViewReference {
    id: String,
    region: usize,
    incoming_times_s: Vec<f32>,
    incoming_positions_m: Vec<Vec3>,
    wrong_frames: Vec<usize>,
}
#[derive(Deserialize)]
struct Samples {
    times_s: Vec<f32>,
    positions_m: Vec<Vec3>,
}
impl Samples {
    fn at(&self, t: f32) -> Vec3 {
        let i = self
            .times_s
            .partition_point(|x| *x <= t)
            .clamp(1, self.times_s.len() - 1);
        let u = (t - self.times_s[i - 1]) / (self.times_s[i] - self.times_s[i - 1]);
        std::array::from_fn(|j| {
            self.positions_m[i - 1][j] + u * (self.positions_m[i][j] - self.positions_m[i - 1][j])
        })
    }
}
#[derive(Deserialize)]
struct Limit {
    velocity_m_s: Option<Vec3>,
}
#[derive(Deserialize)]
struct Reference {
    id: String,
    split: String,
    time_s: f32,
    xy_m: [f32; 2],
    before: Limit,
    after: Limit,
    incoming: Trajectory,
    outgoing: Samples,
}

struct Dataset {
    refs: HashMap<String, Reference>,
    rows: Vec<(Observation, ViewReference)>,
}
impl Dataset {
    fn read(root: &Path, split: &str) -> Result<Self> {
        let lines = |name: &str| -> Result<_> {
            let path = root.join(name);
            Ok(
                BufReader::new(File::open(&path).with_context(|| path.display().to_string())?)
                    .lines(),
            )
        };
        let mut refs = HashMap::new();
        for line in lines("shot-reference.jsonl")? {
            let r: Reference = serde_json::from_str(&line?)?;
            if r.split == split {
                refs.insert(r.id.clone(), r);
            }
        }
        let mut view = lines(&format!("{split}-view-reference.jsonl"))?;
        let mut rows = Vec::new();
        for line in lines(&format!("{split}-observations.jsonl"))? {
            let obs: Observation = serde_json::from_str(&line?)?;
            let score: ViewReference =
                serde_json::from_str(&view.next().context("missing view reference")??)?;
            ensure!(
                obs.id == score.id && obs.region == score.region,
                "unpaired observation export"
            );
            ensure!(refs.contains_key(&obs.id), "missing shot reference");
            rows.push((obs, score));
        }
        ensure!(
            view.next().is_none() && !rows.is_empty(),
            "invalid view cohort"
        );
        Ok(Self { refs, rows })
    }

    fn example(
        &self,
        (obs, view): &(Observation, ViewReference),
        mark: BounceMark,
        window_s: f32,
        wrong: bool,
        mut rng: Option<&mut ChaCha8Rng>,
    ) -> Example {
        let reference = &self.refs[&obs.id];
        let mut outgoing = Vec::new();
        let mut correct = Vec::new();
        let mut positions = Vec::new();
        let track = if wrong {
            &obs.outgoing.wrong_track
        } else {
            &obs.outgoing.clean
        };
        let last = obs.detections.last().map_or(0., |d| d.time_s);
        for p in track.iter().filter(|p| {
            p.detection.time_s > last.max(mark.time_s)
                && p.detection.time_s <= mark.time_s + window_s
        }) {
            outgoing.push(p.detection.clone());
            correct.push(!wrong || !view.wrong_frames.contains(&p.frame));
            positions.push(reference.outgoing.at(p.detection.time_s));
        }
        // The archived distractor was drawn across the full rebound and can
        // miss the short window. Augment it there during training when needed.
        if wrong
            && correct.iter().all(|x| *x)
            && outgoing.len() >= 3
            && let Some(rng) = rng.as_mut()
        {
            let count = rng.random_range(2..=outgoing.len().min(4));
            let start = rng.random_range(0..=outgoing.len() - count);
            let block = &mut outgoing[start..start + count];
            for sign in [1., -1.] {
                let shift = [sign * (obs.camera.image_size_px[0] / 100.), sign * 9.];
                if block.iter().all(|d| {
                    obs.camera
                        .contains([d.pixel[0] + shift[0], d.pixel[1] + shift[1]])
                }) {
                    for d in block {
                        d.pixel = [d.pixel[0] + shift[0], d.pixel[1] + shift[1]];
                    }
                    correct[start..start + count].fill(false);
                    break;
                }
            }
        }
        let frames: Vec<_> = view
            .incoming_times_s
            .iter()
            .enumerate()
            .map(|(frame, &time_s)| ScoreFrame { frame, time_s })
            .collect();
        Example {
            render_camera: None,
            id: obs.id.clone(),
            region: obs.region,
            input: ShotInput {
                duration_s: reference.incoming.duration().max(last),
                camera: obs.camera.clone(),
                detections: obs.detections.clone(),
                bounce: Some(mark),
                outgoing_detections: outgoing,
                pre_contact: None,
                score_frames: frames.clone(),
            },
            path: Some(reference.incoming.nodes()),
            stroke: None,
            spin: None,
            missing_count: 0,
            wrong_track: correct.contains(&false),
            ray_truth: Some(RayTruth {
                clean: Some(vec![true; obs.detections.len()]),
                frames,
                positions: view.incoming_positions_m.clone(),
                velocities: view
                    .incoming_times_s
                    .iter()
                    .map(|&t| reference.incoming.sample(t).1)
                    .collect(),
            }),
            bounce_truth: Some(BounceTruth {
                time_s: reference.time_s,
                contact_m: [reference.xy_m[0], reference.xy_m[1], 0.033],
                before_m_s: reference.before.velocity_m_s,
                after_m_s: reference.after.velocity_m_s,
                outgoing_positions_m: positions,
                outgoing_clean: correct,
            }),
        }
    }
}

pub fn train(args: TrainArgs, device: &Device) -> Result<()> {
    ensure!(
        args.epochs > 0
            && args.batch_size > 0
            && args.learning_rate.is_finite()
            && args.learning_rate > 0.,
        "invalid marked-bounce training settings"
    );
    ensure!(
        !args.output.exists(),
        "use a new two-arc checkpoint directory"
    );
    let data = Dataset::read(&args.examples, "train")?;
    let train_device = device.clone().autodiff();
    let (model, mut cfg) = load(&args.checkpoint, &train_device)?;
    let settings = cfg
        .ray_spline
        .context("two-arc training requires a ray spline checkpoint")?;
    train_device.seed(cfg.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let mut model = model.train();
    let mut optimizer = adamw();
    let mut steps = 0;
    let mut examples_by_kind: HashMap<&str, usize> = HashMap::new();
    let training = RayTraining {
        settings,
        warmup: false,
        depth_motion_loss: cfg.depth_motion_loss,
        acceleration_loss_weight: cfg.acceleration_loss_weight,
    };
    let mut losses = vec![];
    for epoch in 0..args.epochs {
        let mut examples = Vec::with_capacity(data.rows.len());
        for row in &data.rows {
            let mark = if rng.random_bool(0.5) {
                row.0.marks.jitter
            } else {
                row.0.marks.exact
            };
            let window = match rng.random_range(0..10) {
                0..=1 => 0.,
                2 => 0.05,
                3 => 0.10,
                _ => 0.15,
            };
            let wrong = rng.random_bool(0.30);
            let example = data.example(row, mark, window, wrong, Some(&mut rng));
            let variant = match (
                example.input.outgoing_detections.is_empty(),
                example.wrong_track,
                window < 0.15,
            ) {
                (true, ..) => "missing",
                (_, true, _) => "corrupted",
                (_, _, true) => "cropped",
                _ => "full",
            };
            *examples_by_kind.entry(variant).or_default() += 1;
            examples.push(example);
        }
        examples.sort_by_key(|e| e.input.detections.len() + e.input.rebound_range().len());
        let mut batches: Vec<_> = examples.chunks(args.batch_size).collect();
        batches.shuffle(&mut rng);
        let mut epoch_loss = 0.;
        for batch in &batches {
            let batch = Batch::with_ray_inputs(
                batch,
                FlightKind::RaySpline,
                model.ray_inputs(),
                &train_device,
            );
            let loss = batch.loss_with_spline(
                model.forward(&batch),
                FlightKind::RaySpline,
                &cfg.normalization,
                false,
                cfg.flight_objective,
                cfg.position,
                Some(training),
                None,
            );
            let (changed, loss) = optimize(model, &mut optimizer, loss, args.learning_rate, steps)?;
            model = changed;
            steps += 1;
            epoch_loss += loss;
        }
        let loss = epoch_loss / batches.len() as f32;
        println!(
            "epoch {} mean training loss {:.6} ({} updates)",
            epoch + 1,
            loss,
            steps
        );
        losses.push(loss);
    }
    fs::create_dir_all(&args.output)?;
    cfg.steps = steps;
    cfg.batch_size = args.batch_size;
    cfg.learning_rate = args.learning_rate;
    cfg.training_shots = data.refs.len();
    cfg.warmup_epochs = None;
    model
        .valid()
        .save_file(args.output.join("weights.bpk"))
        .map_err(|e| anyhow::anyhow!("save two-arc weights: {e:?}"))?;
    write_json(&args.output.join("model.json"), &cfg)?;
    write_json(
        &args.output.join("two-arc-training.json"),
        &json!({
            "initial_checkpoint":args.checkpoint,"training_shots":data.refs.len(),"epochs":args.epochs,
            "views_per_epoch":data.rows.len(),"updates":steps,"examples_by_kind":examples_by_kind,"mean_loss":losses
        }),
    )
}

fn infer(
    model: &ShotModel,
    cfg: &crate::Checkpoint,
    examples: &[Example],
    device: &Device,
) -> Vec<Value> {
    let settings = cfg.ray_spline.unwrap();
    let observed: Vec<_> = examples
        .iter()
        .map(|e| Example::observations(e.input.clone()))
        .collect();
    ray_inference::predict(
        model,
        &observed,
        &cfg.normalization,
        settings,
        device,
        false,
    )
    .iter()
    .zip(examples)
    .map(|(result, ex)| ray_inference::output(ex, result, false, settings))
    .collect()
}

fn score(output: &Value, example: &Example) -> Value {
    let truth = example.bounce_truth.as_ref().unwrap();
    let track = example.ray_truth.as_ref().unwrap();
    let distance = |p: Vec3, q: Vec3| norm(sub(p, q));
    let as_vec = |value: &Value| serde_json::from_value::<Vec3>(value.clone()).ok();
    let mut errors = vec![];
    let mut previous = None;
    let (mut predicted_distance, mut reference_distance) = (0., 0.);
    let mut first_time = None;
    let mut last_time = None;
    for sample in output["metric_track"]["samples"].as_array().unwrap() {
        let frame = sample["frame"].as_u64().unwrap() as usize;
        let p = ["x_m", "y_m", "z_m"].map(|axis| sample[axis].as_f64().unwrap() as f32);
        let q = track.positions[frame];
        errors.push(distance(p, q).powi(2));
        if let Some((pred, reference)) = previous {
            predicted_distance += distance(pred, p);
            reference_distance += distance(reference, q);
        }
        previous = Some((p, q));
        first_time.get_or_insert(track.frames[frame].time_s);
        last_time = Some(track.frames[frame].time_s);
    }
    let incoming_speed = first_time
        .zip(last_time)
        .filter(|(a, b)| b > a)
        .map(|(a, b)| 3.6 * (predicted_distance - reference_distance).abs() / (b - a));
    let outgoing_errors: Vec<_> = output["bounce"]["outgoing_path"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|sample| {
            let t = sample["time_s"].as_f64()? as f32;
            let i = example
                .input
                .outgoing_detections
                .binary_search_by(|d| d.time_s.total_cmp(&t))
                .ok()?;
            Some(
                distance(
                    as_vec(&sample["position_m"])?,
                    truth.outgoing_positions_m[i],
                )
                .powi(2),
            )
        })
        .collect();
    let landing = as_vec(&output["bounce"]["contact_m"])
        .map(|p| (p[0] - truth.contact_m[0]).hypot(p[1] - truth.contact_m[1]));
    let outgoing_speed = output["bounce"]["outgoing_impact_speed_kmh"]
        .as_f64()
        .zip(truth.after_m_s)
        .map(|(s, v)| (s - f64::from(3.6 * norm(v))).abs());
    let outgoing_velocity = as_vec(&output["bounce"]["outgoing_velocity_m_s"])
        .zip(truth.after_m_s)
        .map(|(v, expected)| distance(v, expected));
    json!({
        "id":example.id,"region":example.region,"method":output["bounce"]["estimate_used"],
        "fallback":output["bounce"]["fallback_reason"], "landing_error_m":landing,
        "incoming_path_rmse_m":(!errors.is_empty()).then(||(errors.iter().sum::<f32>()/errors.len() as f32).sqrt()),
        "incoming_average_speed_error_kmh":incoming_speed,
        "outgoing_path_rmse_m":(!outgoing_errors.is_empty()).then(||
            (outgoing_errors.iter().sum::<f32>()/outgoing_errors.len() as f32).sqrt()),
        "outgoing_impact_speed_error_kmh":outgoing_speed, "outgoing_velocity_error_m_s":outgoing_velocity,
        "time_error_s":output["bounce"]["time_s"].as_f64().map(|t|t-f64::from(truth.time_s)),
    })
}

pub fn evaluate(args: EvaluateArgs, device: &Device) -> Result<()> {
    ensure!(args.batch_size > 0, "invalid batch size");
    let (model, cfg) = load(&args.checkpoint, device)?;
    cfg.ray_spline
        .context("two-arc evaluation requires a ray spline checkpoint")?;
    let data = Dataset::read(&args.examples, &args.split)?;
    let wrong = args.condition == "wrong-track";
    let examples: Vec<_> = data
        .rows
        .iter()
        .filter(|(r, _)| r.eligible)
        .filter_map(|row| {
            let mark = if args.clock == "exact" {
                row.0.marks.exact
            } else {
                row.0.marks.jitter
            };
            let e = data.example(row, mark, 0.15, wrong, None);
            (!wrong || e.wrong_track).then_some(e)
        })
        .collect();
    let mut records = Vec::with_capacity(examples.len());
    for batch in examples.chunks(args.batch_size) {
        let masked: Vec<_> = batch
            .iter()
            .cloned()
            .map(|mut e| {
                e.input.outgoing_detections.clear();
                e
            })
            .collect();
        let baseline = infer(&model, &cfg, &masked, device);
        for ((after, before), ex) in infer(&model, &cfg, batch, device)
            .iter()
            .zip(&baseline)
            .zip(batch)
        {
            records.push(json!({"masked":score(before,ex),"marked":score(after,ex)}));
        }
    }
    let mut latency = vec![];
    let latency_count = args.latency_views.min(examples.len());
    let candidates: Vec<_> = examples
        .iter()
        .zip(&records)
        .filter_map(|(ex, r)| (r["marked"]["method"] == "shared").then_some(ex))
        .collect();
    for i in 0..latency_count.min(candidates.len()) {
        let ex = candidates[i * candidates.len() / latency_count];
        let session = std::slice::from_ref(ex);
        let mut masked = ex.clone();
        masked.input.outgoing_detections.clear();
        let masked = std::slice::from_ref(&masked);
        if i == 0 {
            let _ = infer(&model, &cfg, session, device);
            let _ = infer(&model, &cfg, masked, device);
        }
        let timed = |examples: &[Example]| {
            let start = Instant::now();
            let out = infer(&model, &cfg, examples, device);
            (
                start.elapsed().as_secs_f64() * 1000.,
                out[0]["bounce"]["estimate_used"].clone(),
            )
        };
        let (two_arc, mode) = timed(session);
        let (one_arc, _) = timed(masked);
        latency.push(json!({"marked_ms":two_arc,"masked_ms":one_arc,"marked_method":mode}));
    }
    let shots: HashSet<_> = examples.iter().map(|e| &e.id).collect();
    write_json(
        &args.output,
        &json!({"views":examples.len(),"shots":shots.len(),
        "clock":args.clock,"condition":args.condition,"latency":latency,"views_scores":records}),
    )
}
