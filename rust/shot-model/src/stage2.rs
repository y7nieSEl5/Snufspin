//! Fresh coupled-ray training on the real-physics export.

use anyhow::{Context, Result, ensure};
use burn::{
    prelude::*,
    tensor::activation::{log_softmax, sigmoid, softplus},
};
use clap::Args;
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use snufspin_shot::physics::{AIR_AREA_OVER_TWICE_MASS_PER_M, BALL_RADIUS_M, GRAVITY_M_S2};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

use crate::{
    adamw,
    coupled_spline::{CONTROLS, TwoArcFitGrid, force_rows, position_row, velocity_row},
    data::{Example, STROKES, ShotInput, Trajectory},
    geometry::{Vec3, dot, norm, sub, turn_direction, turn_point},
    model::{Batch, Prediction, RayInputs, ShotModel, huber},
    motion::{FlightKind, tensor},
    optimize, read_json, write_json,
};

const SAMPLES: usize = 9;
const FORCE_SAMPLES: usize = 6;
pub(crate) const SPIN_SCALE: [f32; 2] = [150., 150.];

#[derive(Args)]
pub struct TrainArgs {
    dataset: PathBuf,
    output: PathBuf,
    #[arg(long, default_value_t = 48)]
    epochs: usize,
    #[arg(long, default_value_t = 3)]
    warmup_epochs: usize,
    #[arg(long, default_value_t = 128)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.0003)]
    learning_rate: f64,
    #[arg(long, default_value_t = 731)]
    seed: u64,
    /// Limit training rows for an overfit or smoke run.
    #[arg(long)]
    limit: Option<usize>,
    #[arg(long, default_value_t = 1024)]
    validation_rows: usize,
    /// Use the 192-wide, five-layer encoder for the capacity comparison.
    #[arg(long)]
    wide: bool,
}

#[derive(Deserialize)]
struct Observation {
    id: String,
    input: ShotInput,
}

#[derive(Deserialize)]
struct Parameters {
    cd0: f32,
}

#[derive(Deserialize)]
struct Reference {
    id: String,
    stroke: Option<String>,
    spin_rad_s: [f32; 2],
    parameters: Parameters,
    bounce_time_s: f32,
    incoming: Trajectory,
    outgoing: Trajectory,
    incoming_clean: Vec<bool>,
    outgoing_clean: Vec<bool>,
    before_velocity_m_s: Vec3,
    after_velocity_m_s: Vec3,
}

#[derive(Clone)]
struct ArcTarget {
    span: SpanTarget,
    xyz: [Vec3; SAMPLES],
    speed: f32,
}

type SpanTarget = (f32, f32);

struct Clip {
    example: Example,
    depth: Vec<f32>,
    clean: Vec<bool>,
    split: usize,
    targets: [Option<ArcTarget>; 2],
    velocity: [Vec3; 2],
    spin: [f32; 2],
    stroke: Option<usize>,
    cd0: f32,
}

pub(crate) fn chronological(mut input: ShotInput) -> ShotInput {
    input.detections.append(&mut input.outgoing_detections);
    input
        .detections
        .sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    input.bounce = None;
    input.duration_s = input
        .detections
        .last()
        .map_or(input.duration_s, |d| d.time_s);
    input
}

fn path_row(p: Vec3, camera: &crate::geometry::Camera, opposite: bool) -> Vec3 {
    let p = if opposite { turn_point(p) } else { p };
    sub(p, camera.position_m)
}

fn clip(obs: Observation, reference: Reference) -> Result<Clip> {
    ensure!(
        obs.id == reference.id,
        "mismatching observation and reference IDs"
    );
    for path in [&reference.incoming, &reference.outgoing] {
        ensure!(
            path.times_s.windows(2).all(|w| w[0] < w[1]),
            "non-increasing trajectory timestamps on {}",
            obs.id
        );
    }
    ensure!(
        obs.input.detections.len() == reference.incoming_clean.len()
            && obs.input.outgoing_detections.len() == reference.outgoing_clean.len(),
        "wrong label length"
    );
    let opposite = obs.input.camera.opposite_end();
    let camera = if opposite {
        obs.input.camera.half_turn()
    } else {
        obs.input.camera.clone()
    };
    let paired = !obs.input.outgoing_detections.is_empty();
    let split = obs.input.detections.len();
    let mut clean = reference.incoming_clean;
    clean.extend(reference.outgoing_clean);
    let mut depth = Vec::with_capacity(clean.len());
    let arcs = [
        (&obs.input.detections, &reference.incoming),
        (&obs.input.outgoing_detections, &reference.outgoing),
    ];
    for (detections, path) in arcs {
        for detection in detections {
            let p = path.sample(detection.time_s).0;
            depth.push(dot(
                path_row(p, &camera, opposite),
                camera.ray(detection.pixel),
            ));
        }
    }
    let span = |part: &[crate::data::Detection], mask: &[bool], arc| {
        let mut times = part
            .iter()
            .zip(mask)
            .filter_map(|(p, &ok)| ok.then_some(p.time_s));
        let start = times.next()?;
        let end = times.last()?;
        let span = if !paired {
            (start, end)
        } else if arc == 0 {
            (start, reference.bounce_time_s)
        } else {
            (reference.bounce_time_s, end)
        };
        (span.1 - span.0 >= 0.075).then_some(span)
    };
    let spans = [
        span(&obs.input.detections, &clean[..split], 0),
        span(&obs.input.outgoing_detections, &clean[split..], 1),
    ];
    let targets = std::array::from_fn(|arc| {
        spans[arc].map(|span| {
            let path = arcs[arc].1;
            let xyz = std::array::from_fn(|i| {
                let time = span.0 + (span.1 - span.0) * i as f32 / (SAMPLES - 1) as f32;
                path_row(path.sample(time).0, &camera, opposite)
            });
            let speed =
                xyz.windows(2).map(|p| norm(sub(p[1], p[0]))).sum::<f32>() / (span.1 - span.0);
            ArcTarget { span, xyz, speed }
        })
    });
    let mut example = Example::observations(chronological(obs.input));
    example.id = obs.id;
    Ok(Clip {
        example,
        depth,
        clean,
        split,
        targets,
        velocity: [reference.before_velocity_m_s, reference.after_velocity_m_s]
            .map(|v| if opposite { turn_direction(v) } else { v }),
        spin: reference.spin_rad_s,
        stroke: reference
            .stroke
            .as_deref()
            .and_then(|label| STROKES.iter().position(|&s| s == label)),
        cd0: reference.parameters.cd0,
    })
}

fn read_split(directory: &Path, split: &str, limit: Option<usize>) -> Result<Vec<Clip>> {
    let obs = BufReader::new(File::open(
        directory.join(format!("{split}-observations.jsonl")),
    )?)
    .lines();
    let labels = BufReader::new(File::open(
        directory.join(format!("{split}-reference.jsonl")),
    )?)
    .lines();
    obs.zip(labels)
        .take(limit.unwrap_or(usize::MAX))
        .enumerate()
        .map(|(i, (obs, label))| {
            (|| clip(serde_json::from_str(&obs?)?, serde_json::from_str(&label?)?))()
                .with_context(|| format!("{split} line {}", i + 1))
        })
        .collect()
}

struct Labels {
    depth: Tensor<2>,
    clean: Tensor<2>,
    valid: Tensor<2>,
    phase: Tensor<2>,
    spin: Tensor<2>,
    stroke: Tensor<2, Int>,
    known_stroke: Tensor<2>,
}

impl Labels {
    fn new(clips: &[&Clip], tokens: usize, dev: &Device) -> Self {
        let b = clips.len();
        let mut depth = vec![0.0; b * tokens];
        let mut clean = vec![0.0; b * tokens];
        let mut valid = vec![0.0; b * tokens];
        let mut phase = vec![0.0; b * tokens];
        let mut spin = Vec::with_capacity(b * 2);
        let mut stroke = Vec::with_capacity(b);
        let mut known_stroke = Vec::with_capacity(b);
        for (i, c) in clips.iter().enumerate() {
            let start = i * tokens;
            let end = start + c.clean.len();
            depth[start..end].copy_from_slice(&c.depth);
            valid[start..end].fill(1.0);
            for (out, &label) in clean[start..end].iter_mut().zip(&c.clean) {
                *out = f32::from(label);
            }
            phase[start + c.split..end].fill(1.0);
            spin.extend(std::array::from_fn::<_, 2, _>(|j| {
                c.spin[j] / SPIN_SCALE[j]
            }));
            stroke.push(c.stroke.unwrap_or(0) as i64);
            known_stroke.push(f32::from(c.stroke.is_some()));
        }
        Self {
            depth: tensor(depth, [b, tokens], dev),
            clean: tensor(clean, [b, tokens], dev),
            valid: tensor(valid, [b, tokens], dev),
            phase: tensor(phase, [b, tokens], dev),
            spin: tensor(spin, [b, 2], dev),
            stroke: Tensor::from_data(TensorData::new(stroke, [b, 1]), dev),
            known_stroke: tensor(known_stroke, [b, 1], dev),
        }
    }

    fn loss(&self, prediction: &Prediction) -> Tensor<1> {
        let ray = prediction.ray.as_ref().unwrap();
        let mean = |value: Tensor<2>, mask: Tensor<2>| {
            (value * mask.clone()).sum() / mask.sum().clamp_min(1.)
        };
        let bce = |x: Tensor<2>, y: Tensor<2>| softplus(x.clone(), 1.) - x * y;
        let depth = mean(
            huber((ray.depth_m.clone() - self.depth.clone()) / 2.5),
            self.clean.clone(),
        );
        let confidence = bce(ray.confidence_logit.clone(), self.clean.clone());
        let wrong = self.valid.clone() - self.clean.clone();
        let confidence =
            0.5 * (mean(confidence.clone(), self.clean.clone()) + mean(confidence, wrong));
        let phase = bce(
            ray.phase_logit.as_ref().unwrap().clone(),
            self.phase.clone(),
        );
        let post = self.phase.clone() * self.clean.clone();
        let pre = self.clean.clone() - post.clone();
        let phase = 0.5 * (mean(phase.clone(), pre) + mean(phase, post));
        let spin = huber(prediction.spin.clone() - self.spin.clone()).mean();
        let stroke =
            -log_softmax(prediction.stroke_logits.clone(), 1).gather(1, self.stroke.clone());
        depth
            + confidence * 0.35
            + phase * 0.55
            + spin * 0.10
            + mean(stroke, self.known_stroke.clone()) * 0.12
    }
}

struct CurveTargets {
    grid: TwoArcFitGrid,
    position: Tensor<3>,
    xyz: Tensor<4>,
    end_tangents: Tensor<3>,
    velocity: Tensor<3>,
    launch_tangent: Tensor<3>,
    force_velocity: Tensor<3>,
    force_acceleration: Tensor<3>,
    cd0: Tensor<3>,
    valid: Tensor<3>,
    dt: Tensor<3>,
    speed: Tensor<3>,
    paired: Tensor<3>,
}

impl CurveTargets {
    fn new(clips: &[&Clip], tokens: usize, dev: &Device) -> Self {
        let b = clips.len();
        let grid = TwoArcFitGrid::new(
            clips.iter().map(|c| {
                (
                    c.example.input.detections.as_slice(),
                    &c.example.input.camera,
                    c.targets.each_ref().map(|t| t.as_ref().map(|t| t.span)),
                )
            }),
            b,
            tokens,
            dev,
        );
        let (mut position, mut xyz, mut tangent, mut velocity, mut force_v, mut force_a) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let (mut cd0, mut valid, mut dt, mut speed, mut paired, mut launch) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        for c in clips {
            for (arc, target) in c.targets.iter().enumerate() {
                if let Some(target) = target {
                    let (start, end) = target.span;
                    let span = end - start;
                    for j in 0..SAMPLES {
                        position.extend(position_row(
                            start + span * j as f32 / (SAMPLES - 1) as f32,
                            target.span,
                            arc,
                        ));
                    }
                    xyz.extend(target.xyz.as_flattened());
                    tangent.extend(velocity_row(
                        if arc == 0 { end } else { start },
                        target.span,
                        arc,
                    ));
                    for (v, a) in force_rows(target.span, arc) {
                        force_v.extend(v);
                        force_a.extend(a);
                    }
                    valid.push(1.);
                    dt.push(span);
                    speed.push(target.speed);
                } else {
                    position.extend([0.; SAMPLES * CONTROLS]);
                    xyz.extend([0.; SAMPLES * 3]);
                    tangent.extend([0.; CONTROLS]);
                    force_v.extend([0.; FORCE_SAMPLES * CONTROLS]);
                    force_a.extend([0.; FORCE_SAMPLES * CONTROLS]);
                    valid.push(0.);
                    dt.push(1.);
                    speed.push(0.);
                }
                velocity.extend(c.velocity[arc]);
            }
            launch.extend(
                c.targets[0]
                    .as_ref()
                    .map_or([0.; CONTROLS], |t| velocity_row(t.span.0, t.span, 0)),
            );
            paired.push(f32::from(c.targets.iter().all(Option::is_some)));
            cd0.push(c.cd0);
        }
        Self {
            grid,
            position: tensor(position, [b, 2 * SAMPLES, CONTROLS], dev),
            xyz: tensor(xyz, [b, 2, SAMPLES, 3], dev),
            end_tangents: tensor(tangent, [b, 2, CONTROLS], dev),
            velocity: tensor(velocity, [b, 2, 3], dev),
            launch_tangent: tensor(launch, [b, 1, CONTROLS], dev),
            force_velocity: tensor(force_v, [b, 2 * FORCE_SAMPLES, CONTROLS], dev),
            force_acceleration: tensor(force_a, [b, 2 * FORCE_SAMPLES, CONTROLS], dev),
            cd0: tensor(cd0, [b, 1, 1], dev),
            valid: tensor(valid, [b, 2, 1], dev),
            dt: tensor(dt, [b, 2, 1], dev),
            speed: tensor(speed, [b, 2, 1], dev),
            paired: tensor(paired, [b, 1, 1], dev),
        }
    }

    fn loss(&self, prediction: &Prediction, batch: &Batch) -> Tensor<1> {
        let ray = prediction.ray.as_ref().unwrap();
        let controls = self.grid.solve(
            batch.ray_candidates(ray.depth_m.clone()),
            sigmoid(ray.confidence_logit.clone()).detach(),
        );
        let b = controls.dims()[0];
        let positioned = self
            .position
            .clone()
            .matmul(controls.clone())
            .reshape([b, 2, SAMPLES, 3]);
        let average = |value: Tensor<3>, mask: Tensor<3>| {
            (value * mask.clone()).sum() / mask.sum().clamp_min(1.)
        };
        let position = huber(positioned.clone() - self.xyz.clone())
            .mean_dim(3)
            .mean_dim(2)
            .reshape([b, 2, 1]);
        let displacement = |x: Tensor<4>| {
            (x.clone().narrow(2, SAMPLES - 1, 1) - x.narrow(2, 0, 1)).reshape([b, 2, 3])
        };
        let displacement =
            huber((displacement(positioned.clone()) - displacement(self.xyz.clone())) / 2.)
                .mean_dim(2);
        let chords = positioned.clone().narrow(2, 1, SAMPLES - 1)
            - positioned.clone().narrow(2, 0, SAMPLES - 1);
        let speed = (chords.square().sum_dim(3) + 1e-8)
            .sqrt()
            .sum_dim(2)
            .reshape([b, 2, 1])
            / self.dt.clone();
        let speed = huber((speed - self.speed.clone()) / 5.);
        let bounce_xy = huber(
            positioned
                .narrow(1, 0, 1)
                .narrow(2, SAMPLES - 1, 1)
                .narrow(3, 0, 2)
                - self
                    .xyz
                    .clone()
                    .narrow(1, 0, 1)
                    .narrow(2, SAMPLES - 1, 1)
                    .narrow(3, 0, 2),
        )
        .mean_dim(3)
        .reshape([b, 1, 1]);
        let centered = controls.clone() - controls.narrow(1, 0, 1);
        let bounce_velocity = huber(
            (self.end_tangents.clone().matmul(centered.clone()) - self.velocity.clone()) / 8.,
        )
        .mean_dim(2);
        let velocity = self.force_velocity.clone().matmul(centered.clone());
        let acceleration = self.force_acceleration.clone().matmul(centered.clone());
        let launch = self.launch_tangent.clone().matmul(centered);
        let spin =
            prediction.spin.clone() * tensor(SPIN_SCALE.to_vec(), [1, 2], &velocity.device());
        let force = self.force(velocity, launch, spin);
        let acceleration = huber((acceleration - force) / 12.)
            .reshape([b, 2, FORCE_SAMPLES * 3])
            .mean_dim(2);
        average(position, self.valid.clone()) * 0.9
            + average(displacement, self.valid.clone()) * 0.20
            + average(speed, self.valid.clone()) * 0.25
            + average(bounce_xy, self.paired.clone()) * 0.30
            + average(bounce_velocity, self.paired.clone().expand([b, 2, 1])) * 0.10
            + average(acceleration, self.valid.clone()) * 0.035
    }

    fn force(&self, velocity: Tensor<3>, launch: Tensor<3>, spin: Tensor<2>) -> Tensor<3> {
        let b = velocity.dims()[0];
        let dev = velocity.device();
        let x = launch.clone().narrow(2, 0, 1);
        let y = launch.narrow(2, 1, 1);
        let h = (x.clone().square() + y.clone().square() + 1e-6).sqrt();
        let top = spin.clone().narrow(1, 0, 1).reshape([b, 1, 1]);
        let (wx, wy, wz) = (
            -y / h.clone() * top.clone(),
            x / h * top,
            spin.narrow(1, 1, 1).reshape([b, 1, 1]),
        );
        let pre = velocity.clone().narrow(1, 0, FORCE_SAMPLES);
        let (vx, vy, vz) = (
            pre.clone().narrow(2, 0, 1),
            pre.clone().narrow(2, 1, 1),
            pre.clone().narrow(2, 2, 1),
        );
        let cross = Tensor::cat(
            vec![
                wy.clone() * vz.clone() - wz.clone() * vy.clone(),
                wz * vx.clone() - wx.clone() * vz,
                wx * vy - wy * vx,
            ],
            2,
        );
        let pre_v2 = pre.clone().square().sum_dim(2) + 1e-6;
        let s = (cross.clone().square().sum_dim(2) + 1e-8).sqrt() / pre_v2.clone()
            * BALL_RADIUS_M as f32;
        let rho = AIR_AREA_OVER_TWICE_MASS_PER_M as f32;
        // This is the same canceled Magnus expression as physics.rs. Omitting
        // lift on the outbound arc keeps its regularizer gravity-plus-drag.
        let aero_pre = -pre * pre_v2.sqrt() * (self.cd0.clone() + s.clone() * 0.15) * rho
            + cross * (BALL_RADIUS_M as f32 * rho) / (s * 2.2 + 1.);
        let post = velocity.narrow(1, FORCE_SAMPLES, FORCE_SAMPLES);
        let aero_post =
            -post.clone() * (post.square().sum_dim(2) + 1e-6).sqrt() * self.cd0.clone() * rho;
        Tensor::cat(vec![aero_pre, aero_post], 1)
            + tensor(vec![0., 0., -(GRAVITY_M_S2 as f32)], [1, 1, 3], &dev)
    }
}

fn loss(model: &ShotModel, clips: &[&Clip], warmup: bool, dev: &Device) -> Tensor<1> {
    let examples: Vec<_> = clips.iter().map(|c| c.example.clone()).collect();
    let batch = Batch::with_ray_inputs(&examples, FlightKind::RaySpline, RayInputs::Coupled, dev);
    let prediction = model.forward(&batch);
    let tokens = prediction.ray.as_ref().unwrap().depth_m.dims()[1];
    let labels = Labels::new(clips, tokens, dev);
    let base = labels.loss(&prediction);
    if warmup {
        base
    } else {
        base + CurveTargets::new(clips, tokens, dev).loss(&prediction, &batch)
    }
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Metadata {
    schema_version: u32,
    seed: u64,
    selected_epoch: usize,
    validation_loss: f32,
    #[serde(default)]
    wide: bool,
    #[serde(default)]
    depth_anchor_sigma_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spin_sigma_scale: Option<f64>,
}

pub(crate) fn load_model(root: &Path, device: &Device) -> Result<(ShotModel, f64, Option<f64>)> {
    let meta: Metadata = read_json(&root.join("stage2.json"))?;
    ensure!(meta.schema_version == 1, "unsupported Stage 2 checkpoint");
    let spin_sigma_scale = meta.spin_sigma_scale.unwrap_or(1.0);
    ensure!(
        spin_sigma_scale.is_finite() && spin_sigma_scale >= 1.0,
        "spin_sigma_scale must be finite and at least 1"
    );
    let model = ShotModel::coupled(meta.wide, device)
        .try_load_file(root.join("weights.bpk"))
        .map_err(|e| anyhow::anyhow!("load Stage 2 checkpoint: {e:?}"))?
        .valid();
    Ok((model, spin_sigma_scale, meta.depth_anchor_sigma_m))
}

pub(crate) fn train(args: TrainArgs, device: &Device) -> Result<()> {
    ensure!(
        args.epochs > args.warmup_epochs && args.batch_size > 0 && args.learning_rate > 0.,
        "need positive batch/rate and at least one joint epoch"
    );
    // Refuse to start a training run without the real-physics dataset contract.
    let schema: serde_json::Value = read_json(&args.dataset.join("report.json"))?;
    ensure!(
        matches!(schema["format_version"].as_u64(), Some(3..=5)),
        "Stage 2 requires the capped real-physics dataset v3 through v5"
    );
    fs::create_dir(&args.output).context("use a new Stage 2 checkpoint directory")?;
    let mut train = read_split(&args.dataset, "train", args.limit)?;
    let mut validation = read_split(&args.dataset, "validation", Some(args.validation_rows))?;
    ensure!(
        !train.is_empty() && !validation.is_empty(),
        "empty training or validation split"
    );
    train.sort_by_key(|c| c.clean.len());
    validation.sort_by_key(|c| c.clean.len());
    println!(
        "fresh {} (train {}, validation {})",
        if args.wide {
            "width=192 layers=5"
        } else {
            "width=160 layers=4"
        },
        train.len(),
        validation.len()
    );
    let dev = device.clone().autodiff();
    dev.seed(args.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut model = ShotModel::coupled(args.wide, &dev).train();
    let mut optimizer = adamw();
    let mut best = f32::INFINITY;
    let mut steps = 0;
    let mut history = Vec::new();
    let mut order: Vec<_> = (0..train.len()).collect();
    let eval: Vec<_> = validation.iter().collect();
    for epoch in 0..args.epochs {
        let start = Instant::now();
        let warmup = epoch < args.warmup_epochs;
        for bucket in order.chunks_mut(args.batch_size * 4) {
            bucket.shuffle(&mut rng);
        }
        let mut batches: Vec<_> = order.chunks(args.batch_size).collect();
        batches.shuffle(&mut rng);
        let mut train_loss = 0.;
        for indices in &batches {
            let clips: Vec<_> = indices.iter().map(|&i| &train[i]).collect();
            let loss = loss(&model, &clips, warmup, &dev);
            let rate =
                args.learning_rate * (0.15 + 0.85 * (1. - epoch as f64 / args.epochs as f64));
            let (next, value) = optimize(model, &mut optimizer, loss, rate, steps)?;
            model = next;
            steps += 1;
            train_loss += value;
            if steps % 100 == 0 {
                println!("epoch {} update {} loss {:.4}", epoch + 1, steps, value);
            }
        }
        let snapshot = model.valid();
        let val = eval
            .chunks(args.batch_size)
            .map(|batch| {
                loss(&snapshot, batch, warmup, device).into_scalar::<f32>() * batch.len() as f32
            })
            .sum::<f32>()
            / eval.len() as f32;
        ensure!(val.is_finite(), "nonfinite validation loss");
        let train_loss = train_loss / batches.len() as f32;
        println!(
            "epoch {} warmup {} train {:.5} validation {:.5} seconds {:.2}",
            epoch + 1,
            warmup,
            train_loss,
            val,
            start.elapsed().as_secs_f64()
        );
        history.push(
            serde_json::json!({"epoch":epoch+1,"warmup":warmup,"train":train_loss,"validation":val,
                                         "seconds":start.elapsed().as_secs_f64()}),
        );
        if !warmup && val < best {
            best = val;
            snapshot
                .save_file(args.output.join("weights.bpk"))
                .map_err(|e| anyhow::anyhow!("save Stage 2 checkpoint: {e:?}"))?;
            write_json(
                &args.output.join("stage2.json"),
                &Metadata {
                    schema_version: 1,
                    seed: args.seed,
                    selected_epoch: epoch + 1,
                    validation_loss: val,
                    wide: args.wide,
                    depth_anchor_sigma_m: None,
                    spin_sigma_scale: None,
                },
            )?;
        }
        write_json(&args.output.join("history.json"), &history)?;
    }
    Ok(())
}
