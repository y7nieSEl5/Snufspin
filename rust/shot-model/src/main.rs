mod coupled_spline;
mod data;
mod depth_motion_experiment;
mod depth_scale_probe;
mod geometry;
mod launch_diagnostic;
mod model;
mod motion;
mod motion_audit;
mod rally_tagger;
mod ray_depth_audit;
mod ray_features;
mod ray_inference;
mod ray_spline;
mod real_physics_data;
mod spin_class;
mod stage2;
mod stage2_inference;
mod two_arc;
mod two_arc_ode;
mod two_arc_train;

use anyhow::{Context, Result, ensure};
use burn::{
    grad_clipping::GradientClippingConfig,
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
    tensor::activation::softmax,
};
use clap::{Parser, Subcommand, ValueEnum};
use data::{
    Augment, Corruption, Example, PreContact, STROKES, ShotInput, ShotRecord, Split, prepare,
    prepare_view, read_data, training_pair,
};
use geometry::{Vec3, norm, sub, turn_direction, turn_point};
use model::{
    Batch, FlightObjective, Normalization, PositionLoss, PositionObjective, RayInputs, RayTraining,
    ShotModel,
};
use motion::{
    FlightKind, NODES, STEPS, decode, sample_node_path, speed_from_nodes, tensor, values,
};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
enum Mode {
    FlightOnly,
    Joint,
}

#[derive(Parser)]
#[command(about = "Snufspin whole-shot trajectory, launch spin, and stroke model")]
struct Arguments {
    #[arg(long, default_value_t = 0, global = true)]
    gpu: usize,
    #[command(subcommand)]
    operation: Operation,
}

#[derive(Subcommand)]
enum Operation {
    /// Decode long calibrated tracks into hits and unmarked physics windows.
    InferRallies(rally_tagger::infer::InferArgs),
    /// Fit a sparse ray tagger to the synthetic training and validation splits.
    TrainRallies(rally_tagger::TrainArgs),
    /// Train the frame-clock event head, optionally with labeled WASB replay.
    TrainRallyEvents(rally_tagger::frames::TrainArgs),
    /// Evaluate the training-only ball state readout on labeled synthetic frames.
    ScoreFlightHead(rally_tagger::frames::diagnostic::Args),
    /// Generate annotated two-arc phone tracks with the shared physics kernel.
    GenerateRealPhysics(real_physics_data::GenerateArgs),
    /// Generate continuous procedural rallies with labeled racket contacts and bounces.
    GenerateRallies(real_physics_data::rally::Args),
    /// Verify the coupled 11-control spline on CUDA at batch size 128.
    VerifyCoupledSpline,
    /// Train the expanded two-arc encoder from fresh weights.
    TrainRealPhysics(stage2::TrainArgs),
    /// Run unmarked neural phase detection and the two-arc ODE refiner.
    InferRealPhysics(stage2_inference::InferArgs),
    /// Fit marked two-arc pixel tracks using CPU RK4 and Cross bounce constraints.
    RefineTwoArcOde {
        cases: PathBuf,
        output: PathBuf,
    },
    /// Compare the numerical 150 ms refiner with fixed Python reference cases.
    VerifyTwoArc {
        fixture: PathBuf,
        output: PathBuf,
    },
    /// Fine-tune the ray spline encoder with marked incoming and rebound tracks.
    TrainTwoArc(two_arc_train::TrainArgs),
    /// Score and time marked-bounce inference on a frozen two-arc export.
    EvaluateTwoArc(two_arc_train::EvaluateArgs),
    VerifyDecoder {
        fixture: PathBuf,
    },
    /// Check the fitted ray spline and its gradients against independent reference cases.
    VerifyRaySpline {
        fixture: PathBuf,
    },
    /// Compare independent drag fits and a fixed clean encoder overfit batch.
    DiagnoseLaunch {
        data: PathBuf,
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Score matched validation views and remove motion from the new checkpoint's inputs.
    AuditMotion {
        data: PathBuf,
        baseline: PathBuf,
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Decompose depth error on clean AD validation views using a saved ray-spline checkpoint.
    AuditRayDepth {
        data: PathBuf,
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Continue joint training from verified warmup weights and AdamW moments.
    ContinueDepthMotion(depth_motion_experiment::ContinueArgs),
    /// Match the meter-Huber depth gradient norm to scaled Huber on the first joint training epoch.
    CalibratePositionLoss(depth_motion_experiment::CalibrationArgs),
    Train(TrainArgs),
    SpinFeatures {
        checkpoint: PathBuf,
        inputs: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
    },
    Infer {
        checkpoint: PathBuf,
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        spin_classifier: Option<PathBuf>,
        #[command(flatten)]
        spline: SplineOptions,
    },
    Evaluate {
        checkpoint: PathBuf,
        data: PathBuf,
        output: PathBuf,
        #[arg(long, value_enum, default_value = "test")]
        split: Split,
        #[arg(long, value_enum, default_value = "clean")]
        corruption: Corruption,
        /// Use the reserved oblique synthetic cameras.
        #[arg(long)]
        oblique: bool,
        #[arg(long, default_value_t = 128)]
        batch_size: usize,
        /// Score an existing drag or global-spline checkpoint on the same ray-spline timestamps.
        #[arg(long)]
        baseline: Option<PathBuf>,
        #[command(flatten)]
        spline: SplineOptions,
    },
}

#[derive(clap::Args)]
struct TrainArgs {
    data: PathBuf,
    checkpoint: PathBuf,
    #[arg(long, value_enum, default_value = "drag")]
    flight: FlightKind,
    #[arg(long, value_enum, default_value = "joint")]
    mode: Mode,
    #[arg(long, value_enum, default_value = "current")]
    flight_objective: FlightObjective,
    #[arg(long, default_value_t = 128)]
    batch_size: usize,
    #[arg(long, default_value_t = 8)]
    epochs: usize,
    #[arg(long, default_value_t = 3e-4)]
    learning_rate: f64,
    #[arg(long, default_value_t = 731)]
    seed: u64,
    /// Repeat an unchanged, clean batch of this many labeled shots.
    #[arg(long)]
    overfit_shots: Option<usize>,
    /// When overfitting, count optimization steps instead of epochs.
    #[arg(long, default_value_t = 40)]
    overfit_steps: usize,
    /// Depth and confidence epochs before joint curve training. Ray-spline only.
    #[arg(long)]
    depth_warmup_epochs: Option<usize>,
    /// Add the centered-depth Huber term during ray-spline curve training.
    #[arg(long)]
    depth_motion_loss: bool,
    /// Joint-training weight for the ray-spline vertical gravity and drag residual.
    #[arg(long, default_value_t = 0.)]
    acceleration_loss_weight: f32,
    #[command(flatten)]
    position: PositionOptions,
    /// Geometry is the default for new ray-spline runs. Use legacy for earlier experiments.
    #[arg(long, value_enum)]
    ray_inputs: Option<RayInputs>,
    /// Replay an existing ray-spline warmup and save its verified weights and AdamW state.
    #[arg(long, conflicts_with_all = ["depth_motion_loss", "overfit_shots"])]
    verify_warmup_from: Option<PathBuf>,
    /// Save a depth-and-confidence-only checkpoint with AdamW moments for joint continuations.
    #[arg(long, conflicts_with_all = ["verify_warmup_from", "overfit_shots", "depth_motion_loss"])]
    save_warmup_only: bool,
    #[command(flatten)]
    spline: SplineOptions,
}

#[derive(Default, clap::Args)]
struct PositionOptions {
    #[arg(long, value_enum)]
    position_loss: Option<PositionLoss>,
    #[arg(long)]
    position_loss_weight: Option<f32>,
}

impl PositionOptions {
    fn apply(&self, base: PositionObjective) -> Result<PositionObjective> {
        PositionObjective {
            position_loss: self.position_loss.unwrap_or(base.position_loss),
            position_loss_weight: self
                .position_loss_weight
                .unwrap_or(base.position_loss_weight),
        }
        .validate()
    }
}

#[derive(Default, clap::Args)]
struct SplineOptions {
    #[arg(long)]
    spline_jerk: Option<f32>,
    #[arg(long)]
    spline_confidence: Option<f32>,
    #[arg(long)]
    spline_max_gap_s: Option<f32>,
}

impl SplineOptions {
    fn apply(&self, base: ray_spline::Settings) -> Result<ray_spline::Settings> {
        let settings = ray_spline::Settings {
            jerk: self.spline_jerk.unwrap_or(base.jerk),
            confidence: self.spline_confidence.unwrap_or(base.confidence),
            max_gap_s: self.spline_max_gap_s.unwrap_or(base.max_gap_s),
        };
        ensure!(
            settings.jerk.is_finite()
                && settings.jerk >= 0.
                && (0.0..=1.0).contains(&settings.confidence)
                && settings.max_gap_s.is_finite()
                && settings.max_gap_s > 0.,
            "invalid ray spline settings"
        );
        Ok(settings)
    }
}

#[derive(Clone, Deserialize, Serialize)]
struct Checkpoint {
    schema_version: u32,
    flight: FlightKind,
    mode: Mode,
    #[serde(default)]
    flight_objective: FlightObjective,
    normalization: Normalization,
    seed: u64,
    steps: usize,
    learning_rate: f64,
    batch_size: usize,
    training_shots: usize,
    spin_labels: usize,
    stroke_labels: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ray_spline: Option<ray_spline::Settings>,
    #[serde(default)]
    depth_motion_loss: bool,
    #[serde(default)]
    ray_inputs: RayInputs,
    #[serde(default)]
    acceleration_loss_weight: f32,
    #[serde(flatten)]
    position: PositionObjective,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    warmup_epochs: Option<usize>,
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| path.display().to_string())
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(temporary, path)?;
    Ok(())
}

fn load(root: &Path, device: &Device) -> Result<(ShotModel, Checkpoint)> {
    let config: Checkpoint = read_json(&root.join("model.json"))?;
    ensure!(config.schema_version == 1, "unsupported checkpoint schema");
    config.position.validate()?;
    validate_acceleration_weight(config.acceleration_loss_weight, config.flight)?;
    ensure!(
        (config.flight == FlightKind::RaySpline) == config.ray_spline.is_some(),
        "checkpoint flight head and ray-spline settings disagree"
    );
    ensure!(
        config.flight == FlightKind::RaySpline || config.ray_inputs == RayInputs::Legacy,
        "geometry ray inputs require the ray-spline head"
    );
    let model = ShotModel::with_ray_inputs(config.flight, config.ray_inputs, device)
        .try_load_file(root.join("weights.bpk"))
        .map_err(|error| anyhow::anyhow!("load checkpoint: {error:?}"))?
        .valid();
    Ok((model, config))
}

fn validate_acceleration_weight(weight: f32, flight: FlightKind) -> Result<()> {
    ensure!(
        weight.is_finite() && weight >= 0.,
        "acceleration loss weight must be finite and nonnegative"
    );
    ensure!(
        weight == 0. || flight == FlightKind::RaySpline,
        "acceleration loss requires a ray spline"
    );
    Ok(())
}

#[derive(Deserialize)]
struct CurveFixture {
    parameters: Vec<f32>,
    positions_m: Vec<Vec3>,
    velocity_m_s: Vec<Vec3>,
}

#[derive(Deserialize)]
struct DecoderFixture {
    duration_s: Vec<f32>,
    drag: Vec<CurveFixture>,
    spline: Vec<CurveFixture>,
}

fn verify_decoder(path: &Path, device: &Device) -> Result<()> {
    let fixture: DecoderFixture = read_json(path)?;
    let count = fixture.duration_s.len();
    for (kind, entries) in [
        (FlightKind::Drag, fixture.drag),
        (FlightKind::Spline, fixture.spline),
    ] {
        let parameters = entries
            .iter()
            .flat_map(|r| r.parameters.iter().copied())
            .collect();
        let expected = |position: bool| {
            entries
                .iter()
                .flat_map(|r| {
                    if position {
                        &r.positions_m
                    } else {
                        &r.velocity_m_s
                    }
                })
                .flatten()
                .copied()
                .collect::<Vec<_>>()
        };
        let dt = tensor(fixture.duration_s.clone(), [count, 1], device);
        let (p, v) = decode(
            kind,
            tensor(parameters, [count, kind.parameters()], device),
            dt,
        );
        let error = |actual: Vec<f32>, reference: Vec<f32>| {
            actual
                .into_iter()
                .zip(reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max)
        };
        let ep = error(values(p), expected(true));
        let ev = error(values(v), expected(false));
        println!("{kind:?}: max position error {ep:.7} m, max velocity error {ev:.7} m/s");
        ensure!(ep < 0.003 && ev < 0.005, "Python decoder parity failed");
        let initial = &entries[1].parameters;
        let duration = fixture.duration_s[1];
        let objective = |parameters: Tensor<2>, device: &Device| {
            let (p, v) = decode(kind, parameters, tensor(vec![duration], [1, 1], device));
            p.narrow(1, STEPS, 1).sum() + v.narrow(1, STEPS, 1).sum() * 0.2
        };
        let train = device.clone().autodiff();
        let leaf = tensor(initial.clone(), [1, kind.parameters()], &train).require_grad();
        let grads = objective(leaf.clone(), &train).backward();
        let derivative = values(leaf.grad(&grads).context("decoder gradient missing")?);
        let mut maximum: f32 = 0.0;
        for (i, &gradient) in derivative.iter().enumerate() {
            let mut lower = initial.clone();
            let mut upper = initial.clone();
            lower[i] -= 0.02;
            upper[i] += 0.02;
            let a = objective(tensor(lower, [1, kind.parameters()], device), device)
                .into_scalar::<f32>();
            let b = objective(tensor(upper, [1, kind.parameters()], device), device)
                .into_scalar::<f32>();
            maximum = maximum.max((gradient - (b - a) / 0.04).abs());
            ensure!(gradient.is_finite(), "nonfinite decoder gradient");
        }
        println!("{kind:?}: max absolute finite-difference gradient error {maximum:.7}");
        ensure!(maximum < 0.01, "decoder gradient mismatch");
    }
    Ok(())
}

struct Decoded {
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    spin: [f32; 2],
    probabilities: [f32; STROKES.len()],
}

fn predict(
    model: &ShotModel,
    examples: &[Example],
    kind: FlightKind,
    norm: &Normalization,
    device: &Device,
) -> Vec<Decoded> {
    let batch = Batch::new(examples, device);
    predict_batch(model, examples, kind, norm, batch)
}

fn predict_batch(
    model: &ShotModel,
    examples: &[Example],
    kind: FlightKind,
    norm: &Normalization,
    batch: Batch,
) -> Vec<Decoded> {
    let output = model.forward(&batch);
    let spin = values(norm.spin(output.spin));
    let probabilities = values(softmax(output.stroke_logits, 1));
    let (p, v) = decode(
        kind,
        norm.flight_parameters(kind, output.flight.unwrap()),
        batch.durations,
    );
    let p = values(p);
    let v = values(v);
    (0..examples.len())
        .map(|i| {
            let nodes = |values: &[f32], turn: fn(Vec3) -> Vec3| {
                values[i * NODES * 3..(i + 1) * NODES * 3]
                    .chunks_exact(3)
                    .map(|row| {
                        let point = row.try_into().unwrap();
                        if examples[i].input.camera.opposite_end() {
                            turn(point)
                        } else {
                            point
                        }
                    })
                    .collect()
            };
            Decoded {
                positions: nodes(&p, turn_point),
                velocities: nodes(&v, turn_direction),
                spin: spin[i * 2..(i + 1) * 2].try_into().unwrap(),
                probabilities: probabilities[i * STROKES.len()..(i + 1) * STROKES.len()]
                    .try_into()
                    .unwrap(),
            }
        })
        .collect()
}

fn category(probabilities: &[f32]) -> usize {
    probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn output(input: &ShotInput, decoded: &Decoded, kind: FlightKind, joint: bool) -> Value {
    let duration = input.duration_s;
    let points: Vec<_> = if input.score_frames.is_empty() {
        input
            .detections
            .iter()
            .enumerate()
            .map(|(i, d)| (i, d.time_s))
            .collect()
    } else {
        input
            .score_frames
            .iter()
            .map(|f| (f.frame, f.time_s))
            .collect()
    };
    let frames: Vec<_> = points
        .into_iter()
        .map(|(frame, time)| {
            let ([x, y, z], v) =
                sample_node_path(&decoded.positions, &decoded.velocities, duration, time);
            json!({"frame":frame, "time_s":time, "x_m":x, "y_m":y, "z_m":z, "velocity_m_s":v})
        })
        .collect();
    let speed = input.span().map(|(start, end)| {
        let kmh = speed_from_nodes(&decoded.positions, duration, start, end);
        json!({"average_speed_kmh":kmh, "start_s":start, "end_s":end})
    });
    let method = match kind {
        FlightKind::Drag => "burn_gravity_drag",
        FlightKind::Spline => "burn_cubic_spline_6",
        FlightKind::RaySpline => unreachable!("ray-spline output uses its supported frame grid"),
    };
    json!({
        "metric_track":{"method":method,"samples":frames},
        "speed":speed,
        "trajectory_nodes": {"duration_s": duration, "positions_m": decoded.positions, "velocity_m_s": decoded.velocities},
        "spin": joint.then(|| json!({"topspin_rad_s":decoded.spin[0], "left_sidespin_rad_s":decoded.spin[1]})),
        "stroke": joint.then(|| json!({"category":STROKES[category(&decoded.probabilities)],
            "categories":STROKES, "probabilities":decoded.probabilities,
            "has_pre_contact":input.pre_contact.as_ref().is_some_and(|p| !p.detections.is_empty() || p.preceding_bounce.is_some() || p.toss.is_some())})),
    })
}

fn run_inference(
    model: &ShotModel,
    example: &Example,
    config: &Checkpoint,
    device: &Device,
) -> Value {
    let examples = std::slice::from_ref(example);
    let joint = config.mode == Mode::Joint;
    if let Some(settings) = config.ray_spline {
        let prediction = ray_inference::predict(
            model,
            examples,
            &config.normalization,
            settings,
            device,
            false,
        );
        ray_inference::output(example, &prediction[0], joint, settings)
    } else {
        let prediction = predict(
            model,
            examples,
            config.flight,
            &config.normalization,
            device,
        );
        output(&example.input, &prediction[0], config.flight, joint)
    }
}

fn loss_value(
    model: &ShotModel,
    batch: &[Example],
    args: &TrainArgs,
    norm: &Normalization,
    device: &Device,
    spline: Option<RayTraining>,
    position: PositionObjective,
) -> f32 {
    let input = Batch::with_ray_inputs(batch, args.flight, model.ray_inputs(), device);
    input
        .loss_with_spline(
            model.forward(&input),
            args.flight,
            norm,
            args.mode == Mode::Joint,
            args.flight_objective,
            position,
            spline,
            None,
        )
        .into_scalar::<f32>()
}

fn balanced_batches<T>(examples: &[T], batch_limit: usize) -> Vec<&[T]> {
    if examples.is_empty() {
        return Vec::new();
    }
    let groups = examples.len().div_ceil(batch_limit);
    let base = examples.len() / groups;
    let extra = examples.len() % groups;
    let mut remaining = examples;
    (0..groups)
        .map(|index| {
            let size = base + usize::from(index < extra);
            let (batch, rest) = remaining.split_at(size);
            remaining = rest;
            batch
        })
        .collect()
}

fn epoch_batches(
    examples: &[Example],
    batch_size: usize,
    seed: u64,
    epoch: usize,
) -> Vec<&[Example]> {
    // Each mean loss gets a full update. Balance the length-sorted groups
    // so the longest shots do not get a disproportionate update.
    let mut batches = balanced_batches(examples, batch_size);
    batches.shuffle(&mut ChaCha8Rng::seed_from_u64(
        seed.wrapping_add(epoch as u64),
    ));
    batches
}

fn training_examples(records: &[ShotRecord]) -> Vec<&ShotRecord> {
    records
        .iter()
        .filter(|r| {
            r.split == Split::Train
                && (r.flight().is_some() || r.spin_rad_s.is_some() || r.stroke.is_some())
        })
        .collect()
}

fn training_epoch(
    selected: &[&ShotRecord],
    seed: u64,
    epoch: usize,
    clean: bool,
    augment: &Augment,
    ray_inputs: RayInputs,
) -> Vec<Example> {
    let corruption = if clean {
        Corruption::Clean
    } else {
        Corruption::Mixed
    };
    let mut batch = Vec::new();
    for (i, row) in selected.iter().enumerate() {
        let region = (i + epoch) % 3;
        if !clean && ray_inputs == RayInputs::Geometry && row.input.is_none() {
            batch.extend(
                training_pair(row, region, seed, epoch, augment)
                    .into_iter()
                    .flatten(),
            );
        } else {
            batch.extend(prepare(
                row, region, false, seed, epoch, corruption, !clean, augment,
            ));
        }
    }
    batch.sort_by_key(|ex| ex.input.detections.len());
    batch
}

fn optimize(
    model: ShotModel,
    optimizer: &mut ModuleOptimizer,
    loss: Tensor<1>,
    learning_rate: f64,
    steps: usize,
) -> Result<(ShotModel, f32)> {
    optimize_with_gradients(model, optimizer, loss, learning_rate, steps, |_, _| Ok(()))
}

fn optimize_with_gradients(
    model: ShotModel,
    optimizer: &mut ModuleOptimizer,
    loss: Tensor<1>,
    learning_rate: f64,
    steps: usize,
    observe: impl FnOnce(&ShotModel, &GradientsParams) -> Result<()>,
) -> Result<(ShotModel, f32)> {
    let value = loss.clone().into_scalar::<f32>();
    ensure!(
        value.is_finite(),
        "training loss is nonfinite at update {steps}"
    );
    let gradients = GradientsParams::from_grads(loss.backward(), &model);
    observe(&model, &gradients)?;
    Ok((optimizer.step(learning_rate, model, gradients), value))
}

fn adamw() -> ModuleOptimizer {
    AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init()
}

fn train(args: TrainArgs, device: &Device) -> Result<()> {
    ensure!(
        args.batch_size > 0
            && args.epochs > 0
            && args.overfit_steps > 0
            && args.learning_rate > 0.0,
        "batch size, steps, epochs, and learning rate must be positive"
    );
    ensure!(
        !args.checkpoint.exists(),
        "checkpoint directory already exists"
    );
    let records = read_data(&args.data)?;
    let joint = args.mode == Mode::Joint;
    let ray = args.flight == FlightKind::RaySpline;
    let ray_inputs = if let Some(ray_inputs) = args.ray_inputs {
        ray_inputs
    } else if let Some(reference) = &args.verify_warmup_from {
        read_json::<Checkpoint>(&reference.join("model.json"))?.ray_inputs
    } else if ray {
        RayInputs::Geometry
    } else {
        RayInputs::Legacy
    };
    ensure!(
        ray_inputs != RayInputs::Coupled,
        "use train-real-physics for the coupled encoder"
    );
    ensure!(
        ray || ray_inputs == RayInputs::Legacy,
        "geometry ray inputs require the ray-spline head"
    );
    ensure!(
        ray || !args.depth_motion_loss,
        "depth motion loss requires a ray spline"
    );
    ensure!(
        (!args.save_warmup_only && args.verify_warmup_from.is_none()) || (ray && joint),
        "saving or verifying a warmup requires ray-spline joint mode"
    );
    let settings = args.spline.apply(ray_spline::Settings::default())?;
    let position = args.position.apply(PositionObjective::default())?;
    validate_acceleration_weight(args.acceleration_loss_weight, args.flight)?;
    let warmup_epochs = if ray {
        args.depth_warmup_epochs.unwrap_or((args.epochs / 4).max(1))
    } else {
        0
    };
    if args.save_warmup_only || args.verify_warmup_from.is_some() {
        ensure!(
            warmup_epochs == args.epochs,
            "saving or verifying a warmup requires matching epoch counts"
        );
    } else {
        ensure!(
            !ray || args.overfit_shots.is_some() || (1..args.epochs).contains(&warmup_epochs),
            "ray-spline training requires at least one warmup and one curve epoch"
        );
    }
    ensure!(
        !ray || args.overfit_shots.is_none() || args.overfit_steps >= 2,
        "ray-spline overfit requires at least two steps"
    );
    let mut selected = training_examples(&records);
    let norm = Normalization::fit(&selected, ray_inputs)?;
    let mut overfit = false;
    if let Some(n) = args.overfit_shots {
        ensure!(
            n > 0 && n <= args.batch_size,
            "overfit size must be within the batch size"
        );
        let mut seen = HashSet::new();
        selected.retain(|r| r.flight().is_some() && (!joint || r.spin_rad_s.is_some()));
        selected.sort_by_cached_key(|r| !seen.insert(r.stroke_index()));
        selected.truncate(n);
        ensure!(
            selected.len() == n,
            "not enough fully labeled overfit shots"
        );
        overfit = true;
    }
    let augment = Augment::load()?;
    let make_epoch =
        |epoch, clean| training_epoch(&selected, args.seed, epoch, clean, &augment, ray_inputs);
    let fixed = make_epoch(0, true);
    ensure!(!fixed.is_empty(), "no usable training observations");
    if overfit {
        ensure!(
            fixed.len() == selected.len(),
            "an overfit shot fell out of view"
        );
    }
    let probe: Vec<_> = make_epoch(0, true)
        .into_iter()
        .filter(|example| example.path.is_some())
        .take(4)
        .collect();
    ensure!(
        !probe.is_empty(),
        "no metric flight visible in the clean probe"
    );
    let train_device = device.clone().autodiff();
    train_device.seed(args.seed);
    let mut model = ShotModel::with_ray_inputs(args.flight, ray_inputs, &train_device).train();
    let stage = |warmup| {
        ray.then_some(RayTraining {
            settings,
            warmup,
            depth_motion_loss: args.depth_motion_loss,
            acceleration_loss_weight: args.acceleration_loss_weight,
        })
    };
    let initial = loss_value(
        &model.valid(),
        &probe,
        &args,
        &norm,
        device,
        stage(false),
        position,
    );
    ensure!(initial.is_finite(), "initial loss is nonfinite");
    println!("initial clean-probe loss {initial:.6}");
    let mut optimizer = adamw();
    let mut steps = 0;
    let mut warmup_steps = 0;
    let mut update = |model: ShotModel, examples: &[Example], warmup: bool| -> Result<ShotModel> {
        let input = Batch::with_ray_inputs(examples, args.flight, ray_inputs, &train_device);
        if input.counts[0] == 0 && (!joint || input.counts[2] + input.counts[3] == 0) {
            return Ok(model);
        }
        if warmup && !input.has_ray_labels() {
            return Ok(model);
        }
        let loss = input.loss_with_spline(
            model.forward(&input),
            args.flight,
            &norm,
            joint,
            args.flight_objective,
            position,
            stage(warmup),
            None,
        );
        let (model, loss_value) = optimize(model, &mut optimizer, loss, args.learning_rate, steps)?;
        steps += 1;
        warmup_steps += usize::from(warmup);
        if steps == 1 || steps % 10 == 0 {
            println!(
                "update {steps}, loss {loss_value:.6}, label counts {:?}",
                input.counts
            );
        }
        Ok(model)
    };
    if overfit {
        for step in 0..args.overfit_steps {
            model = update(model, &fixed, ray && step < args.overfit_steps / 2)?;
        }
    } else {
        for epoch in 0..args.epochs {
            let warmup = epoch < warmup_epochs;
            if ray && (epoch == 0 || epoch == warmup_epochs) {
                let phase = if warmup {
                    "depth and confidence"
                } else {
                    "joint curve"
                };
                println!("Starting {phase} training");
            }
            let data = make_epoch(epoch, false);
            for batch in epoch_batches(&data, args.batch_size, args.seed, epoch) {
                model = update(model, batch, warmup)?;
            }
            let wrong = data.iter().filter(|ex| ex.wrong_track).count();
            let gaps = data.iter().filter(|ex| ex.missing_count > 0).count();
            println!(
                "epoch {}: {} visible examples, {gaps} with gaps, {wrong} with wrong tracks",
                epoch + 1,
                data.len()
            );
        }
    }
    let config = Checkpoint {
        schema_version: 1,
        flight: args.flight,
        mode: args.mode,
        flight_objective: args.flight_objective,
        normalization: norm.clone(),
        seed: args.seed,
        steps,
        learning_rate: args.learning_rate,
        batch_size: args.batch_size,
        training_shots: selected.len(),
        spin_labels: if joint {
            selected.iter().filter(|r| r.spin_rad_s.is_some()).count()
        } else {
            0
        },
        stroke_labels: if joint {
            selected.iter().filter(|r| r.stroke.is_some()).count()
        } else {
            0
        },
        ray_spline: ray.then_some(settings),
        depth_motion_loss: args.depth_motion_loss,
        acceleration_loss_weight: args.acceleration_loss_weight,
        ray_inputs,
        position,
        warmup_epochs: args.save_warmup_only.then_some(warmup_epochs),
    };
    if let Some(reference) = &args.verify_warmup_from {
        return depth_motion_experiment::save_verified_warmup(
            &model,
            &optimizer,
            &config,
            reference,
            &args.checkpoint,
            device,
        );
    }
    if args.save_warmup_only {
        ensure!(steps > 0, "no warmup updates");
        return depth_motion_experiment::save_state(&args.checkpoint, &model, &optimizer, &config);
    }
    let snapshot = model.valid();
    let final_loss = loss_value(
        &snapshot,
        &probe,
        &args,
        &norm,
        device,
        stage(false),
        position,
    );
    ensure!(final_loss.is_finite(), "final loss is nonfinite");
    println!("final clean-probe loss {final_loss:.6}");
    if overfit {
        ensure!(
            final_loss < initial,
            "the fixed clean batch did not overfit"
        );
        verify_context(&snapshot, &fixed[0], args.flight, device)?;
    }
    let mut verification = fixed[0].clone();
    if ray && let Some(truth) = verification.ray_truth.take() {
        verification.input.score_frames = truth.frames;
    }
    let before = run_inference(&snapshot, &verification, &config, device);
    fs::create_dir_all(&args.checkpoint)?;
    snapshot
        .save_file(args.checkpoint.join("weights.bpk"))
        .map_err(|error| anyhow::anyhow!("save checkpoint: {error:?}"))?;
    write_json(&args.checkpoint.join("model.json"), &config)?;
    write_json(
        &args.checkpoint.join("verification-input.json"),
        &verification.input,
    )?;
    write_json(&args.checkpoint.join("before-save.json"), &before)?;
    write_json(
        &args.checkpoint.join("training-summary.json"),
        &json!({"initial_probe_loss":initial,
        "final_probe_loss":final_loss,"steps":steps,"depth_warmup_steps":warmup_steps,"overfit":overfit,
        "verification_shot":fixed[0].id}),
    )?;
    Ok(())
}

fn verify_context(
    model: &ShotModel,
    original: &Example,
    kind: FlightKind,
    device: &Device,
) -> Result<()> {
    let mut context = original.input.clone();
    context.pre_contact = Some(PreContact {
        preceding_bounce: Some(true),
        toss: Some(false),
        ..PreContact::default()
    });
    let mut longer = original.input.clone();
    let last = longer.detections.last().unwrap().clone();
    longer.detections.extend((1..=17).map(|i| data::Detection {
        time_s: last.time_s + i as f32 / 60.,
        pixel: last.pixel,
    }));
    longer.duration_s = longer
        .duration_s
        .max(longer.detections.last().unwrap().time_s);
    let mut mirrored = original.input.clone();
    mirrored.camera = mirrored.camera.half_turn();
    let make = |input| Example {
        render_camera: None,
        id: String::new(),
        input,
        path: None,
        spin: None,
        stroke: None,
        region: 0,
        missing_count: 0,
        wrong_track: false,
        bounce_truth: None,
        ray_truth: None,
    };
    let alone = model.forward(&Batch::with_ray_inputs(
        &[make(original.input.clone())],
        kind,
        model.ray_inputs(),
        device,
    ));
    let together = model.forward(&Batch::with_ray_inputs(
        &[
            make(original.input.clone()),
            make(context),
            make(longer),
            make(mirrored),
        ],
        kind,
        model.ray_inputs(),
        device,
    ));
    let change = |a: Vec<f32>, b: &[f32]| {
        a.into_iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max)
    };
    let flight_values = |prediction: model::Prediction| {
        if let Some(ray) = prediction.ray {
            let width = ray.depth_m.dims()[1];
            let observed = original.input.detections.len();
            let depth = values(ray.depth_m);
            let confidence = values(ray.confidence_logit);
            let result = depth
                .chunks_exact(width)
                .zip(confidence.chunks_exact(width))
                .flat_map(|(d, c)| d[..observed].iter().chain(&c[..observed]).copied())
                .collect();
            (observed * 2, result)
        } else {
            let flight = prediction.flight.unwrap();
            (flight.dims()[1], values(flight))
        }
    };
    let spin = values(together.spin.clone());
    let stroke = values(together.stroke_logits.clone());
    let (width, flight) = flight_values(together);
    ensure!(
        change(flight_values(alone).1, &flight[..width]) < 0.005,
        "padding changed the flight query"
    );
    ensure!(
        change(flight[..width].to_vec(), &flight[3 * width..4 * width]) < 0.005,
        "a half-turn changed the canonical flight prediction"
    );
    ensure!(
        change(flight[0..width].to_vec(), &flight[width..2 * width]) < 1e-6
            && change(spin[..2].to_vec(), &spin[2..4]) < 1e-6,
        "pre-contact context leaked to flight or spin"
    );
    ensure!(
        change(
            stroke[..STROKES.len()].to_vec(),
            &stroke[STROKES.len()..2 * STROKES.len()]
        ) > 1e-5,
        "stroke did not respond to context"
    );
    println!("Padding invariant and pre-contact context isolates to the stroke head");
    Ok(())
}

fn error_summary(errors: &mut [f32]) -> Value {
    errors.sort_by(f32::total_cmp);
    if errors.is_empty() {
        return Value::Null;
    }
    let q = |p: f64| {
        let k = p * (errors.len() - 1) as f64;
        errors[k.floor() as usize] * (1.0 - k.fract() as f32)
            + errors[k.ceil() as usize] * k.fract() as f32
    };
    json!({"count":errors.len(),"p50":q(0.5),"p90":q(0.9)})
}

#[derive(Default)]
struct DirectionMetrics {
    shots: HashSet<String>,
    paths: Vec<f32>,
    correct: usize,
}

impl DirectionMetrics {
    fn json(&mut self) -> Value {
        let views = self.paths.len();
        json!({"shots":self.shots.len(),"views":views,"direction_correct":self.correct,
            "direction_accuracy":(views>0).then(||self.correct as f32 / views as f32),
            "path_rmse_m":error_summary(&mut self.paths)})
    }
}

#[derive(Default)]
struct Metrics {
    attempted: usize,
    wrong: usize,
    masked: usize,
    paths: Vec<f32>,
    directions: [DirectionMetrics; 2],
    speeds: Vec<f32>,
    velocities: Vec<f32>,
    spins: Vec<[f32; 2]>,
    confusion: [[usize; STROKES.len()]; STROKES.len()],
}

impl Metrics {
    fn update(&mut self, rows: &[(&Example, &Decoded)], joint: bool) {
        for (example, predicted) in rows {
            self.wrong += usize::from(example.wrong_track);
            self.masked += example.missing_count;
            if let Some((p, v)) = &example.path {
                let path_error = vector_rmse(&predicted.positions, p);
                self.paths.push(path_error);
                let truth_dx = p[NODES - 1][0] - p[0][0];
                if truth_dx != 0.0 {
                    let fitted_dx = predicted.positions[NODES - 1][0] - predicted.positions[0][0];
                    let direction = &mut self.directions[usize::from(truth_dx < 0.0)];
                    direction.shots.insert(example.id.clone());
                    direction.paths.push(path_error);
                    direction.correct += usize::from(truth_dx * fitted_dx > 0.0);
                }
                self.velocities.push(vector_rmse(&predicted.velocities, v));
                if let Some((a, b)) = example.input.span() {
                    self.speeds.push(
                        (speed_from_nodes(&predicted.positions, example.input.duration_s, a, b)
                            - example.speed().unwrap())
                        .abs(),
                    );
                }
            }
            if joint {
                if let Some(label) = example.spin {
                    self.spins.push(std::array::from_fn(|i| {
                        (predicted.spin[i] - label[i]).abs()
                    }));
                }
                if let Some(label) = example.stroke {
                    self.confusion[label][category(&predicted.probabilities)] += 1;
                }
            }
        }
    }

    fn json(&mut self) -> Value {
        let recall: Vec<_> = self
            .confusion
            .iter()
            .enumerate()
            .map(|(class, row)| {
                let total: usize = row.iter().sum();
                (total > 0).then(|| row[class] as f32 / total as f32)
            })
            .collect();
        let total: usize = self.confusion.iter().flatten().sum();
        let accurate: usize = self.confusion.iter().enumerate().map(|(i, r)| r[i]).sum();
        json!({"attempted":self.attempted,"wrong_track_examples":self.wrong,"masked_observations":self.masked,
            "path_rmse_m":error_summary(&mut self.paths),"average_speed_absolute_error_kmh":error_summary(&mut self.speeds),
            "velocity_rmse_m_s":error_summary(&mut self.velocities),
            "direction":{"increasing_x":self.directions[0].json(),"decreasing_x":self.directions[1].json()},
            "spin_label_views":self.spins.len(),"stroke_label_views":total,
            "spin_mae_rad_s":(!self.spins.is_empty()).then(|| std::array::from_fn::<_,2,_>(|i|
                self.spins.iter().map(|s| s[i]).sum::<f32>()/self.spins.len() as f32)),
            "stroke_categories":STROKES,"stroke_recall":recall,"stroke_confusion":self.confusion,
            "stroke_accuracy":(total>0).then(||accurate as f32 / total as f32)})
    }
}

fn vector_rmse(a: &[Vec3], b: &[Vec3]) -> f32 {
    (a.iter()
        .zip(b)
        .map(|(a, b)| norm(sub(*a, *b)).powi(2))
        .sum::<f32>()
        / NODES as f32)
        .sqrt()
}

fn evaluation_examples(
    selected: &[&ShotRecord],
    seed: u64,
    corruption: Corruption,
    augment: &Augment,
) -> (Vec<Example>, [usize; 3]) {
    evaluation_in_views(selected, seed, corruption, augment, false)
}

fn evaluation_in_views(
    selected: &[&ShotRecord],
    seed: u64,
    corruption: Corruption,
    augment: &Augment,
    oblique: bool,
) -> (Vec<Example>, [usize; 3]) {
    let mut attempted = [0; 3];
    let mut examples = Vec::new();
    for record in selected {
        // Real inputs already carry their actual camera. AD trajectories are
        // rendered once per reserved camera region, outside the training draws.
        let regions = if record.input.is_some() { 1 } else { 3 };
        for (region, count) in attempted.iter_mut().enumerate().take(regions) {
            *count += 1;
            if let Some(example) = prepare_view(
                record, region, true, seed, 0, corruption, true, augment, oblique,
            ) {
                examples.push(example);
            }
        }
    }
    examples.sort_by_key(|ex| ex.input.detections.len());
    (examples, attempted)
}

fn evaluate(
    root: &Path,
    data: &Path,
    split: Split,
    corruption: Corruption,
    oblique: bool,
    batch_size: usize,
    device: &Device,
    spline: SplineOptions,
    baseline: Option<&Path>,
) -> Result<Value> {
    ensure!(batch_size > 0, "evaluation batch size must be positive");
    let (model, config) = load(root, device)?;
    let records = read_data(data)?;
    let selected: Vec<_> = records.iter().filter(|r| r.split == split).collect();
    ensure!(!selected.is_empty(), "empty evaluation split");
    let (examples, attempted) = evaluation_in_views(
        &selected,
        config.seed,
        corruption,
        &Augment::load()?,
        oblique,
    );
    if let Some(settings) = config.ray_spline {
        let settings = spline.apply(settings)?;
        let baseline = baseline.map(|path| load(path, device)).transpose()?;
        ensure!(
            baseline
                .as_ref()
                .is_none_or(|(_, config)| config.flight != FlightKind::RaySpline),
            "the matched baseline must be a drag or global-spline checkpoint"
        );
        use std::io::Write as _;
        let mut dump = std::env::var_os("BOUNCE_DUMP")
            .map(std::fs::File::create)
            .transpose()?
            .map(std::io::BufWriter::new);
        let mut aggregate = ray_inference::Evaluation::default();
        for chunk in examples.chunks(batch_size) {
            let predictions = ray_inference::predict(
                &model,
                chunk,
                &config.normalization,
                settings,
                device,
                true,
            );
            let matches = baseline.as_ref().map(|(model, config)| {
                predict(model, chunk, config.flight, &config.normalization, device)
            });
            for (i, (example, inference)) in chunk.iter().zip(&predictions).enumerate() {
                if let Some(file) = &mut dump
                    && let Some(row) = ray_inference::bounce_record(example, inference)
                {
                    serde_json::to_writer(&mut *file, &row)?;
                    writeln!(file)?;
                }
                aggregate.add(example, inference, config.mode == Mode::Joint, settings);
                if let Some(matches) = &matches {
                    aggregate.add_baseline(example, inference, &matches[i]);
                }
            }
        }
        if let Some(file) = &mut dump {
            file.flush()?;
        }
        return Ok(
            json!({"flight":config.flight,"mode":config.mode,"split":split,"oblique":oblique,"ray_inputs":config.ray_inputs,
            "corruption":corruption,"settings":settings,"underlying_shots":selected.len(),
            "attempted_views":attempted.into_iter().sum::<usize>(),
            "aggregate":aggregate.json(settings)}),
        );
    }
    ensure!(
        baseline.is_none(),
        "matched baseline scoring requires a ray-spline checkpoint"
    );
    let mut groups = attempted.map(|attempted| Metrics {
        attempted,
        ..Metrics::default()
    });
    let mut aggregate = Metrics {
        attempted: attempted.into_iter().sum(),
        ..Metrics::default()
    };
    for chunk in examples.chunks(batch_size) {
        let decoded = predict(&model, chunk, config.flight, &config.normalization, device);
        let rows: Vec<_> = chunk.iter().zip(&decoded).collect();
        ensure!(
            rows.iter().all(|(_, d)| d
                .positions
                .iter()
                .chain(&d.velocities)
                .flatten()
                .all(|v| v.is_finite())),
            "nonfinite predicted path"
        );
        aggregate.update(&rows, config.mode == Mode::Joint);
        for (region, group) in groups.iter_mut().enumerate() {
            let region_rows: Vec<_> = rows
                .iter()
                .copied()
                .filter(|(ex, _)| ex.region == region)
                .collect();
            group.update(&region_rows, config.mode == Mode::Joint);
        }
    }
    Ok(
        json!({"flight":config.flight,"mode":config.mode,"flight_objective":config.flight_objective,
              "split":split,"corruption":corruption,"oblique":oblique,
              "underlying_shots":selected.len(),"aggregate":aggregate.json(),
              "left_corner":groups[0].json(),"midpoint":groups[1].json(),"right_corner":groups[2].json()}),
    )
}

fn main() -> Result<()> {
    let args = Arguments::parse();
    let device = Device::cuda(args.gpu);
    match args.operation {
        Operation::InferRallies(args) => rally_tagger::infer::infer(args, &device),
        Operation::TrainRallies(args) => rally_tagger::train(args, &device),
        Operation::ScoreFlightHead(args) => rally_tagger::frames::diagnostic::score(args, &device),
        Operation::TrainRallyEvents(args) => rally_tagger::frames::train(args, &device),
        Operation::GenerateRallies(args) => real_physics_data::rally::generate(args),
        Operation::GenerateRealPhysics(args) => real_physics_data::generate(args),
        Operation::VerifyCoupledSpline => coupled_spline::verify(&device),
        Operation::TrainRealPhysics(args) => stage2::train(args, &device),
        Operation::InferRealPhysics(args) => stage2_inference::infer(args, &device),
        Operation::RefineTwoArcOde { cases, output } => two_arc_ode::run(&cases, &output),
        Operation::TrainTwoArc(args) => two_arc_train::train(args, &device),
        Operation::EvaluateTwoArc(args) => two_arc_train::evaluate(args, &device),
        Operation::VerifyTwoArc { fixture, output } => {
            let fixtures: Vec<two_arc::Fixture> = read_json(&fixture)?;
            let fits: Vec<_> = fixtures
                .iter()
                .map(|fixture| match fixture.fit() {
                    Ok(fit) => json!({"fit":fit}),
                    Err(reason) => json!({"reason":reason}),
                })
                .collect();
            write_json(&output, &fits)
        }
        Operation::VerifyDecoder { fixture } => verify_decoder(&fixture, &device),
        Operation::VerifyRaySpline { fixture } => ray_spline::verify(&fixture, &device),
        Operation::DiagnoseLaunch {
            data,
            checkpoint,
            output,
        } => launch_diagnostic::run(&data, &checkpoint, &output, &device),
        Operation::AuditMotion {
            data,
            baseline,
            checkpoint,
            output,
        } => motion_audit::run(&data, &baseline, &checkpoint, &output, &device),
        Operation::AuditRayDepth {
            data,
            checkpoint,
            output,
        } => ray_depth_audit::run(&data, &checkpoint, &output, &device),
        Operation::ContinueDepthMotion(args) => depth_motion_experiment::run(args, &device),
        Operation::CalibratePositionLoss(args) => depth_motion_experiment::calibrate(args, &device),
        Operation::Train(options) => train(options, &device),
        Operation::SpinFeatures {
            checkpoint,
            inputs,
            output,
            batch_size,
        } => spin_class::export(&checkpoint, &inputs, &output, batch_size, &device),
        Operation::Infer {
            checkpoint,
            input,
            output: path,
            spin_classifier,
            spline,
        } => {
            let (model, mut config) = load(&checkpoint, &device)?;
            if let Some(settings) = config.ray_spline {
                config.ray_spline = Some(spline.apply(settings)?);
            }
            #[derive(Deserialize)]
            struct InferenceRequest {
                #[serde(flatten)]
                input: ShotInput,
                bounce_detection: Option<Value>,
            }
            let request: InferenceRequest = read_json(&input)?;
            let input = request.input;
            if config.flight == FlightKind::RaySpline {
                input.validate_observations()?;
            } else {
                ensure!(
                    input.bounce.is_none(),
                    "marked-bounce input requires a ray-spline checkpoint"
                );
                input.validate()?;
            }
            let example = Example::observations(input);
            let mut result = if let Some(path) = spin_classifier {
                ensure!(
                    config.mode == Mode::Joint,
                    "spin classification requires a joint checkpoint"
                );
                let settings = config
                    .ray_spline
                    .context("spin classification requires a ray spline")?;
                let classifier: spin_class::Classifier = read_json(&path)?;
                let decoded = ray_inference::predict(
                    &model,
                    std::slice::from_ref(&example),
                    &config.normalization,
                    settings,
                    &device,
                    false,
                );
                let mut out = ray_inference::output(&example, &decoded[0], true, settings);
                out["spin_class"] =
                    classifier.predict(decoded[0].spin_features(&example.input, settings))?;
                out
            } else {
                run_inference(&model, &example, &config, &device)
            };
            if let Some(detection) = request.bounce_detection {
                result["bounce_detection"] = detection;
            }
            write_json(&path, &result)
        }
        Operation::Evaluate {
            checkpoint,
            data,
            output,
            split,
            corruption,
            oblique,
            batch_size,
            spline,
            baseline,
        } => write_json(
            &output,
            &evaluate(
                &checkpoint,
                &data,
                split,
                corruption,
                oblique,
                batch_size,
                &device,
                spline,
                baseline.as_deref(),
            )?,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{Checkpoint, PositionLoss, balanced_batches};
    use serde_json::json;

    #[test]
    fn position_settings_round_trip_and_legacy_checkpoints_default_to_scaled() {
        let mut old = json!({
            "schema_version":1, "flight":"drag", "mode":"joint",
            "normalization":{
                "position_mean":[0.,0.,0.], "position_scale":[5.26,2.10,2.29],
                "velocity_mean":[0.,0.,0.], "velocity_scale":[1.,1.,1.],
                "speed_scale":1., "spin_mean":[0.,0.], "spin_scale":[1.,1.]
            },
            "seed":731, "steps":80, "learning_rate":0.0003, "batch_size":128,
            "training_shots":542, "spin_labels":423, "stroke_labels":542
        });
        let config: Checkpoint = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(config.position.position_loss, PositionLoss::ScaledHuber);
        assert_eq!(config.position.position_loss_weight, 1.);
        old["position_loss"] = json!("meter_huber");
        old["position_loss_weight"] = json!(0.25);
        let config: Checkpoint = serde_json::from_value(old).unwrap();
        let stored = serde_json::to_value(config).unwrap();
        assert_eq!(stored["position_loss"], "meter_huber");
        assert_eq!(stored["position_loss_weight"], 0.25);
    }

    #[test]
    fn balances_sorted_examples_without_changing_update_count() {
        let examples: Vec<_> = (0..529).collect();
        let batches = balanced_batches(&examples, 128);
        assert_eq!(
            batches.iter().map(|batch| batch.len()).collect::<Vec<_>>(),
            [106, 106, 106, 106, 105]
        );
        assert!(batches.into_iter().flatten().eq(examples.iter()));
        assert_eq!(balanced_batches(&examples[..256], 128).len(), 2);
        assert!(balanced_batches(&examples[..0], 128).is_empty());
    }
}
