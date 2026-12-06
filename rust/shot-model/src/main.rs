mod data;
mod geometry;
mod launch_diagnostic;
mod model;
mod motion;
mod motion_audit;

use anyhow::{Context, Result, ensure};
use burn::{
    optim::{AdamWConfig, GradientsParams},
    prelude::*,
    tensor::activation::softmax,
};
use clap::{Parser, Subcommand, ValueEnum};
use data::{
    Augment, Corruption, Example, PreContact, STROKES, ShotInput, ShotRecord, Split, prepare,
    read_data,
};
use geometry::{Vec3, norm, sub, turn_direction, turn_point};
use model::{Batch, FlightObjective, Normalization, ShotModel};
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
    VerifyDecoder {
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
    Train(TrainArgs),
    Infer {
        checkpoint: PathBuf,
        input: PathBuf,
        output: PathBuf,
    },
    Evaluate {
        checkpoint: PathBuf,
        data: PathBuf,
        output: PathBuf,
        #[arg(long, value_enum, default_value = "test")]
        split: Split,
        #[arg(long, value_enum, default_value = "clean")]
        corruption: Corruption,
        #[arg(long, default_value_t = 128)]
        batch_size: usize,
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
}

#[derive(Deserialize, Serialize)]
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
    let model = ShotModel::new(config.flight, device)
        .try_load_file(root.join("weights.bpk"))
        .map_err(|error| anyhow::anyhow!("load checkpoint: {error:?}"))?
        .valid();
    Ok((model, config))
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
        norm.flight_parameters(kind, output.flight),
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

fn loss_value(
    model: &ShotModel,
    batch: &[Example],
    args: &TrainArgs,
    norm: &Normalization,
    device: &Device,
) -> f32 {
    let input = Batch::new(batch, device);
    input
        .loss(
            model.forward(&input),
            args.flight,
            norm,
            args.mode == Mode::Joint,
            args.flight_objective,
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
    let mut selected: Vec<_> = records
        .iter()
        .filter(|r| {
            r.split == Split::Train
                && (r.flight().is_some() || r.spin_rad_s.is_some() || r.stroke.is_some())
        })
        .collect();
    let norm = Normalization::fit(&selected)?;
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
    let make_epoch = |epoch, clean| {
        let corruption = if clean {
            Corruption::Clean
        } else {
            Corruption::Mixed
        };
        let mut batch: Vec<_> = selected
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                prepare(
                    row,
                    (i + epoch) % 3,
                    false,
                    args.seed,
                    epoch,
                    corruption,
                    !clean,
                    &augment,
                )
            })
            .collect();
        batch.sort_by_key(|ex| ex.input.detections.len());
        batch
    };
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
    let mut model = ShotModel::new(args.flight, &train_device).train();
    let initial = loss_value(&model.valid(), &probe, &args, &norm, device);
    ensure!(initial.is_finite(), "initial loss is nonfinite");
    println!("initial clean-probe loss {initial:.6}");
    let mut optimizer = AdamWConfig::new().init();
    let mut steps = 0;
    let mut update = |model: ShotModel, examples: &[Example]| -> Result<ShotModel> {
        let input = Batch::new(examples, &train_device);
        if input.counts[0] == 0 && (!joint || input.counts[2] + input.counts[3] == 0) {
            return Ok(model);
        }
        let loss = input.loss(
            model.forward(&input),
            args.flight,
            &norm,
            joint,
            args.flight_objective,
        );
        let loss_value = loss.clone().into_scalar::<f32>();
        ensure!(
            loss_value.is_finite(),
            "training loss is nonfinite at update {steps}"
        );
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        steps += 1;
        if steps == 1 || steps % 10 == 0 {
            println!(
                "update {steps}, loss {loss_value:.6}, label counts {:?}",
                input.counts
            );
        }
        Ok(optimizer.step(args.learning_rate, model, gradients))
    };
    if overfit {
        for _ in 0..args.overfit_steps {
            model = update(model, &fixed)?;
        }
    } else {
        for epoch in 0..args.epochs {
            let data = make_epoch(epoch, false);
            // Each mean loss gets a full update. Balance the length-sorted groups
            // so the longest shots do not get a disproportionate update.
            let mut batches = balanced_batches(&data, args.batch_size);
            batches.shuffle(&mut ChaCha8Rng::seed_from_u64(
                args.seed.wrapping_add(epoch as u64),
            ));
            for batch in batches {
                model = update(model, batch)?;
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
    let snapshot = model.valid();
    let final_loss = loss_value(&snapshot, &probe, &args, &norm, device);
    ensure!(final_loss.is_finite(), "final loss is nonfinite");
    println!("final clean-probe loss {final_loss:.6}");
    if overfit {
        ensure!(
            final_loss < initial,
            "the fixed clean batch did not overfit"
        );
        verify_context(&snapshot, &fixed[0], device)?;
    }
    let config = Checkpoint {
        schema_version: 1,
        flight: args.flight,
        mode: args.mode,
        flight_objective: args.flight_objective,
        normalization: norm,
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
    };
    let decoded = predict(
        &snapshot,
        &fixed[..1],
        config.flight,
        &config.normalization,
        device,
    );
    let before = output(&fixed[0].input, &decoded[0], config.flight, joint);
    fs::create_dir_all(&args.checkpoint)?;
    snapshot
        .save_file(args.checkpoint.join("weights.bpk"))
        .map_err(|error| anyhow::anyhow!("save checkpoint: {error:?}"))?;
    write_json(&args.checkpoint.join("model.json"), &config)?;
    write_json(
        &args.checkpoint.join("verification-input.json"),
        &fixed[0].input,
    )?;
    write_json(&args.checkpoint.join("before-save.json"), &before)?;
    write_json(
        &args.checkpoint.join("training-summary.json"),
        &json!({"initial_probe_loss":initial,
        "final_probe_loss":final_loss,"steps":steps,"overfit":overfit,
        "verification_shot":fixed[0].id}),
    )?;
    Ok(())
}

fn verify_context(model: &ShotModel, original: &Example, device: &Device) -> Result<()> {
    let mut context = original.input.clone();
    context.pre_contact = Some(PreContact {
        preceding_bounce: Some(true),
        toss: Some(false),
        ..PreContact::default()
    });
    let mut longer = original.input.clone();
    longer.detections.resize(
        longer.detections.len() + 17,
        longer.detections.last().unwrap().clone(),
    );
    let mut mirrored = original.input.clone();
    mirrored.camera = mirrored.camera.half_turn();
    let make = |input| Example {
        id: String::new(),
        input,
        path: None,
        spin: None,
        stroke: None,
        region: 0,
        missing_count: 0,
        wrong_track: false,
    };
    let alone = model.forward(&Batch::new(&[make(original.input.clone())], device));
    let together = model.forward(&Batch::new(
        &[
            make(original.input.clone()),
            make(context),
            make(longer),
            make(mirrored),
        ],
        device,
    ));
    let change = |a: Vec<f32>, b: &[f32]| {
        a.into_iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max)
    };
    let width = together.flight.dims()[1];
    let flight = values(together.flight);
    let spin = values(together.spin);
    let stroke = values(together.stroke_logits);
    ensure!(
        change(values(alone.flight), &flight[..width]) < 0.005,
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
    let mut attempted = [0; 3];
    let mut examples = Vec::new();
    for record in selected {
        // Real inputs already carry their actual camera. AD trajectories are
        // rendered once per reserved camera region, outside the training draws.
        let regions = if record.input.is_some() { 1 } else { 3 };
        for (region, count) in attempted.iter_mut().enumerate().take(regions) {
            *count += 1;
            if let Some(example) = prepare(record, region, true, seed, 0, corruption, true, augment)
            {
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
    batch_size: usize,
    device: &Device,
) -> Result<Value> {
    ensure!(batch_size > 0, "evaluation batch size must be positive");
    let (model, config) = load(root, device)?;
    let records = read_data(data)?;
    let selected: Vec<_> = records.iter().filter(|r| r.split == split).collect();
    ensure!(!selected.is_empty(), "empty evaluation split");
    let (examples, attempted) =
        evaluation_examples(&selected, config.seed, corruption, &Augment::load()?);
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
              "split":split,"corruption":corruption,
              "underlying_shots":selected.len(),"aggregate":aggregate.json(),
              "left_corner":groups[0].json(),"midpoint":groups[1].json(),"right_corner":groups[2].json()}),
    )
}

fn main() -> Result<()> {
    let args = Arguments::parse();
    let device = Device::cuda(args.gpu);
    match args.operation {
        Operation::VerifyDecoder { fixture } => verify_decoder(&fixture, &device),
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
        Operation::Train(options) => train(options, &device),
        Operation::Infer {
            checkpoint,
            input,
            output: path,
        } => {
            let (model, config) = load(&checkpoint, &device)?;
            let input: ShotInput = read_json(&input)?;
            input.validate()?;
            let example = Example {
                id: String::new(),
                input,
                path: None,
                spin: None,
                stroke: None,
                region: 0,
                missing_count: 0,
                wrong_track: false,
            };
            let decoded = predict(
                &model,
                std::slice::from_ref(&example),
                config.flight,
                &config.normalization,
                &device,
            );
            write_json(
                &path,
                &output(
                    &example.input,
                    &decoded[0],
                    config.flight,
                    config.mode == Mode::Joint,
                ),
            )
        }
        Operation::Evaluate {
            checkpoint,
            data,
            output,
            split,
            corruption,
            batch_size,
        } => write_json(
            &output,
            &evaluate(&checkpoint, &data, split, corruption, batch_size, &device)?,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::balanced_batches;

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
