use std::path::Path;

use anyhow::{Context, Result, ensure};
use burn::{
    module::Param,
    optim::{AdamConfig, GradientsParams},
    prelude::*,
};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    Checkpoint, adamw,
    data::{Augment, Corruption, Example, ShotRecord, Split, prepare, read_data},
    geometry::{Vec3, dot, norm, sub},
    model::{Batch, FlightObjective, Normalization, ShotModel},
    motion::{FlightKind, NODES, decode, sample_node_path, tensor, values},
    read_json, write_json,
};

const KIND: FlightKind = FlightKind::Drag;
const PAIRS: usize = 4;
const DIRECT_STEPS: usize = 480;
const ENCODER_STEPS: usize = 2400;
const ENCODER_LR: f64 = 3e-4;

fn court_dx(path: &[Vec3]) -> f32 {
    path[path.len() - 1][0] - path[0][0]
}

fn select(records: &[ShotRecord], seed: u64) -> Result<Vec<Example>> {
    let augment = Augment::load()?;
    let mut toward = Vec::new();
    let mut away = Vec::new();
    for row in records.iter().filter(|row| {
        row.split == Split::Train
            && row.stroke.as_deref() == Some("groundstroke")
            && row.flight().is_some()
            && row.input.is_none()
    }) {
        let Some(example) = prepare(row, 1, true, seed, 0, Corruption::Clean, false, &augment)
        else {
            continue;
        };
        let duration = example.input.duration_s;
        let (start, end) = example.input.span().context("missing detections")?;
        let path = &example.path.as_ref().context("missing trajectory")?.0;
        let dx = court_dx(path);
        if end - start < 0.96 * duration || dx.abs() < 4.0 {
            continue;
        }
        let group = if dx > 0.0 { &mut toward } else { &mut away };
        group.push((example, dx.abs()));
    }
    ensure!(
        toward.len() >= PAIRS && away.len() >= PAIRS,
        "insufficient fully visible groundstrokes in both directions"
    );

    let mut selected = Vec::with_capacity(PAIRS * 2);
    for _ in 0..PAIRS {
        let (i, j, _) = toward
            .iter()
            .enumerate()
            .flat_map(|(i, (a, dx_a))| {
                away.iter().enumerate().map(move |(j, (b, dx_b))| {
                    let count_gap = a.input.detections.len().abs_diff(b.input.detections.len());
                    let duration_gap = (a.input.duration_s - b.input.duration_s).abs();
                    let score =
                        duration_gap + 0.025 * count_gap as f32 + 0.002 * (dx_a - dx_b).abs();
                    (i, j, score)
                })
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .context("missing matched pair")?;
        selected.push(toward.swap_remove(i).0);
        selected.push(away.swap_remove(j).0);
    }
    Ok(selected)
}

#[derive(Serialize)]
struct ShotMetrics {
    id: String,
    truth_launch_xyz_m: Vec3,
    truth_launch_velocity_m_s: Vec3,
    fitted_launch_xyz_m: Vec3,
    fitted_launch_velocity_m_s: Vec3,
    launch_position_error_m: f32,
    launch_velocity_error_m_s: f32,
    path_rmse_m: f32,
    truth_dx_m: f32,
    fitted_dx_m: f32,
    direction_correct: bool,
    median_pixel_miss_px: Option<f32>,
    detections: usize,
    nonpositive_depth: usize,
}

fn score(example: &Example, path: &[Vec3], velocity: &[Vec3]) -> ShotMetrics {
    let (truth, truth_velocity) = example.path.as_ref().expect("metric shot");
    let camera = &example.input.camera;
    let mut pixel_errors = Vec::new();
    for detection in &example.input.detections {
        let (p, _) = sample_node_path(path, velocity, example.input.duration_s, detection.time_s);
        let q = camera
            .world_to_camera
            .map(|axis| dot(axis, sub(p, camera.position_m)));
        if q[2] > 0.01 {
            // Include predictions outside the image so they still incur reprojection error.
            let projected: [f32; 2] =
                std::array::from_fn(|i| q[i] / q[2] * camera.focal_px[i] + camera.principal_px[i]);
            pixel_errors
                .push((projected[0] - detection.pixel[0]).hypot(projected[1] - detection.pixel[1]));
        }
    }
    pixel_errors.sort_by(f32::total_cmp);
    let count = pixel_errors.len();
    let median =
        (count > 0).then(|| (pixel_errors[(count - 1) / 2] + pixel_errors[count / 2]) * 0.5);
    let truth_dx = court_dx(truth);
    let fitted_dx = court_dx(path);
    ShotMetrics {
        id: example.id.clone(),
        truth_launch_xyz_m: truth[0],
        truth_launch_velocity_m_s: truth_velocity[0],
        fitted_launch_xyz_m: path[0],
        fitted_launch_velocity_m_s: velocity[0],
        launch_position_error_m: norm(sub(path[0], truth[0])),
        launch_velocity_error_m_s: norm(sub(velocity[0], truth_velocity[0])),
        path_rmse_m: (truth
            .iter()
            .zip(path)
            .map(|(a, b)| norm(sub(*a, *b)).powi(2))
            .sum::<f32>()
            / NODES as f32)
            .sqrt(),
        truth_dx_m: truth_dx,
        fitted_dx_m: fitted_dx,
        direction_correct: truth_dx * fitted_dx > 0.0,
        median_pixel_miss_px: median,
        detections: example.input.detections.len(),
        nonpositive_depth: example.input.detections.len() - count,
    }
}

fn measure(
    data: &[Example],
    batch: &Batch,
    launch: Tensor<2>,
    norm: &Normalization,
) -> Result<Vec<ShotMetrics>> {
    let (path, velocity) = decode(
        KIND,
        norm.flight_parameters(KIND, launch),
        batch.durations.clone(),
    );
    let (path, velocity) = (values(path), values(velocity));
    ensure!(
        path.iter().chain(&velocity).all(|v| v.is_finite()),
        "nonfinite predicted path"
    );
    let vectors = |array: &[f32]| -> Vec<Vec3> {
        array
            .chunks_exact(3)
            .map(|row| row.try_into().unwrap())
            .collect()
    };
    Ok(data
        .iter()
        .zip(
            path.chunks_exact(NODES * 3)
                .zip(velocity.chunks_exact(NODES * 3)),
        )
        .map(|(example, (p, v))| score(example, &vectors(p), &vectors(v)))
        .collect())
}

#[derive(Module, Debug)]
struct Launch {
    parameters: Param<Tensor<2>>,
}

fn direct(example: &Example, config: &Checkpoint, device: &Device) -> Result<Value> {
    let normalization = &config.normalization;
    let examples = std::slice::from_ref(example);
    let train = device.clone().autodiff();
    let training = Batch::new(examples, &train);
    let evaluation = Batch::new(examples, device);
    let (path, velocity) = example.path.as_ref().context("metric label")?;
    let true_launch: Vec<_> = path[0]
        .into_iter()
        .chain(velocity[0])
        .zip(
            normalization
                .position_mean
                .into_iter()
                .chain(normalization.velocity_mean),
        )
        .zip(
            normalization
                .position_scale
                .into_iter()
                .chain(normalization.velocity_scale),
        )
        .map(|((v, mean), scale)| (v - mean) / scale)
        .collect();
    ensure!(
        true_launch.iter().all(|x| x.abs() <= 6.0),
        "shot launch exceeds the decoder clamp"
    );
    let mut starts = Vec::new();
    let mut lowest = f32::INFINITY;
    let mut chosen = 0;
    for (name, initial) in [("training_mean", vec![0.; 6]), ("ad_launch", true_launch)] {
        let mut model = Launch {
            parameters: Param::from_tensor(tensor(initial, [1, 6], &train)),
        };
        let mut optimizer = AdamConfig::new().init();
        let mut best = (f32::INFINITY, 0, Vec::new());
        let mut initial_loss = 0.0;
        for step in 0..=DIRECT_STEPS {
            let objective = training.flight_loss(
                model.parameters.val(),
                KIND,
                normalization,
                FlightObjective::Current,
                config.position,
            );
            let loss = objective.clone().into_scalar::<f32>();
            ensure!(loss.is_finite(), "nonfinite direct objective");
            if step == 0 {
                initial_loss = loss;
            }
            if loss < best.0 {
                best = (loss, step, values(model.parameters.val()));
            }
            if step == DIRECT_STEPS {
                break;
            }
            let learning_rate = [0.04, 0.01, 0.002][step / (DIRECT_STEPS / 3)];
            let grads = GradientsParams::from_grads(objective.backward(), &model);
            model = optimizer.step(learning_rate, model, grads);
        }
        let (loss, step, parameters) = best;
        let mut metrics = measure(
            examples,
            &evaluation,
            tensor(parameters, [1, 6], device),
            normalization,
        )?;
        if loss < lowest {
            lowest = loss;
            chosen = starts.len();
        }
        starts.push(json!({
            "initialization": name, "initial_loss": initial_loss, "loss": loss,
            "best_step": step, "shot": metrics.remove(0),
        }));
    }
    println!("direct {} loss {lowest:.7}", example.id);
    Ok(json!({"chosen_start": chosen, "starts": starts}))
}

fn encoder(
    examples: &[Example],
    checkpoint: &Path,
    config: &Checkpoint,
    device: &Device,
    warm_start: bool,
) -> Result<Vec<Value>> {
    let mode = if warm_start {
        "frozen_start"
    } else {
        "scratch"
    };
    let norm = &config.normalization;
    let train = device.clone().autodiff();
    train.seed(config.seed);
    let mut model = ShotModel::new(KIND, &train);
    if warm_start {
        model = model
            .try_load_file(checkpoint.join("weights.bpk"))
            .map_err(|e| anyhow::anyhow!("load frozen weights: {e:?}"))?;
    }
    let mut model = model.train();
    let training = Batch::new(examples, &train);
    let evaluation = Batch::new(examples, device);
    let mut optimizer = adamw();
    let mut snapshots = Vec::new();
    for step in 0..=ENCODER_STEPS {
        if [0, 40, 320, 800, 1600, ENCODER_STEPS].contains(&step) {
            let launch = model.valid().forward(&evaluation).flight.unwrap();
            let loss = evaluation
                .flight_loss(
                    launch.clone(),
                    KIND,
                    norm,
                    FlightObjective::Current,
                    config.position,
                )
                .into_scalar::<f32>();
            let shots = measure(examples, &evaluation, launch, norm)?;
            let correct = shots.iter().filter(|shot| shot.direction_correct).count();
            println!(
                "{mode} {step:4} loss {loss:.7} direction {correct}/{}",
                shots.len()
            );
            snapshots.push(json!({"step": step, "loss": loss, "shots": shots}));
        }
        if step == ENCODER_STEPS {
            break;
        }
        let launch = model.forward(&training).flight.unwrap();
        let objective = training.flight_loss(
            launch,
            KIND,
            norm,
            FlightObjective::Current,
            config.position,
        );
        ensure!(
            objective.clone().into_scalar::<f32>().is_finite(),
            "nonfinite encoder loss"
        );
        let gradients = GradientsParams::from_grads(objective.backward(), &model);
        model = optimizer.step(ENCODER_LR, model, gradients);
    }
    Ok(snapshots)
}

pub fn run(data: &Path, checkpoint: &Path, output: &Path, device: &Device) -> Result<()> {
    let config: Checkpoint = read_json(&checkpoint.join("model.json"))?;
    ensure!(
        matches!(config.flight, FlightKind::Drag),
        "expected a drag checkpoint"
    );
    let examples = select(&read_data(data)?, config.seed)?;
    let shots: Vec<_> = examples
        .iter()
        .map(|example| {
            let p = &example.path.as_ref().unwrap().0;
            json!({
                "id": example.id, "duration_s": example.input.duration_s,
                "detections": example.input.detections.len(), "truth_dx_m": court_dx(p),
            })
        })
        .collect();
    println!("selected shots: {}", serde_json::to_string(&shots)?);
    let direct = examples
        .iter()
        .map(|example| direct(example, &config, device))
        .collect::<Result<Vec<_>>>()?;
    let scratch = encoder(&examples, checkpoint, &config, device, false)?;
    let frozen = encoder(&examples, checkpoint, &config, device, true)?;
    write_json(
        output,
        &json!({
            "training_shots": shots,
            "camera": examples[0].input.camera,
            "normalization": config.normalization,
            "position_objective": config.position,
            "seed": config.seed,
            "direct_steps_per_start": DIRECT_STEPS,
            "encoder_learning_rate": ENCODER_LR,
            "reference_checkpoint": checkpoint,
            "direct": direct,
            "scratch": scratch,
            "frozen_start": frozen,
        }),
    )
}
