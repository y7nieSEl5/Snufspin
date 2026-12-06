use std::{collections::BTreeMap, path::Path};

use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    Checkpoint, Decoded, Mode,
    data::{Augment, Corruption, Detection, Example, ShotRecord, Split, prepare, read_data},
    evaluation_examples,
    geometry::{Vec3, sub},
    load,
    model::{Batch, FlightObjective, ShotModel},
    motion::{FlightKind, NODES, speed_from_nodes},
    predict_batch, vector_rmse, write_json,
};

const RENDERED_PAIR: [&str; 2] = [
    "groundstroke/far_to_close/in/trajectory_5925",
    "groundstroke/close_to_far/in/trajectory_6376",
];
const TIMESTAMP_MATCHED_PAIR: [&str; 2] = [
    "groundstroke/far_to_close/in/trajectory_7619",
    "groundstroke/close_to_far/in/trajectory_9935",
];

fn record<'a>(records: &'a [ShotRecord], id: &str, split: Split) -> Result<&'a ShotRecord> {
    records
        .iter()
        .find(|record| record.split == split && record.id == id && record.flight().is_some())
        .with_context(|| format!("missing {split:?} flight {id}"))
}

fn mean_pixel(example: &Example) -> [f32; 2] {
    let detections = &example.input.detections;
    let sum = detections.iter().fold([0.0, 0.0], |sum, d| {
        [sum[0] + d.pixel[0], sum[1] + d.pixel[1]]
    });
    sum.map(|v| v / detections.len() as f32)
}

#[derive(Clone, Copy)]
enum DetectionChange {
    Static([bool; 2]),
    Reversed,
}

fn changed(examples: &[Example], change: DetectionChange) -> Vec<Example> {
    let mut output = examples.to_vec();
    for example in &mut output {
        match change {
            DetectionChange::Static(keep) => {
                let mean = mean_pixel(example);
                let center = example.input.camera.principal_px;
                let pixel = std::array::from_fn(|i| if keep[i] { mean[i] } else { center[i] });
                for d in &mut example.input.detections {
                    d.pixel = pixel;
                }
            }
            DetectionChange::Reversed => {
                let pixels: Vec<_> = example
                    .input
                    .detections
                    .iter()
                    .rev()
                    .map(|d| d.pixel)
                    .collect();
                for (d, pixel) in example.input.detections.iter_mut().zip(pixels) {
                    d.pixel = pixel;
                }
            }
        }
    }
    output
}

fn predictions(
    examples: &[Example],
    model: &ShotModel,
    config: &Checkpoint,
    device: &Device,
    duration_feature: Option<f32>,
) -> Vec<Decoded> {
    examples
        .chunks(128)
        .flat_map(|chunk| {
            let mut batch = Batch::new(chunk, device);
            if let Some(duration) = duration_feature {
                batch.set_encoded_duration(duration);
            }
            predict_batch(model, chunk, config.flight, &config.normalization, batch)
        })
        .collect()
}

fn fixed_clock(examples: &[Example]) -> Vec<Example> {
    let end = examples
        .iter()
        .map(|example| example.input.duration_s)
        .fold(0.25, f32::min);
    let mut output = examples.to_vec();
    for example in &mut output {
        example.input.detections = (0..16)
            .map(|i| Detection {
                time_s: end * i as f32 / 15.0,
                pixel: example.input.camera.principal_px,
            })
            .collect();
    }
    output
}

#[derive(Serialize)]
struct Scores {
    launch_xyz_m: Vec3,
    launch_velocity_m_s: Vec3,
    displacement_m: Vec3,
    path_rmse_m: f32,
    velocity_rmse_m_s: f32,
    average_speed_kmh: f32,
    signed_speed_error_kmh: f32,
    direction_correct: bool,
}

fn score(
    example: &Example,
    truth: &[Vec3],
    truth_velocity: &[Vec3],
    prediction: &Decoded,
) -> Result<Scores> {
    let (start, end) = example.input.span().context("missing observed interval")?;
    let velocity = &prediction.velocities;
    let path = &prediction.positions;
    ensure!(
        path.iter().chain(velocity).flatten().all(|p| p.is_finite()),
        "nonfinite prediction"
    );
    let speed = speed_from_nodes(path, example.input.duration_s, start, end);
    let displacement = sub(path[NODES - 1], path[0]);
    let truth_dx = truth[NODES - 1][0] - truth[0][0];
    Ok(Scores {
        launch_xyz_m: path[0],
        launch_velocity_m_s: velocity[0],
        displacement_m: displacement,
        path_rmse_m: vector_rmse(path, truth),
        velocity_rmse_m_s: vector_rmse(velocity, truth_velocity),
        average_speed_kmh: speed,
        signed_speed_error_kmh: speed - example.speed().context("missing true speed")?,
        direction_correct: truth_dx * displacement[0] > 0.0,
    })
}

fn audit(
    examples: &[Example],
    baseline: (&ShotModel, &Checkpoint),
    candidate: (&ShotModel, &Checkpoint),
    device: &Device,
) -> Result<Vec<Value>> {
    use DetectionChange::{Reversed, Static};

    let mut runs = vec![
        (
            "baseline",
            predictions(examples, baseline.0, baseline.1, device, None),
        ),
        (
            "new",
            predictions(examples, candidate.0, candidate.1, device, None),
        ),
    ];
    for (label, change) in [
        ("mean_pixel", Static([true, true])),
        ("optical_center", Static([false, false])),
        ("mean_horizontal", Static([true, false])),
        ("mean_vertical", Static([false, true])),
        ("reversed_pixels", Reversed),
    ] {
        runs.push((
            label,
            predictions(
                &changed(examples, change),
                candidate.0,
                candidate.1,
                device,
                None,
            ),
        ));
    }
    let same_clock = fixed_clock(examples);
    for (label, feature) in [
        ("fixed_clock", None),
        ("fixed_clock_short_duration", Some(0.75)),
        ("fixed_clock_long_duration", Some(1.25)),
    ] {
        runs.push((
            label,
            predictions(&same_clock, candidate.0, candidate.1, device, feature),
        ));
    }

    examples
        .iter()
        .enumerate()
        .filter_map(|(i, example)| example.path.as_ref().map(|path| (i, example, path)))
        .map(|(i, example, (path, velocity))| {
            let results = runs
                .iter()
                .map(|(name, decoded)| Ok((*name, score(example, path, velocity, &decoded[i])?)))
                .collect::<Result<BTreeMap<_, _>>>()?;
            Ok(json!({
                "shot_id": example.id, "region": example.region,
                "duration_s": example.input.duration_s,
                "observed_span_s": example.input.span(),
                "detections": example.input.detections.len(),
                "mean_pixel": mean_pixel(example),
                "optical_center": example.input.camera.principal_px,
                "truth_launch_xyz_m": path[0],
                "truth_launch_velocity_m_s": velocity[0],
                "truth_displacement_m": sub(path[NODES-1], path[0]),
                "truth_speed_kmh": example.speed(),
                "predictions": results,
            }))
        })
        .collect()
}

pub fn run(
    data: &Path,
    baseline: &Path,
    checkpoint: &Path,
    output: &Path,
    device: &Device,
) -> Result<()> {
    let (old, old_config) = load(baseline, device)?;
    let (new, new_config) = load(checkpoint, device)?;
    ensure!(
        old_config.seed == new_config.seed
            && old_config.mode == Mode::Joint
            && new_config.mode == Mode::Joint
            && matches!(old_config.flight, FlightKind::Drag)
            && matches!(new_config.flight, FlightKind::Drag)
            && old_config.flight_objective == FlightObjective::Current
            && new_config.flight_objective == FlightObjective::StartDisplacement,
        "expected the matched baseline and endpoint-loss checkpoints"
    );
    let old = (&old, &old_config);
    let new = (&new, &new_config);
    let records = read_data(data)?;
    let augment = Augment::load()?;
    let clean = Corruption::Clean;
    let seed = old_config.seed;
    let selected: Vec<_> = records
        .iter()
        .filter(|r| r.split == Split::Validation)
        .collect();
    let (validation, attempted) = evaluation_examples(&selected, seed, clean, &augment);
    let rendered = RENDERED_PAIR
        .map(|id| record(&records, id, Split::Test))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let (rendered, _) = evaluation_examples(&rendered, seed, clean, &augment);
    let timestamp_matched = TIMESTAMP_MATCHED_PAIR
        .map(|id| -> Result<Example> {
            prepare(
                record(&records, id, Split::Train)?,
                1,
                true,
                seed,
                0,
                clean,
                false,
                &augment,
            )
            .context("timestamp-matched flight has no observations")
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        rendered.len() == 6,
        "expected all six previously rendered views"
    );
    ensure!(!validation.is_empty(), "validation split is empty");

    write_json(
        output,
        &json!({
            "baseline_checkpoint": baseline,
            "new_checkpoint": checkpoint,
            "validation_attempted": attempted,
            "validation": audit(&validation, old, new, device)?,
            "previously_rendered_pair": audit(&rendered, old, new, device)?,
            "timestamp_matched_training_pair": audit(&timestamp_matched, old, new, device)?,
        }),
    )
}
