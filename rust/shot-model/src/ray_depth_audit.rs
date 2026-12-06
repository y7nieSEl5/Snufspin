use std::{collections::HashSet, path::Path};

use anyhow::{Context, Result, ensure};
use burn::{prelude::*, tensor::activation::sigmoid};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    data::{Augment, Corruption, Example, Split, read_data},
    evaluation_examples,
    geometry::{norm, sub},
    load,
    model::{Batch, ShotModel},
    motion::{FlightKind, tensor, values},
    ray_inference::{court_curves, speed},
    ray_spline::{FitGrid, Settings},
    write_json,
};

const CASES: [&str; 4] = ["predicted", "true_mean", "true_changes", "true_depth"];

fn mean(depths: &[f32]) -> f64 {
    depths.iter().copied().map(f64::from).sum::<f64>() / depths.len() as f64
}

fn substitute(predicted: &[f32], truth: &[f32]) -> [Vec<f32>; 3] {
    let offset = mean(truth) - mean(predicted);
    [
        predicted
            .iter()
            .map(|&d| (f64::from(d) + offset) as f32)
            .collect(),
        truth
            .iter()
            .map(|&d| (f64::from(d) - offset) as f32)
            .collect(),
        truth.to_vec(),
    ]
}

#[derive(Serialize)]
struct Score {
    path_rmse_m: f32,
    signed_speed_error_kmh: f32,
    nonpositive_depths: usize,
}

fn audit_batch(
    model: &ShotModel,
    examples: &[Example],
    settings: Settings,
    device: &Device,
) -> Result<Vec<Value>> {
    let batch = Batch::with_ray_inputs(examples, FlightKind::RaySpline, model.ray_inputs(), device);
    let prediction = model
        .forward(&batch)
        .ray
        .context("ray-spline head missing")?;
    let confidence = sigmoid(prediction.confidence_logit);
    let [count, tokens] = confidence.dims();
    let weights = values(confidence.clone());
    let depths = values(prediction.depth_m.clone());
    let spans: Vec<_> = examples.iter().map(|ex| ex.input.span()).collect();
    let grid = FitGrid::new(examples, &spans, tokens, device);
    let mut alternatives: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; count * tokens]);
    let mut truths = vec![None; count];
    for (i, ex) in examples.iter().enumerate() {
        let real = i * tokens..i * tokens + ex.input.detections.len();
        let Some(truth) = &ex.ray_truth else { continue };
        if truth.clean.is_none() {
            continue;
        }
        let depth: Vec<_> = (0..real.len())
            .map(|j| {
                truth
                    .depth(&ex.input, j)
                    .context("clean AD audit found a replaced detection")
            })
            .collect::<Result<_>>()?;
        ensure!(
            depth
                .iter()
                .chain(&depths[real.clone()])
                .all(|d| d.is_finite()),
            "nonfinite input depth on shot {}",
            ex.id
        );
        for (alternative, replacement) in alternatives
            .iter_mut()
            .zip(substitute(&depths[real.clone()], &depth))
        {
            alternative[real.clone()].copy_from_slice(&replacement);
        }
        truths[i] = Some(depth);
    }
    let fit = |depth| {
        let controls = grid.solve(
            batch.ray_candidates(depth),
            confidence.clone(),
            settings.jerk,
        ) + batch.camera_origins();
        court_curves(examples, &spans, controls)
    };
    let curves = [
        fit(prediction.depth_m),
        fit(tensor(alternatives[0].clone(), [count, tokens], device)),
        fit(tensor(alternatives[1].clone(), [count, tokens], device)),
        fit(tensor(alternatives[2].clone(), [count, tokens], device)),
    ];
    let mut views = Vec::new();
    for (i, (ex, depth)) in examples.iter().zip(truths).enumerate() {
        let Some(depth) = depth else { continue };
        let truth = ex.ray_truth.as_ref().unwrap();
        let (start, end) = spans[i].context("AD view needs at least two observed timestamps")?;
        let (times, positions): (Vec<_>, Vec<_>) = truth
            .frames
            .iter()
            .zip(&truth.positions)
            .filter(|(frame, _)| (start..=end).contains(&frame.time_s))
            .map(|(frame, &p)| (frame.time_s, p))
            .unzip();
        ensure!(
            times.len() >= 2,
            "AD view needs at least two scored timestamps"
        );
        let elapsed = times[times.len() - 1] - times[0];
        let reference_speed = speed(&positions, elapsed);
        let real = i * tokens..i * tokens + depth.len();
        let depth_cases = [
            &depths[real.clone()],
            &alternatives[0][real.clone()],
            &alternatives[1][real.clone()],
            &alternatives[2][real.clone()],
        ];
        let scores: std::collections::BTreeMap<_, _> = CASES
            .into_iter()
            .zip(curves.iter())
            .zip(depth_cases)
            .map(|((label, fits), depths)| {
                let curve =
                    fits[i].with_context(|| format!("unresolved {label} fit on shot {}", ex.id))?;
                let path: Vec<_> = times.iter().map(|&t| curve.at(t).0).collect();
                let path_rmse_m = (path
                    .iter()
                    .zip(&positions)
                    .map(|(&estimate, &p)| norm(sub(estimate, p)).powi(2))
                    .sum::<f32>()
                    / path.len() as f32)
                    .sqrt();
                let signed_speed_error_kmh = speed(&path, elapsed) - reference_speed;
                ensure!(
                    path_rmse_m.is_finite() && signed_speed_error_kmh.is_finite(),
                    "nonfinite {label} scores on shot {}",
                    ex.id
                );
                Ok((
                    label,
                    Score {
                        path_rmse_m,
                        signed_speed_error_kmh,
                        nonpositive_depths: depths.iter().filter(|&&d| d <= 0.).count(),
                    },
                ))
            })
            .collect::<Result<_>>()?;
        views.push(json!({
            "id":ex.id,
            "camera_region":ex.region,
            "stroke":ex.stroke.map(|k| crate::data::STROKES[k]),
            "reference_speed_kmh":reference_speed,
            "score_times_s":times,
            "detection_times_s":ex.input.detections.iter().map(|d| d.time_s).collect::<Vec<_>>(),
            "predicted_depth_m":depths[real.clone()],
            "true_ray_depth_m":depth,
            "confidence":weights[real],
            "scores":scores,
        }));
    }
    Ok(views)
}

pub fn run(data: &Path, checkpoint: &Path, output: &Path, device: &Device) -> Result<()> {
    let (model, config) = load(checkpoint, device)?;
    ensure!(
        config.batch_size > 0,
        "checkpoint must specify a positive batch size"
    );
    let settings = config
        .ray_spline
        .context("audit-ray-depth requires a ray-spline checkpoint")?;
    let records = read_data(data)?;
    let selected: Vec<_> = records
        .iter()
        .filter(|r| r.split == Split::Validation)
        .collect();
    let (examples, attempted) =
        evaluation_examples(&selected, config.seed, Corruption::Clean, &Augment::load()?);
    let mut views = Vec::new();
    // Use the saved validation pilot's batch size to reproduce its raw predictions.
    for chunk in examples.chunks(config.batch_size) {
        views.extend(audit_batch(&model, chunk, settings, device)?);
    }
    ensure!(
        !views.is_empty(),
        "no clean AD validation flights with depth labels"
    );
    let shots: HashSet<_> = views.iter().map(|v| v["id"].as_str().unwrap()).collect();
    write_json(
        output,
        &json!({
            "split":Split::Validation,"corruption":Corruption::Clean,"settings":settings,
            "checkpoint_steps":config.steps,"seed":config.seed,
            "attempted_views":attempted.into_iter().sum::<usize>(),
            "scored_shots":shots.len(),"scored_views":views.len(),"views":views
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::substitute;

    #[test]
    fn substitutions_exchange_only_the_mean_or_the_centered_depth() {
        assert_eq!(
            substitute(&[34., 24.], &[30., 20.]),
            [vec![30., 20.], vec![34., 24.], vec![30., 20.]]
        );
        assert_eq!(
            substitute(&[30., 29.], &[30., 20.]),
            [vec![25.5, 24.5], vec![34.5, 24.5], vec![30., 20.]]
        );
    }
}
