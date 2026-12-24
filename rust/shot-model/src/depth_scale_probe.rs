use anyhow::{Result, ensure};
use burn::{prelude::*, tensor::activation::sigmoid};
use serde_json::{Value, json};

use crate::{
    Checkpoint,
    data::Example,
    model::{Batch, RayPrediction},
    motion::{tensor, values},
};

pub const LAST_UPDATE: usize = 5;

pub struct Snapshot {
    pub joint_update: usize,
    pub examples: Vec<Example>,
    pub shape: [usize; 2],
    pub depth_m: Vec<f32>,
    pub confidence_logit: Vec<f32>,
}

pub fn capture(joint_update: usize, examples: &[Example], ray: RayPrediction) -> Snapshot {
    Snapshot {
        joint_update,
        examples: examples.to_vec(),
        shape: ray.depth_m.dims(),
        depth_m: values(ray.depth_m),
        confidence_logit: values(ray.confidence_logit),
    }
}

fn mean(depths: &[f32]) -> f64 {
    depths.iter().copied().map(f64::from).sum::<f64>() / depths.len() as f64
}

fn scale_changes(depths: &mut [f32], factor: f64) {
    let offset = mean(depths);
    for depth in depths {
        *depth = (offset + factor * (f64::from(*depth) - offset)) as f32;
    }
}

fn same_direction(estimated: f32, truth: f32) -> Option<bool> {
    (truth != 0.).then(|| estimated * truth > 0.)
}

pub fn evaluate(snapshots: &[Snapshot], config: &Checkpoint, device: &Device) -> Result<Value> {
    let settings = config.ray_spline.unwrap();
    let mut rows = Vec::new();
    for snapshot in snapshots {
        let examples = &snapshot.examples;
        let [_, tokens] = snapshot.shape;
        let batch = Batch::with_ray_inputs(examples, config.flight, config.ray_inputs, device);
        let confidence = sigmoid(tensor(
            snapshot.confidence_logit.clone(),
            snapshot.shape,
            device,
        ));
        let (valid, true_displacement) = batch.curve_targets();
        let valid = values(valid);
        let true_displacement = values(true_displacement);

        let mut cases = Vec::new();
        for factor in [0.9, 1., 1.1] {
            let mut depths = snapshot.depth_m.clone();
            for (i, example) in examples.iter().enumerate() {
                let row = &mut depths[i * tokens..i * tokens + example.input.detections.len()];
                if factor != 1. && !row.is_empty() {
                    scale_changes(row, factor);
                }
                ensure!(
                    row.iter().all(|d| d.is_finite() && *d > 0.),
                    "scaled depth was nonpositive or nonfinite for shot {} at update {}",
                    example.id,
                    snapshot.joint_update
                );
            }
            let terms = batch.probe_curve_terms(
                tensor(depths, snapshot.shape, device),
                confidence.clone(),
                &config.normalization,
                settings,
                config.position,
                config.acceleration_loss_weight,
            );
            cases.push((
                factor,
                values(terms.position_loss),
                values(terms.displacement_loss),
                values(terms.speed_loss),
                values(terms.displacement),
                terms.acceleration_loss.map(values),
            ));
        }
        for (i, example) in examples.iter().enumerate().filter(|(i, _)| valid[*i] > 0.) {
            let depth = &snapshot.depth_m[i * tokens..i * tokens + example.input.detections.len()];
            let true_court_dx = true_displacement[3 * i];
            let predicted_court_dx = cases[1].4[3 * i];
            let radial_direction = example.ray_truth.as_ref().and_then(|truth| {
                let clean = truth.clean.as_ref()?;
                let first = clean.iter().position(|&keep| keep)?;
                let last = clean.iter().rposition(|&keep| keep)?;
                if first == last {
                    return None;
                }
                let true_change =
                    truth.depth(&example.input, last)? - truth.depth(&example.input, first)?;
                same_direction(depth[last] - depth[first], true_change)
            });
            let losses = cases
                .iter()
                .map(|(factor, position, displacement, speed, _, acceleration)| {
                    ensure!(
                        position[i].is_finite()
                            && displacement[i].is_finite()
                            && speed[i].is_finite(),
                        "nonfinite flight loss on {}",
                        example.id
                    );
                    let mut row = json!({
                        "depth_change_scale":factor,
                        "position":position[i],
                        "displacement":displacement[i],
                        "speed":speed[i],
                    });
                    if let Some(acceleration) = acceleration {
                        ensure!(acceleration[i].is_finite(), "nonfinite acceleration loss");
                        row["vertical_acceleration"] = json!(acceleration[i]);
                    }
                    Ok(row)
                })
                .collect::<Result<Vec<_>>>()?;
            rows.push(json!({
                "joint_update":snapshot.joint_update,"id":example.id,"camera_region":example.region,
                "wrong_track":example.wrong_track,"removed_detections":example.missing_count,
                "predicted_mean_depth_m":mean(depth),
                "radial_direction_correct":radial_direction,
                "court_x_direction_correct":same_direction(predicted_court_dx, true_court_dx),
                "losses":losses,
            }));
        }
    }
    Ok(json!({
        "checkpoint_steps":config.steps,
        "depth_motion_loss":config.depth_motion_loss,
        "position_objective":config.position,
        "acceleration_loss_weight":config.acceleration_loss_weight,
        "views":rows,
    }))
}

#[cfg(test)]
mod tests {
    use super::{mean, scale_changes};

    #[test]
    fn scaling_keeps_the_view_mean_and_scales_the_centered_depths() {
        let mut depths = [30., 24., 18.];
        scale_changes(&mut depths, 0.9);
        assert_eq!(depths, [29.4, 24., 18.6]);
        assert_eq!(mean(&depths), 24.);
    }
}
