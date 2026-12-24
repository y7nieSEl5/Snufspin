//! Frozen trajectory features and optional lightweight spin classification.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

use crate::{
    Device, Mode,
    data::{Detection, Example, ShotInput},
    load, ray_inference,
};

#[derive(Serialize)]
pub struct Features {
    pub incoming: Vec<f32>,
    pub rebound: Option<Vec<f32>>,
    pub velocities: Option<Vec<f32>>,
    pub speed_supported: bool,
}

/// Camera-normalized image positions on a time grid plus the true interval.
/// Interpolation only describes measured support; no boundary extrapolation.
pub fn image_arc(points: &[&Detection], input: &ShotInput, knots: usize) -> Vec<f32> {
    let first = points[0].time_s;
    let span = points.last().unwrap().time_s - first;
    let mut features = vec![span];
    for i in 0..knots {
        let t = first + span * i as f32 / (knots - 1) as f32;
        let right = points
            .partition_point(|d| d.time_s < t)
            .min(points.len() - 1);
        let (a, b) = (points[right.saturating_sub(1)], points[right]);
        let u = if a.time_s == b.time_s {
            0.
        } else {
            ((t - a.time_s) / (b.time_s - a.time_s)).clamp(0., 1.)
        };
        for axis in 0..2 {
            features.push(
                (a.pixel[axis] + u * (b.pixel[axis] - a.pixel[axis])
                    - input.camera.principal_px[axis])
                    / input.camera.focal_px[axis],
            );
        }
    }
    features
}

#[derive(Deserialize)]
struct Row {
    id: String,
    input: ShotInput,
}

pub fn export(
    checkpoint: &Path,
    inputs: &Path,
    output: &Path,
    batch_size: usize,
    device: &Device,
) -> Result<()> {
    ensure!(batch_size > 0, "batch size must be positive");
    let (model, cfg) = load(checkpoint, device)?;
    ensure!(
        cfg.mode == Mode::Joint,
        "spin classification requires a joint checkpoint"
    );
    let settings = cfg
        .ray_spline
        .context("spin classification requires a ray spline")?;
    let mut lines = BufReader::new(File::open(inputs)?).lines();
    let mut writer = BufWriter::new(File::create(output)?);
    loop {
        let rows = lines
            .by_ref()
            .take(batch_size)
            .map(|line| -> Result<Row> {
                let row: Row = serde_json::from_str(&line?)?;
                row.input
                    .validate_observations()
                    .with_context(|| row.id.clone())?;
                Ok(row)
            })
            .collect::<Result<Vec<_>>>()?;
        if rows.is_empty() {
            break;
        }
        let (ids, examples): (Vec<_>, Vec<_>) = rows
            .into_iter()
            .map(|r| (r.id, Example::observations(r.input)))
            .unzip();
        let outputs = ray_inference::predict(
            &model,
            &examples,
            &cfg.normalization,
            settings,
            device,
            false,
        );
        for ((id, ex), out) in ids.iter().zip(&examples).zip(outputs) {
            serde_json::to_writer(
                &mut writer,
                &json!({"id":id, "features":out.spin_features(&ex.input, settings)}),
            )?;
            writeln!(writer)?;
        }
    }
    writer.flush()?;
    Ok(())
}

#[derive(Deserialize)]
struct Head {
    mean: Vec<f64>,
    scale: Vec<f64>,
    weights: Vec<Vec<f64>>,
    bias: Vec<f64>,
}

impl Head {
    fn probabilities(&self, x: &[f32], classes: usize) -> Result<Vec<f64>> {
        ensure!(
            x.len() == self.mean.len()
                && x.len() == self.scale.len()
                && self.weights.len() == classes
                && self.bias.len() == classes
                && self.scale.iter().all(|s| *s > 0.)
                && self.weights.iter().all(|w| w.len() == x.len()),
            "incompatible spin classifier weights"
        );
        let logits: Vec<_> = self
            .weights
            .iter()
            .zip(&self.bias)
            .map(|(w, b)| {
                b + (0..x.len())
                    .map(|i| w[i] * (f64::from(x[i]) - self.mean[i]) / self.scale[i])
                    .sum::<f64>()
            })
            .collect();
        let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp: Vec<_> = logits.iter().map(|l| (l - maximum).exp()).collect();
        let sum: f64 = exp.iter().sum();
        ensure!(
            sum.is_finite() && sum > 0.,
            "nonfinite spin classifier score"
        );
        Ok(exp.into_iter().map(|e| e / sum).collect())
    }
}

#[derive(Deserialize)]
pub struct Classifier {
    version: u32,
    classes: Vec<String>,
    incoming: Head,
    both: Head,
    fitted: Head,
    preferred: String,
}
impl Classifier {
    pub fn predict(&self, features: Option<Features>) -> Result<Value> {
        ensure!(
            self.version == 1
                && self.classes.len() >= 2
                && matches!(self.preferred.as_str(), "incoming" | "both" | "fitted"),
            "unsupported spin classifier"
        );
        let Some(f) = features else {
            return Ok(json!({"source":"unresolved","category":null}));
        };
        let mut x = f.incoming;
        let (mut head, mut source) = (&self.incoming, "incoming");
        if self.preferred != "incoming"
            && let Some(post) = f.rebound
        {
            x.extend(post);
            (head, source) = (&self.both, "both");
            if self.preferred == "fitted"
                && let Some(v) = f.velocities
            {
                x.extend(v);
                (head, source) = (&self.fitted, "fitted");
            }
        }
        let probs = head.probabilities(&x, self.classes.len())?;
        let best = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        Ok(
            json!({"source":source,"category":self.classes[best],"classes":self.classes,"probabilities":probs}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unavailable_rebound_reuses_incoming_distribution() {
        let head = |dimensions, bias: [f64; 3]| Head {
            mean: vec![0.; dimensions],
            scale: vec![1.; dimensions],
            weights: vec![vec![0.; dimensions]; 3],
            bias: bias.to_vec(),
        };
        let mut classifier = Classifier {
            version: 1,
            classes: ["backspin", "flat", "topspin"].map(String::from).to_vec(),
            incoming: head(1, [1., 0., 0.]),
            both: head(2, [0., 1., 0.]),
            fitted: head(3, [0., 0., 1.]),
            preferred: "incoming".to_owned(),
        };
        let features = |rebound: bool, velocity: bool| {
            Some(Features {
                incoming: vec![0.],
                rebound: rebound.then(|| vec![0.]),
                velocities: velocity.then(|| vec![0.]),
                speed_supported: false,
            })
        };
        let base = classifier.predict(features(false, false)).unwrap();
        classifier.preferred = "fitted".to_owned();
        assert_eq!(base, classifier.predict(features(false, false)).unwrap());
        assert_eq!(
            classifier.predict(features(true, false)).unwrap()["source"],
            "both"
        );
        assert_eq!(
            classifier.predict(features(true, true)).unwrap()["source"],
            "fitted"
        );
        assert!(classifier.predict(None).unwrap()["category"].is_null());
    }
}
