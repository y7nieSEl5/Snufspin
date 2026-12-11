//! Sparse, camera-calibrated shot tagging. Only timestamps, pixels and camera
//! parameters enter the feature extractor. Labels are consumed by loss alone.
use anyhow::{Context, Result, ensure};
use burn::{
    nn::{
        Linear, LinearConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    optim::GradientsParams,
    prelude::*,
    tensor::activation::{gelu, log_softmax, softplus},
};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

mod decode;
pub mod infer;

use crate::{
    adamw,
    data::Detection,
    geometry::{Camera, add, norm, scale, sub},
    model::huber,
    motion::tensor,
    ray_features, write_json,
};

const WIDTH: usize = ray_features::COUPLED_WIDTH + 9;
const HIDDEN: usize = 160;
const WINDOW: f32 = 12.;
const OFFSET_UNIT: f32 = 0.05;
const PHASES: [&str; 5] = [
    "dead",
    "incoming_to_far",
    "rebound_to_far",
    "incoming_to_near",
    "rebound_to_near",
];

#[derive(clap::Args)]
pub struct TrainArgs {
    /// Directory with train.jsonl and validation.jsonl from generate-rallies.
    dataset: PathBuf,
    output: PathBuf,
    #[arg(long, default_value_t = 8)]
    epochs: usize,
    #[arg(long, default_value_t = 32)]
    batch_size: usize,
    #[arg(long, default_value_t = 731)]
    seed: u64,
}

#[derive(Deserialize)]
struct Sample {
    #[serde(flatten)]
    detection: Detection,
    clean: bool,
    phase: String,
    onset_offset_s: Option<f32>,
}

#[derive(Deserialize)]
struct Rally {
    camera: Camera,
    samples: Vec<Sample>,
}

fn features(camera: &Camera, detections: &[Detection]) -> Result<Vec<[f32; WIDTH]>> {
    camera.validate()?;
    ensure!(
        detections
            .iter()
            .all(|d| d.time_s.is_finite() && camera.contains(d.pixel))
            && detections.windows(2).all(|w| w[1].time_s > w[0].time_s),
        "invalid rally detections"
    );
    let rays: Vec<_> = detections.iter().map(|d| camera.ray(d.pixel)).collect();
    Ok((0..detections.len())
        .map(|i| {
            let mut row = [0.; WIDTH];
            let n = ray_features::COUPLED_WIDTH;
            row[..n].copy_from_slice(&ray_features::coupled_token(detections, &rays, camera, i));
            for (j, other) in [i.checked_sub(1), Some(i + 1)].into_iter().enumerate() {
                if let Some(k) = other.filter(|&k| k < rays.len()) {
                    let dt = (detections[k].time_s - detections[i].time_s).abs();
                    let angle = 2. * (0.5 * norm(sub(rays[i], rays[k]))).min(1.).asin();
                    row[n + j] = (dt / 0.05).ln_1p();
                    row[n + 2 + j] = (angle * 100.).ln_1p();
                }
            }
            row[n + 4..n + 7].copy_from_slice(&rays[i]);
            if let Some(distance) = camera.ground_distance(rays[i]) {
                let ground = add(camera.position_m, scale(rays[i], distance));
                row[n + 7] = (ground[0] / 23.77).clamp(-4., 4.);
                row[n + 8] = (ground[1] / 10.97).clamp(-4., 4.);
            }
            row
        })
        .collect())
}

#[derive(Clone)]
struct Token {
    input: [f32; WIDTH],
    clean: bool,
    phase: usize,
    offset: Option<f32>,
}

fn read_split(path: &Path) -> Result<Vec<Vec<Token>>> {
    let mut clips = Vec::new();
    for (index, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let rally: Rally = serde_json::from_str(&line?)
            .with_context(|| format!("{} row {}", path.display(), index + 1))?;
        let ds: Vec<_> = rally.samples.iter().map(|s| s.detection.clone()).collect();
        let inputs = features(&rally.camera, &ds)?;
        let mut start = 0;
        while start < ds.len() {
            let end = ds.partition_point(|d| d.time_s < ds[start].time_s + WINDOW);
            let mut tokens = Vec::new();
            for (s, input) in rally.samples[start..end].iter().zip(&inputs[start..end]) {
                let phase = PHASES
                    .iter()
                    .position(|&p| s.phase == p)
                    .context("unknown phase")?;
                ensure!(
                    s.onset_offset_s
                        .is_none_or(|dt| s.clean && phase != 0 && dt.is_finite() && dt >= 0.),
                    "invalid onset label"
                );
                tokens.push(Token {
                    input: *input,
                    clean: s.clean,
                    phase,
                    offset: s.onset_offset_s,
                });
            }
            clips.push(tokens);
            start = end;
        }
    }
    ensure!(
        !clips.is_empty(),
        "no observed rallies in {}",
        path.display()
    );
    clips.sort_by_key(Vec::len);
    Ok(clips)
}

#[derive(Module, Debug)]
struct Tagger {
    project: Linear,
    temporal: Vec<Linear>,
    encoder: TransformerEncoder,
    clean: Linear,
    phase: Linear,
    onset: Linear,
}

impl Tagger {
    fn new(dev: &Device) -> Self {
        Self {
            project: LinearConfig::new(WIDTH, HIDDEN).init(dev),
            temporal: (0..2)
                .map(|_| LinearConfig::new(3 * HIDDEN, HIDDEN).init(dev))
                .collect(),
            encoder: TransformerEncoderConfig::new(HIDDEN, 2 * HIDDEN, 4, 4)
                .with_dropout(0.1)
                .init(dev),
            clean: LinearConfig::new(HIDDEN, 1).init(dev),
            phase: LinearConfig::new(HIDDEN, 5).init(dev),
            onset: LinearConfig::new(HIDDEN, 2).init(dev),
        }
    }

    fn forward(&self, x: Tensor<3>, padding: Tensor<2, Bool>) -> Tensor<3> {
        let [batch, len, _] = x.dims();
        let valid = padding.clone().bool_not().float().reshape([batch, len, 1]);
        let mut hidden = self.project.forward(x) * valid.clone();
        // A three-tap, noncausal dilated convolution written as shifted linear
        // projections. Mask after each residual so padding cannot leak back in.
        for (layer, dilation) in self.temporal.iter().zip([1, 3]) {
            let zeros = Tensor::zeros([batch, dilation, HIDDEN], &hidden.device());
            let padded = Tensor::cat(vec![zeros.clone(), hidden.clone(), zeros], 1);
            let taps = Tensor::cat(
                vec![
                    padded.clone().narrow(1, 0, len),
                    hidden.clone(),
                    padded.narrow(1, 2 * dilation, len),
                ],
                2,
            );
            hidden = (hidden + gelu(layer.forward(taps))) * valid.clone();
        }
        let y = self
            .encoder
            .forward(TransformerEncoderInput::new(hidden).mask_pad(padding));
        Tensor::cat(
            vec![
                self.clean.forward(y.clone()),
                self.phase.forward(y.clone()),
                self.onset.forward(y),
            ],
            2,
        )
    }

    fn loss(&self, clips: &[&[Token]], dev: &Device) -> Tensor<1> {
        let b = clips.len();
        let n = clips.iter().map(|v| v.len()).max().unwrap();
        let mut x = vec![0.; b * n * WIDTH];
        let mut mask = vec![true; b * n];
        let mut good = vec![0.; b * n];
        let mut phases = vec![0.; b * n * 5];
        let mut onset = vec![0.; b * n];
        let mut offsets = vec![0.; b * n];
        for (i, clip) in clips.iter().enumerate() {
            for (j, t) in clip.iter().enumerate() {
                let k = i * n + j;
                x[k * WIDTH..(k + 1) * WIDTH].copy_from_slice(&t.input);
                mask[k] = false;
                good[k] = f32::from(t.clean);
                if t.clean {
                    phases[k * 5 + t.phase] = 1.;
                }
                if let Some(dt) = t.offset {
                    onset[k] = 1.;
                    offsets[k] = dt / OFFSET_UNIT;
                }
            }
        }
        let mask: Tensor<2, Bool> = Tensor::from_data(TensorData::new(mask, [b, n]), dev);
        let valid = mask.clone().bool_not().float();
        let pred = self.forward(tensor(x, [b, n, WIDTH], dev), mask);
        let field = |j| pred.clone().narrow(2, j, 1).reshape([b, n]);
        let clean = tensor(good, [b, n], dev);
        let onset = tensor(onset, [b, n], dev);
        let mean = |loss: Tensor<2>, mask: Tensor<2>| {
            (loss * mask.clone()).sum() / mask.sum().clamp_min(1.)
        };
        let binary = |logits: Tensor<2>, labels: Tensor<2>, pos_weight: f32| {
            let weights = valid.clone() + labels.clone() * (pos_weight - 1.);
            mean(softplus(logits.clone(), 1.) - logits * labels, weights)
        };
        let cleanliness = binary(-field(0), valid.clone() - clean.clone(), 5.);
        let phase =
            -(log_softmax(pred.clone().narrow(2, 1, 5), 2) * tensor(phases, [b, n, 5], dev)).sum()
                / clean.sum().clamp_min(1.);
        let hits = binary(field(6), onset.clone(), 12.);
        let timing = mean(
            huber(softplus(field(7), 1.) - tensor(offsets, [b, n], dev)),
            onset,
        );
        cleanliness + phase + hits + timing * 0.35
    }
}

pub fn train(args: TrainArgs, device: &Device) -> Result<()> {
    ensure!(
        args.epochs > 0 && args.batch_size > 0,
        "require positive epochs and batch size"
    );
    let train = read_split(&args.dataset.join("train.jsonl"))?;
    let validation = read_split(&args.dataset.join("validation.jsonl"))?;
    fs::create_dir(&args.output).context("use a fresh checkpoint directory")?;
    let dev = device.clone().autodiff();
    dev.seed(args.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut model = Tagger::new(&dev).train();
    let mut optimizer = adamw();
    let mut best = f32::INFINITY;
    let mut order: Vec<_> = train.iter().map(Vec::as_slice).collect();
    let eval: Vec<_> = validation.iter().map(Vec::as_slice).collect();
    println!(
        "training {} windows, validation {}",
        order.len(),
        eval.len()
    );
    for epoch in 0..args.epochs {
        let start = Instant::now();
        for group in order.chunks_mut(args.batch_size * 3) {
            group.shuffle(&mut rng);
        }
        let mut batches: Vec<_> = order.chunks(args.batch_size).collect();
        batches.shuffle(&mut rng);
        let mut total = 0.;
        for (step, batch) in batches.iter().enumerate() {
            let loss = model.loss(batch, &dev);
            let value = loss.clone().into_scalar::<f32>();
            ensure!(value.is_finite(), "nonfinite training loss");
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let rate = 0.0003 * (1. - 0.85 * epoch as f64 / args.epochs as f64);
            model = optimizer.step(rate, model, gradients);
            total += value;
            if step % 100 == 0 {
                println!("epoch {} step {step} loss {value:.4}", epoch + 1);
            }
        }
        let snapshot = model.valid();
        let val = eval
            .chunks(args.batch_size)
            .map(|batch| snapshot.loss(batch, device).into_scalar::<f32>() * batch.len() as f32)
            .sum::<f32>()
            / eval.len() as f32;
        ensure!(val.is_finite(), "nonfinite validation loss");
        println!(
            "epoch {} train {:.5} validation {val:.5} seconds {:.2}",
            epoch + 1,
            total / batches.len() as f32,
            start.elapsed().as_secs_f64()
        );
        if val < best {
            best = val;
            snapshot
                .save_file(args.output.join("weights.bpk"))
                .map_err(|e| anyhow::anyhow!("save tagger: {e:?}"))?;
            write_json(
                &args.output.join("tagger.json"),
                &serde_json::json!({"epoch":epoch+1,"validation_loss":val,"seed":args.seed,"schema_version":1}),
            )?;
        }
    }
    Ok(())
}
