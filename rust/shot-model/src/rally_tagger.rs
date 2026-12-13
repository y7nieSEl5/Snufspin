//! Sparse shot tagging with optional pooled player context. Labels are consumed by loss alone.
use anyhow::{Context, Result, ensure};
use burn::{
    nn::{
        Linear, LinearConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    optim::GradientsParams,
    prelude::*,
    tensor::activation::{gelu, log_softmax, softmax, softplus},
};
use rand::{
    SeedableRng,
    seq::{IndexedRandom, SliceRandom},
};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

mod decode;
pub mod frames;
pub mod infer;
pub(crate) mod players;
use players::Observation;

use crate::{
    adamw,
    data::Detection,
    geometry::{Camera, add, norm, scale, sub},
    model::huber,
    motion::tensor,
    ray_features, write_json,
};

const BALL_WIDTH: usize = ray_features::COUPLED_WIDTH + 9;
const WIDTH: usize = BALL_WIDTH + 2 * players::SIDE_WIDTH + 2;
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
    #[arg(long, default_value_t = 20)]
    epochs: usize,
    #[arg(long, default_value_t = 32)]
    batch_size: usize,
    #[arg(long, default_value_t = 731)]
    seed: u64,
    /// Train a schema-3 checkpoint using per-sample pooled player summaries.
    #[arg(long)]
    player_context: bool,
    /// Relative weight of the clean onset offset regression loss.
    #[arg(long, default_value_t = 0.35)]
    timing_weight: f32,
    /// Directory of reviewed train.jsonl and validation.jsonl with verified onsets.
    #[arg(long, requires = "init", conflicts_with = "player_context")]
    real: Option<PathBuf>,
    #[arg(long, requires = "real")]
    init: Option<PathBuf>,
    #[arg(long, requires = "real")]
    steps_per_epoch: Option<usize>,
    /// Allow negative-only validation and keep the final epoch.
    #[arg(long, requires = "real")]
    fixed_epochs: bool,
}

#[derive(Deserialize)]
struct Sample {
    #[serde(flatten)]
    observation: Observation,
    clean: bool,
    phase: String,
    onset_offset_s: Option<f32>,
}

#[derive(Deserialize)]
struct Rally {
    camera: Camera,
    samples: Vec<Sample>,
}

struct Inputs {
    detections: Vec<Detection>,
    rows: Vec<[f32; WIDTH]>,
}

fn features<'a>(
    camera: &Camera,
    samples: impl Iterator<Item = &'a Observation> + Clone,
) -> Result<Inputs> {
    let detections: Vec<_> = samples.clone().map(|s| s.detection.clone()).collect();
    camera.validate()?;
    ensure!(
        detections
            .iter()
            .all(|d| d.time_s.is_finite() && camera.contains(d.pixel))
            && detections.windows(2).all(|w| w[1].time_s > w[0].time_s),
        "invalid rally detections"
    );
    let rays: Vec<_> = detections.iter().map(|d| camera.ray(d.pixel)).collect();
    let rows: Vec<_> = samples
        .enumerate()
        .map(|(i, sample)| {
            let mut row = [0.; WIDTH];
            let n = ray_features::COUPLED_WIDTH;
            row[..n].copy_from_slice(&ray_features::coupled_token(&detections, &rays, camera, i));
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
            sample.append(&mut row, camera, rays[i][2]);
            row
        })
        .collect();
    ensure!(
        rows.iter()
            .all(|r| r[BALL_WIDTH..].iter().all(|x| x.is_finite())),
        "nonfinite player context"
    );
    Ok(Inputs { detections, rows })
}

#[derive(Clone)]
struct Token {
    time_s: f32,
    supervised: bool,
    auxiliary: bool,
    input: [f32; WIDTH],
    clean: bool,
    phase: usize,
    offset: Option<f32>,
}

type Crop = Vec<Token>;
type Timeline = Vec<Crop>;

fn read_split(path: &Path, player_context: bool) -> Result<Vec<Timeline>> {
    let mut clips = Vec::new();
    for (index, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let rally: Rally = serde_json::from_str(&line?)
            .with_context(|| format!("{} row {}", path.display(), index + 1))?;
        ensure!(
            !player_context || rally.samples.iter().all(|s| s.observation.has_players()),
            "{} row {} lacks pooled players for --player-context",
            path.display(),
            index + 1
        );
        let Inputs {
            detections: ds,
            rows: inputs,
        } = features(&rally.camera, rally.samples.iter().map(|s| &s.observation))?;
        let mut crops = Vec::new();
        for (context, interior) in infer::windows(&ds) {
            let mut tokens = Vec::with_capacity(context.len());
            for i in context {
                let s = &rally.samples[i];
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
                    input: inputs[i],
                    time_s: ds[i].time_s,
                    auxiliary: true,
                    supervised: interior.contains(&i),
                    clean: s.clean,
                    phase,
                    offset: s.onset_offset_s,
                });
            }
            crops.push(tokens);
        }
        if !crops.is_empty() {
            clips.push(crops);
        }
    }
    ensure!(
        !clips.is_empty(),
        "no observed rallies in {}",
        path.display()
    );
    Ok(clips)
}

#[derive(Deserialize)]
struct ReviewedSample {
    #[serde(flatten)]
    observation: Observation,
    verified_onset: Option<bool>,
    onset_offset_s: Option<f32>,
}

#[derive(Deserialize)]
struct ReviewedClip {
    recording: String,
    camera: Camera,
    samples: Vec<ReviewedSample>,
}

fn reviewed(path: &Path, require_positive: bool) -> Result<(Vec<Crop>, std::collections::HashSet<String>)> {
    let mut groups = std::collections::HashSet::new();
    let mut crops = Vec::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let row: ReviewedClip = serde_json::from_str(&line?)?;
        ensure!(!row.recording.is_empty(), "missing recording group");
        groups.insert(row.recording);
        let inputs = features(&row.camera, row.samples.iter().map(|s| &s.observation))?;
        for (context, interior) in infer::windows(&inputs.detections) {
            let mut crop = Vec::new();
            for i in context {
                let sample = &row.samples[i];
                ensure!(
                    (sample.verified_onset == Some(true)) == sample.onset_offset_s.is_some()
                        && sample
                            .onset_offset_s
                            .is_none_or(|x| x.is_finite() && x >= 0.),
                    "invalid verified onset"
                );
                crop.push(Token {
                    time_s: inputs.detections[i].time_s,
                    input: inputs.rows[i],
                    supervised: interior.contains(&i) && sample.verified_onset.is_some(),
                    auxiliary: false,
                    clean: false,
                    phase: 0,
                    offset: sample.onset_offset_s,
                });
            }
            if crop.iter().any(|t| t.supervised) {
                crops.push(crop);
            }
        }
    }
    ensure!(
        !crops.is_empty()
            && (!require_positive
                || crops.iter().flatten().any(|t| t.supervised && t.offset.is_some())),
        "no verified contacts in {}",
        path.display()
    );
    Ok((crops, groups))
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
    fn new(dev: &Device, version: u32) -> Self {
        Self {
            project: LinearConfig::new(if version == 3 { WIDTH } else { BALL_WIDTH }, HIDDEN)
                .init(dev),
            temporal: (0..if version == 1 { 2 } else { 5 })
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

    // Per-head linear penalties in seconds. Two heads favor the past and
    // future respectively, one stays local, and one sees the whole window.
    // Unlike token-index distances, a gap still counts when the ball vanishes.
    fn encode(&self, mut x: Tensor<3>, padding: Tensor<2, Bool>, time: Tensor<2>) -> Tensor<3> {
        if self.temporal.len() == 2 {
            return self
                .encoder
                .forward(TransformerEncoderInput::new(x).mask_pad(padding));
        }
        let [b, n, _] = x.dims();
        let dt = time.clone().reshape([b, 1, 1, n]) - time.reshape([b, 1, n, 1]);
        let slopes = |v| tensor(v, [1, 4, 1, 1], &x.device());
        let bias = dt.clone().abs() * slopes(vec![-3., -3., -10., 0.])
            + dt * slopes(vec![-2.5, 2.5, 0., 0.]);
        let pad = padding.reshape([b, 1, 1, n]);
        // Burn's encoder exposes a boolean mask but no additive attention bias.
        // Reuse its projections, dropout and post-norm residual blocks.
        for layer in &self.encoder.layers {
            let mha = &layer.mha;
            let project = |linear: &Linear| {
                linear
                    .forward(x.clone())
                    .reshape([b, n, mha.n_heads, mha.d_k])
                    .swap_dims(1, 2)
            };
            let q = project(&mha.query);
            let k = project(&mha.key);
            let v = project(&mha.value);
            let logits = q.matmul(k.swap_dims(2, 3)) / (mha.d_k as f32).sqrt() + bias.clone();
            let weights = softmax(logits.mask_fill(pad.clone(), -1e4), 3);
            let context = mha
                .dropout
                .forward(weights)
                .matmul(v)
                .swap_dims(1, 2)
                .reshape([b, n, HIDDEN]);
            x = layer
                .norm_1
                .forward(x + layer.dropout.forward(mha.output.forward(context)));
            let ff = layer.pwff.forward(x.clone());
            x = layer.norm_2.forward(x + layer.dropout.forward(ff));
        }
        x
    }

    fn hidden(&self, x: Tensor<3>, padding: Tensor<2, Bool>, time: Tensor<2>) -> Tensor<3> {
        let [batch, len, _] = x.dims();
        let valid = padding.clone().bool_not().float().reshape([batch, len, 1]);
        let mut hidden = self.project.forward(x) * valid.clone();
        // A three-tap, noncausal dilated convolution written as shifted linear
        // projections. Mask after each residual so padding cannot leak back in.
        let dilations: &[usize] = if self.temporal.len() == 2 {
            &[1, 3]
        } else {
            &[1, 2, 4, 8, 16]
        };
        for (layer, &dilation) in self.temporal.iter().zip(dilations) {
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
        self.encode(hidden, padding, time)
    }

    fn forward(&self, x: Tensor<3>, padding: Tensor<2, Bool>, time: Tensor<2>) -> Tensor<3> {
        let y = self.hidden(x, padding, time);
        Tensor::cat(
            vec![
                self.clean.forward(y.clone()),
                self.phase.forward(y.clone()),
                self.onset.forward(y),
            ],
            2,
        )
    }

    fn input_width(&self) -> usize {
        self.project.weight.val().dims()[0]
    }

    fn loss(&self, clips: &[&[Token]], dev: &Device, timing_weight: f32) -> Tensor<1> {
        let width = self.input_width();
        let b = clips.len();
        let n = clips.iter().map(|v| v.len()).max().unwrap();
        let mut x = vec![0.; b * n * width];
        let mut mask = vec![true; b * n];
        let mut times = vec![0.; b * n];
        let mut supervised = vec![0.; b * n];
        let mut auxiliary = vec![0.; b * n];
        let mut good = vec![0.; b * n];
        let mut phases = vec![0.; b * n * 5];
        let mut onset = vec![0.; b * n];
        let mut offsets = vec![0.; b * n];
        for (i, clip) in clips.iter().enumerate() {
            for (j, t) in clip.iter().enumerate() {
                let k = i * n + j;
                x[k * width..(k + 1) * width].copy_from_slice(&t.input[..width]);
                mask[k] = false;
                times[k] = t.time_s;
                if !t.supervised {
                    continue;
                }
                supervised[k] = 1.;
                auxiliary[k] = f32::from(t.auxiliary);
                good[k] = f32::from(t.clean && t.auxiliary);
                if t.clean && t.auxiliary {
                    phases[k * 5 + t.phase] = 1.;
                }
                if let Some(dt) = t.offset {
                    onset[k] = 1.;
                    offsets[k] = dt / OFFSET_UNIT;
                }
            }
        }
        let mask: Tensor<2, Bool> = Tensor::from_data(TensorData::new(mask, [b, n]), dev);
        let valid = tensor(supervised, [b, n], dev);
        let pred = self.forward(
            tensor(x, [b, n, width], dev),
            mask,
            tensor(times, [b, n], dev),
        );
        let field = |j| pred.clone().narrow(2, j, 1).reshape([b, n]);
        let clean = tensor(good, [b, n], dev);
        let onset = tensor(onset, [b, n], dev);
        let mean = |loss: Tensor<2>, mask: Tensor<2>| {
            (loss * mask.clone()).sum() / mask.sum().clamp_min(1.)
        };
        let binary = |valid: Tensor<2>, logits: Tensor<2>, labels: Tensor<2>, pos_weight: f32| {
            let weights = valid.clone() + labels.clone() * (pos_weight - 1.);
            mean(softplus(logits.clone(), 1.) - logits * labels, weights)
        };
        let aux = tensor(auxiliary, [b, n], dev);
        let cleanliness = binary(aux.clone(), -field(0), aux - clean.clone(), 5.);
        let phase =
            -(log_softmax(pred.clone().narrow(2, 1, 5), 2) * tensor(phases, [b, n, 5], dev)).sum()
                / clean.sum().clamp_min(1.);
        let hits = binary(valid, field(6), onset.clone(), 12.);
        let timing = mean(
            huber(softplus(field(7), 1.) - tensor(offsets, [b, n], dev)),
            onset,
        );
        cleanliness + phase + hits + timing * timing_weight
    }
}

pub fn train(args: TrainArgs, device: &Device) -> Result<()> {
    ensure!(
        args.epochs > 0 && args.batch_size > 0,
        "require positive epochs and batch size"
    );
    ensure!(
        args.timing_weight.is_finite() && args.timing_weight >= 0.,
        "invalid timing weight"
    );
    let version = if args.player_context { 3 } else { 2 };
    let train = read_split(&args.dataset.join("train.jsonl"), args.player_context)?;
    let mut real = Vec::new();
    let validation = if let Some(dir) = &args.real {
        ensure!(
            args.batch_size % 2 == 0 && args.steps_per_epoch != Some(0),
            "use an even replay batch and positive step count"
        );
        let (train_rows, groups) = reviewed(&dir.join("train.jsonl"), true)?;
        let (val, held) = reviewed(&dir.join("validation.jsonl"), !args.fixed_epochs)?;
        ensure!(groups.is_disjoint(&held), "recording overlap");
        real = train_rows;
        vec![val]
    } else {
        read_split(&args.dataset.join("validation.jsonl"), args.player_context)?
    };
    fs::create_dir(&args.output).context("use a fresh checkpoint directory")?;
    let dev = device.clone().autodiff();
    dev.seed(args.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut model = Tagger::new(&dev, version);
    if let Some(path) = args.init {
        let meta: serde_json::Value = crate::read_json(&path.join("tagger.json"))?;
        ensure!(meta["schema_version"] == 2, "need v3 ball checkpoint");
        model = model
            .try_load_file(path.join("weights.bpk"))
            .map_err(|e| anyhow::anyhow!("load v3: {e:?}"))?;
    }
    model = model.train();
    let mut optimizer = adamw();
    let mut best = f32::INFINITY;
    let mut eval: Vec<_> = validation.iter().flatten().map(Vec::as_slice).collect();
    eval.sort_by_key(|v| v.len());
    println!(
        "training {} timelines, validation {}",
        train.len(),
        eval.len()
    );
    for epoch in 0..args.epochs {
        let start = Instant::now();
        // Sample one of each timeline's overlapping windows each epoch.
        // Only score the interior used by inference, including in validation.
        let mut order: Vec<_> = train
            .iter()
            .map(|crops| crops.choose(&mut rng).unwrap().as_slice())
            .collect();
        order.sort_by_key(|v| v.len());
        for group in order.chunks_mut(args.batch_size * 3) {
            group.shuffle(&mut rng);
        }
        if !real.is_empty() {
            let half = args.batch_size / 2;
            let steps = args.steps_per_epoch.unwrap_or(real.len().div_ceil(half));
            order.shuffle(&mut rng);
            order = (0..steps * half)
                .flat_map(|i| {
                    [
                        order[i % order.len()],
                        real.choose(&mut rng).unwrap().as_slice(),
                    ]
                })
                .collect();
        }
        let mut batches: Vec<_> = order.chunks(args.batch_size).collect();
        batches.shuffle(&mut rng);
        let mut total = 0.;
        for (step, batch) in batches.iter().enumerate() {
            let loss = model.loss(batch, &dev, args.timing_weight);
            let value = loss.clone().into_scalar::<f32>();
            ensure!(value.is_finite(), "nonfinite training loss");
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let rate = (if real.is_empty() { 0.0003 } else { 0.0000375 })
                * (1. - 0.85 * epoch as f64 / args.epochs as f64);
            model = optimizer.step(rate, model, gradients);
            total += value;
            if step % 100 == 0 {
                println!("epoch {} step {step} loss {value:.4}", epoch + 1);
            }
        }
        let snapshot = model.valid();
        let val = eval
            .chunks(args.batch_size)
            .map(|batch| {
                snapshot
                    .loss(batch, device, args.timing_weight)
                    .into_scalar::<f32>()
                    * batch.len() as f32
            })
            .sum::<f32>()
            / eval.len() as f32;
        ensure!(val.is_finite(), "nonfinite validation loss");
        println!(
            "epoch {} train {:.5} validation {val:.5} seconds {:.2}",
            epoch + 1,
            total / batches.len() as f32,
            start.elapsed().as_secs_f64()
        );
        let save = if args.fixed_epochs {
            epoch + 1 == args.epochs
        } else {
            val < best
        };
        if save {
            best = val;
            snapshot
                .save_file(args.output.join("weights.bpk"))
                .map_err(|e| anyhow::anyhow!("save tagger: {e:?}"))?;
            write_json(
                &args.output.join("tagger.json"),
                &serde_json::json!({"epoch":epoch+1,"validation_loss":val,"seed":args.seed,"schema_version":version,"timing_weight":args.timing_weight}),
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::values;

    #[test]
    fn pooled_model_consumes_the_added_features() {
        let device = Device::cuda(0);
        let model = Tagger::new(&device, 3).valid();
        assert_eq!(model.input_width(), WIDTH);
        let mut crop: Vec<_> = (0..4)
            .map(|i| Token {
                time_s: i as f32 * 0.05,
                auxiliary: true,
                supervised: true,
                input: [0.; WIDTH],
                clean: true,
                phase: 1,
                offset: None,
            })
            .collect();
        let loss = |v: &[Token]| model.loss(&[v], &device, 0.35).into_scalar::<f32>();
        let before = loss(&crop);
        crop[0].input[44] = 1.;
        crop[0].input[52] = 3.;
        let after = loss(&crop);
        assert!(before.is_finite() && after.is_finite());
        assert!((before - after).abs() > 1e-6);
    }

    #[test]
    fn encoder_uses_elapsed_time_and_masks_context_labels() {
        let dev = Device::cuda(0);
        let model = Tagger::new(&dev, 2).valid();
        let input = tensor(
            (0..4 * BALL_WIDTH).map(|i| (i as f32).sin()).collect(),
            [1, 4, BALL_WIDTH],
            &dev,
        );
        let predict = |times| {
            let mask = Tensor::from_data(TensorData::new(vec![false; 4], [1, 4]), &dev);
            values(model.forward(input.clone(), mask, tensor(times, [1, 4], &dev)))
        };
        let base = predict(vec![0., 0.125, 0.25, 0.375]);
        let shifted = predict(vec![16., 16.125, 16.25, 16.375]);
        let gap = predict(vec![0., 0.125, 1.25, 1.375]);
        assert!(base.iter().zip(shifted).all(|(a, b)| (a - b).abs() < 1e-5));
        assert!(base.iter().zip(gap).any(|(a, b)| (a - b).abs() > 1e-4));

        let mut crop: Vec<_> = (0..4)
            .map(|i| Token {
                time_s: i as f32 * 0.125,
                auxiliary: true,
                supervised: i > 0,
                input: [i as f32; WIDTH],
                clean: false,
                phase: 0,
                offset: None,
            })
            .collect();
        let loss = |v: &[Token]| model.loss(&[v], &dev, 0.35).into_scalar::<f32>();
        let before = loss(&crop);
        crop[0].clean = true;
        crop[0].phase = 3;
        crop[0].offset = Some(0.1);
        assert!((before - loss(&crop)).abs() < 1e-5);
    }
}
