//! Offline event detection on the video clock, with the v4 sparse ball encoder.
use super::*;
use burn::tensor::activation::sigmoid;
use serde::Serialize;
use std::collections::HashSet;

mod data;
mod decode;
pub mod diagnostic;
pub(super) mod infer;
mod motion;

use data::{AVAILABILITY_WIDTH, Clip, Crop};

pub(super) const SCHEMA: u32 = 4;
const HEADS: usize = 4;
const QUERY_HIDDEN: usize = 96;
const EVENT_COUNT: usize = 3;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Hit,
    Bounce,
    Net,
}

impl Kind {
    const ALL: [Self; EVENT_COUNT] = [Self::Hit, Self::Bounce, Self::Net];
    const NMS_S: [f32; EVENT_COUNT] = [0.18, 0.09, 0.16];
}

#[derive(Default, Deserialize, Serialize)]
struct Config {
    motion_features: bool,
}

impl Config {
    fn query_width(&self) -> usize {
        AVAILABILITY_WIDTH
            + if self.motion_features {
                motion::WIDTH
            } else {
                0
            }
    }
}

#[derive(Deserialize, Serialize)]
struct Metadata {
    schema_version: u32,
    epoch: usize,
    seed: u64,
    validation_loss: f32,
    config: Config,
    #[serde(default)]
    versioned_weights: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    flight_weight: Option<f32>,
}

impl Metadata {
    fn weights(&self, directory: &Path) -> PathBuf {
        if self.versioned_weights {
            directory.join(format!("weights-{:03}.bpk", self.epoch))
        } else {
            directory.join("weights.bpk")
        }
    }
}

#[derive(clap::Args)]
pub struct TrainArgs {
    /// Synthetic dataset directory with train.jsonl and validation.jsonl.
    dataset: PathBuf,
    output: PathBuf,
    /// v4 encoder checkpoint for pretraining, or v5 checkpoint for fine-tuning.
    #[arg(long)]
    init: PathBuf,
    #[arg(long)]
    motion_features: bool,
    /// Add a training-only robust regression head for synthetic court position and velocity.
    #[arg(long, default_value_t = 0.)]
    flight_weight: f32,
    /// Separate real WASB training and validation clips. Uses 50% synthetic replay.
    #[arg(long, requires = "real_validation")]
    real_train: Option<PathBuf>,
    #[arg(long, requires = "real_train")]
    real_validation: Option<PathBuf>,
    /// Extra training clips/windows selected by mine, with ordinary event masks.
    #[arg(long, requires = "real_train")]
    hard_negatives: Option<PathBuf>,
    /// Use the final epoch when real validation contains only downtime.
    #[arg(long, requires = "real_train")]
    fixed_epochs: bool,
    #[arg(long, default_value_t = 20)]
    epochs: usize,
    #[arg(long, default_value_t = 16)]
    batch_size: usize,
    #[arg(long, default_value_t = 831)]
    seed: u64,
    /// Cap the number of synthetic training timelines for a pilot run.
    #[arg(long)]
    max_synthetic: Option<usize>,
    /// Cap the number of optimizer steps per epoch.
    #[arg(long)]
    steps_per_epoch: Option<usize>,
}

#[derive(Module, Debug)]
struct FrameHead {
    query_features: Linear,
    query: Linear,
    key: Linear,
    value: Linear,
    mix: Linear,
    output: Linear,
}

impl FrameHead {
    fn new(config: &Config, dev: &Device) -> Self {
        Self {
            query_features: LinearConfig::new(config.query_width(), QUERY_HIDDEN).init(dev),
            query: LinearConfig::new(QUERY_HIDDEN, QUERY_HIDDEN).init(dev),
            key: LinearConfig::new(HIDDEN, QUERY_HIDDEN).init(dev),
            value: LinearConfig::new(HIDDEN, QUERY_HIDDEN).init(dev),
            mix: LinearConfig::new(QUERY_HIDDEN, QUERY_HIDDEN).init(dev),
            output: LinearConfig::new(QUERY_HIDDEN, EVENT_COUNT).init(dev),
        }
    }

    fn hidden(&self, memory: Tensor<3>, batch: &Batch) -> Tensor<3> {
        let [b, n, _] = memory.dims();
        let [_, q, _] = batch.frames.dims();
        let dev = memory.device();
        let null = Tensor::zeros([b, 1, HIDDEN], &dev);
        let memory = Tensor::cat(vec![memory, null], 1);
        let d_k = QUERY_HIDDEN / HEADS;
        let split = |x: Tensor<3>, len| x.reshape([b, len, HEADS, d_k]).swap_dims(1, 2);
        let embed = gelu(self.query_features.forward(batch.frames.clone()));
        let query = split(self.query.forward(embed.clone()), q);
        let key = split(self.key.forward(memory.clone()), n + 1);
        let value = split(self.value.forward(memory), n + 1);
        let dt = batch.observation_times.clone().reshape([b, 1, 1, n])
            - batch.frame_times.clone().reshape([b, 1, q, 1]);
        let slopes = |v| tensor(v, [1, HEADS, 1, 1], &dev);
        let bias = dt.clone().abs() * slopes(vec![-7., -7., -16., -1.])
            + dt * slopes(vec![-6., 6., 0., 0.]);
        let bias = Tensor::cat(vec![bias, Tensor::zeros([b, HEADS, q, 1], &dev)], 3);
        let allow_null = Tensor::from_data(TensorData::new(vec![false; b], [b, 1]), &dev);
        let padding =
            Tensor::cat(vec![batch.padding.clone(), allow_null], 1).reshape([b, 1, 1, n + 1]);
        let logits = query.matmul(key.swap_dims(2, 3)) / (d_k as f32).sqrt() + bias;
        let context = softmax(logits.mask_fill(padding, -1e4), 3)
            .matmul(value)
            .swap_dims(1, 2)
            .reshape([b, q, QUERY_HIDDEN]);
        let hidden = embed + context;
        hidden.clone() + gelu(self.mix.forward(hidden))
    }
}

#[derive(Module, Debug)]
struct Model {
    ball: Tagger,
    events: FrameHead,
}

impl Model {
    fn new(config: &Config, dev: &Device) -> Self {
        Self {
            ball: Tagger::new(dev, 3),
            events: FrameHead::new(config, dev),
        }
    }

    fn forward(&self, batch: &Batch) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
        let hidden = self.ball.hidden(
            batch.observations.clone(),
            batch.padding.clone(),
            batch.observation_times.clone(),
        );
        let frame = self.events.hidden(hidden.clone(), batch);
        (
            self.events.output.forward(frame.clone()),
            frame,
            self.ball.clean.forward(hidden.clone()),
            self.ball.phase.forward(hidden),
        )
    }

    fn loss(
        &self,
        batch: &Batch,
        targets: Targets,
        flight: Option<(&Linear, Tensor<3>, f32)>,
    ) -> Tensor<1> {
        let (logits, frame, clean, phase) = self.forward(batch);
        let [b, n, _] = clean.dims();
        let clean = clean.reshape([b, n]);
        let mask = targets.aux.clone().narrow(2, 0, 1).reshape([b, n]);
        let good = targets.aux.clone().narrow(2, 1, 1).reshape([b, n]);
        let phase_targets = targets.aux.narrow(2, 2, 5);
        let weights = mask * (good.clone() * -4. + 5.);
        let clean_loss = ((softplus(clean.clone(), 1.) - clean * good) * weights.clone()).sum()
            / weights.sum().clamp_min(1.);
        let phase_loss = -(log_softmax(phase, 2) * phase_targets.clone()).sum()
            / phase_targets.sum().clamp_min(1.);
        let base =
            event_loss(logits, targets.events, targets.masks) + (clean_loss + phase_loss) * 0.20;
        match flight {
            None => base,
            Some((head, truth, weight)) => base + flight_loss(head.forward(frame), truth) * weight,
        }
    }
}

// The auxiliary head is intentionally separate from the schema-4 inference model.
fn flight_loss(pred: Tensor<3>, truth: Tensor<3>) -> Tensor<1> {
    let mask = truth.clone().narrow(2, 0, 1);
    let error = pred - truth.narrow(2, 1, 6);
    (huber(error) * mask.clone()).sum() / (mask.sum() * 6.).clamp_min(1.)
}

fn flight_targets(crops: &[&Crop], dev: &Device) -> Tensor<3> {
    let q = crops.iter().map(|c| c.frame_times.len()).max().unwrap();
    let mut rows = vec![0.; crops.len() * q * 7];
    for (i, c) in crops.iter().enumerate() {
        if c.flight.is_empty() {
            continue;
        }
        for j in c.scored_frames.clone() {
            let offset = (i * q + j) * 7;
            rows[offset..offset + 7].copy_from_slice(&c.flight[j]);
        }
    }
    tensor(rows, [crops.len(), q, 7], dev)
}

fn event_loss(logits: Tensor<3>, labels: Tensor<3>, masks: Tensor<3>) -> Tensor<1> {
    let dev = logits.device();
    let p = sigmoid(logits.clone());
    // Interpolate between positive and negative focal terms for Gaussian labels.
    // Average each class over its own available supervision.
    let pos = labels.clone() * masks.clone() * 8.;
    let neg = (labels * -1. + 1.) * masks;
    let positives =
        softplus(-logits.clone(), 1.) * (p.clone() * -1. + 1.).powf_scalar(2.) * pos.clone();
    let negatives = softplus(logits, 1.) * p.powf_scalar(2.) * neg.clone();
    let reduce = |x: Tensor<3>| x.sum_dim(0).sum_dim(1).reshape([EVENT_COUNT]);
    let weights = tensor(vec![1., 1., 0.75], [EVENT_COUNT], &dev);
    ((reduce(positives + negatives) / reduce(pos + neg).clamp_min(1.)) * weights).sum()
}

struct Batch {
    observations: Tensor<3>,
    observation_times: Tensor<2>,
    padding: Tensor<2, Bool>,
    frames: Tensor<3>,
    frame_times: Tensor<2>,
}

struct Targets {
    events: Tensor<3>,
    masks: Tensor<3>,
    aux: Tensor<3>,
}

impl Batch {
    fn new(crops: &[&Crop], config: &Config, dev: &Device) -> Self {
        let b = crops.len();
        let n = crops
            .iter()
            .map(|c| c.observations.len())
            .max()
            .unwrap()
            .max(1);
        let q = crops.iter().map(|c| c.frame_times.len()).max().unwrap();
        let w = config.query_width();
        let mut x = vec![0.; b * n * WIDTH];
        let mut obs_times = vec![0.; b * n];
        let mut padding = vec![true; b * n];
        let mut frames = vec![0.; b * q * w];
        let mut frame_times = vec![0.; b * q];
        for (i, c) in crops.iter().enumerate() {
            let origin = c.frame_times[0];
            let start = i * q;
            frames[start * w..start * w + c.frames.len()].copy_from_slice(&c.frames);
            for (j, &t) in c.frame_times.iter().enumerate() {
                frame_times[start + j] = t - origin;
            }
            for (j, (row, &t)) in c.observations.iter().zip(&c.observation_times).enumerate() {
                let k = i * n + j;
                // Transfer the schema-3 encoder without any player inputs.
                x[k * WIDTH..k * WIDTH + BALL_WIDTH].copy_from_slice(&row[..BALL_WIDTH]);
                x[(k + 1) * WIDTH - 2..(k + 1) * WIDTH].copy_from_slice(&row[WIDTH - 2..]);
                obs_times[k] = t - origin;
                padding[k] = false;
            }
        }
        Self {
            observations: tensor(x, [b, n, WIDTH], dev),
            observation_times: tensor(obs_times, [b, n], dev),
            padding: Tensor::from_data(TensorData::new(padding, [b, n]), dev),
            frames: tensor(frames, [b, q, w], dev),
            frame_times: tensor(frame_times, [b, q], dev),
        }
    }

    fn targets(&self, crops: &[&Crop], dev: &Device) -> Targets {
        let [b, n, _] = self.observations.dims();
        let [_, q, _] = self.frames.dims();
        let mut labels = vec![0.; b * q * EVENT_COUNT];
        let mut masks = vec![0.; labels.len()];
        let mut aux = vec![0.; b * n * 7];
        for (i, c) in crops.iter().enumerate() {
            for j in c.scored_frames.clone() {
                let offset = (i * q + j) * EVENT_COUNT;
                labels[offset..offset + EVENT_COUNT].copy_from_slice(&c.targets[j]);
                masks[offset..offset + EVENT_COUNT].copy_from_slice(&c.masks[j].map(f32::from));
            }
            for j in c.scored_observations.clone() {
                let offset = (i * n + j) * 7;
                aux[offset..offset + 7].copy_from_slice(&c.aux[j]);
            }
        }
        Targets {
            events: tensor(labels, [b, q, EVENT_COUNT], dev),
            masks: tensor(masks, [b, q, EVENT_COUNT], dev),
            aux: tensor(aux, [b, n, 7], dev),
        }
    }
}

type Dataset = Vec<Vec<Crop>>;

fn read_split(
    path: &Path,
    config: &Config,
    limit: Option<usize>,
    real: bool,
) -> Result<(Dataset, HashSet<String>)> {
    let mut rows = Vec::new();
    let mut groups = HashSet::new();
    let mut ids = HashSet::new();
    for (i, line) in BufReader::new(File::open(path)?)
        .lines()
        .take(limit.unwrap_or(usize::MAX))
        .enumerate()
    {
        let label = || format!("{} line {}", path.display(), i + 1);
        let clip: Clip = serde_json::from_str(&line?).with_context(label)?;
        ensure!(ids.insert(clip.id.clone()), "duplicate clip {}", clip.id);
        if real {
            ensure!(
                !clip.frame_times_s.is_empty(),
                "missing video clock in {}",
                label()
            );
            groups.insert(
                clip.recording
                    .as_ref()
                    .filter(|key| !key.is_empty())
                    .with_context(|| format!("missing recording group in {}", label()))?
                    .clone(),
            );
        }
        let crops: Vec<_> = clip
            .prepare(config, true)
            .with_context(label)?
            .crops()
            .filter(|c| {
                c.masks[c.scored_frames.clone()]
                    .iter()
                    .any(|m| m.iter().any(|&x| x))
            })
            .collect();
        if !crops.is_empty() {
            rows.push(crops);
        }
    }
    ensure!(
        !rows.is_empty(),
        "no supervised timelines in {}",
        path.display()
    );
    Ok((rows, groups))
}

pub fn train(args: TrainArgs, dev: &Device) -> Result<()> {
    ensure!(
        args.epochs > 0 && args.batch_size >= 2 && args.steps_per_epoch != Some(0),
        "use positive epochs and steps, and a batch size of at least two"
    );
    ensure!(!args.output.exists(), "use a fresh checkpoint directory");
    let config = Config {
        motion_features: args.motion_features,
    };
    let (synthetic, _) = read_split(
        &args.dataset.join("train.jsonl"),
        &config,
        args.max_synthetic,
        false,
    )?;
    ensure!(
        args.flight_weight.is_finite() && args.flight_weight >= 0.,
        "invalid flight weight"
    );
    if args.flight_weight > 0. {
        ensure!(
            synthetic.iter().flatten().any(|c| !c.flight.is_empty()),
            "regenerate with --flight-targets"
        );
    }
    let mut real = None;
    let mut hard = Vec::new();
    let validation =
        if let (Some(train), Some(validation)) = (&args.real_train, &args.real_validation) {
            ensure!(
                args.batch_size % 2 == 0,
                "use an even batch size for 50/50 replay"
            );
            let (train, train_groups) = read_split(train, &config, None, true)?;
            let (validation, val_groups) = read_split(validation, &config, None, true)?;
            ensure!(
                train_groups.is_disjoint(&val_groups),
                "recording overlap between real training and validation"
            );
            if let Some(path) = &args.hard_negatives {
                let (examples, groups) = read_split(path, &config, None, true)?;
                ensure!(
                    groups.is_disjoint(&val_groups),
                    "recording overlap between hard negatives and validation"
                );
                hard = examples;
            }
            real = Some(train);
            validation
        } else {
            read_split(&args.dataset.join("validation.jsonl"), &config, None, false)?.0
        };
    let metadata: serde_json::Value = crate::read_json(&args.init.join("tagger.json"))?;
    let training_device = dev.clone().autodiff();
    training_device.seed(args.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let initial_weights = args.init.join("weights.bpk");
    let mut model = Model::new(&config, &training_device);
    // Zero initialization leaves the seeded event model and dropout RNG untouched.
    let mut flight = (args.flight_weight > 0.).then(|| {
        LinearConfig::new(QUERY_HIDDEN, 6)
            .with_initializer(burn::nn::Initializer::Zeros)
            .init(&training_device)
    });
    match metadata["schema_version"].as_u64() {
        Some(3) => {
            ensure!(
                real.is_none(),
                "fine-tuning requires an event-pretrained checkpoint"
            );
            model.ball = model
                .ball
                .try_load_file(initial_weights)
                .map_err(|e| anyhow::anyhow!("load v4 encoder: {e:?}"))?;
        }
        Some(v) if v == u64::from(SCHEMA) => {
            ensure!(
                metadata["config"]["motion_features"].as_bool() == Some(config.motion_features),
                "checkpoint motion configuration must match"
            );
            let frame_metadata: Metadata = serde_json::from_value(metadata)?;
            if let Some(head) = flight.take() {
                ensure!(
                    frame_metadata.flight_weight.is_some(),
                    "no flight head in initialization checkpoint"
                );
                let path = args
                    .init
                    .join(format!("flight-{:03}.bpk", frame_metadata.epoch));
                flight = Some(
                    head.try_load_file(path)
                        .map_err(|e| anyhow::anyhow!("load flight head: {e:?}"))?,
                );
            }
            model = model
                .try_load_file(frame_metadata.weights(&args.init))
                .map_err(|e| anyhow::anyhow!("load v5 checkpoint: {e:?}"))?;
        }
        _ => anyhow::bail!("expected a v4 pose-aware or v5 frame-event checkpoint"),
    }
    model = model.train();
    fs::create_dir(&args.output)?;
    let mut event_optim = adamw();
    let mut ball_optim = adamw();
    let mut flight_optim = adamw();
    let mut eval: Vec<_> = validation.iter().flatten().collect();
    eval.sort_by_key(|c| c.size());
    let mut best = f32::INFINITY;
    println!(
        "synthetic={} real={} mined={} validation_windows={}",
        synthetic.len(),
        real.as_ref().map_or(0, Vec::len),
        hard.len(),
        eval.len()
    );
    for epoch in 0..args.epochs {
        let start = Instant::now();
        let step_limit = args.steps_per_epoch.unwrap_or(usize::MAX);
        let batches = if let Some(real) = &real {
            let count = args
                .steps_per_epoch
                .unwrap_or_else(|| real.len().div_ceil(args.batch_size / 2));
            (0..count)
                .map(|_| {
                    (0..args.batch_size)
                        .map(|i| {
                            let source = if i < args.batch_size / 2 {
                                &synthetic
                            } else if !hard.is_empty() && (i - args.batch_size / 2) % 2 == 0 {
                                &hard
                            } else {
                                real
                            };
                            source.choose(&mut rng).unwrap().choose(&mut rng).unwrap()
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        } else {
            let mut selected: Vec<_> = synthetic
                .iter()
                .map(|v| v.choose(&mut rng).unwrap())
                .collect();
            selected.sort_by_key(|c| c.size());
            for group in selected.chunks_mut(args.batch_size * 3) {
                group.shuffle(&mut rng);
            }
            let mut batches: Vec<_> = selected
                .chunks(args.batch_size)
                .map(|v| v.to_vec())
                .collect();
            batches.shuffle(&mut rng);
            batches.truncate(step_limit);
            batches
        };
        let mut total = 0.;
        let lr = if real.is_some() { 1.5e-4 } else { 4e-4 };
        let rate = lr * (1. - 0.80 * epoch as f64 / args.epochs as f64);
        for (step, crops) in batches.iter().enumerate() {
            let batch = Batch::new(crops, &config, &training_device);
            let aux = flight.as_ref().map(|head| {
                (
                    head,
                    flight_targets(crops, &training_device),
                    args.flight_weight,
                )
            });
            let loss = model.loss(&batch, batch.targets(crops, &training_device), aux);
            let value = loss.clone().into_scalar::<f32>();
            ensure!(value.is_finite(), "nonfinite training loss");
            let mut gradients = loss.backward();
            let events = GradientsParams::from_module(&mut gradients, &model.events);
            let ball = GradientsParams::from_module(&mut gradients, &model.ball);
            if let Some(head) = flight.take() {
                let grad = GradientsParams::from_module(&mut gradients, &head);
                flight = Some(flight_optim.step(rate, head, grad));
            }
            model.events = event_optim.step(rate, model.events, events);
            model.ball = ball_optim.step(rate * 0.25, model.ball, ball);
            total += value;
            if step % 100 == 0 {
                println!("epoch {} step {step} loss {value:.4}", epoch + 1);
            }
        }
        let snapshot = model.valid();
        let val = eval
            .chunks(args.batch_size)
            .map(|crops| {
                let batch = Batch::new(crops, &config, dev);
                snapshot
                    .loss(&batch, batch.targets(crops, dev), None)
                    .into_scalar::<f32>()
                    * crops.len() as f32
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
            let meta = Metadata {
                schema_version: SCHEMA,
                seed: args.seed,
                epoch: epoch + 1,
                validation_loss: val,
                config: Config {
                    motion_features: config.motion_features,
                },
                versioned_weights: true,
                flight_weight: flight.as_ref().map(|_| args.flight_weight),
            };
            snapshot
                .save_file(meta.weights(&args.output))
                .map_err(|e| anyhow::anyhow!("save event model: {e:?}"))?;
            if let Some(head) = &flight {
                head.valid()
                    .save_file(args.output.join(format!("flight-{:03}.bpk", meta.epoch)))
                    .map_err(|e| anyhow::anyhow!("save flight head: {e:?}"))?;
            }
            let pending = args.output.join("tagger.next.json");
            write_json(&pending, &meta)?;
            fs::rename(pending, args.output.join("tagger.json"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::values;

    #[test]
    fn state_loss_ignores_unknown_and_padded_frames() {
        let dev = Device::cuda(0);
        let mut y = vec![0.; 14];
        y[0] = 1.;
        let labels = tensor(y, [1, 2, 7], &dev);
        let mut pred = vec![1.; 12];
        pred[6..].fill(100.);
        let prediction = tensor(pred, [1, 2, 6], &dev);
        assert!((values(flight_loss(prediction.clone(), labels))[0] - 0.5).abs() < 1e-6);
        assert_eq!(
            values(flight_loss(prediction, Tensor::zeros([1, 2, 7], &dev)))[0],
            0.
        );
    }

    #[test]
    fn unknown_event_labels_have_zero_gradient_signal() {
        let dev = Device::cuda(0);
        let logits = tensor(vec![0.1, -0.1, 0.3], [1, 1, 3], &dev);
        let labels = tensor(vec![1., 0., 1.], [1, 1, 3], &dev);
        let mask = tensor(vec![1., 0., 0.], [1, 1, 3], &dev);
        let loss = |x| values(event_loss(x, labels.clone(), mask.clone()))[0];
        let a = loss(logits);
        assert!((a - loss(tensor(vec![0.1, 20., -20.], [1, 1, 3], &dev))).abs() < 1e-6);
    }
}
