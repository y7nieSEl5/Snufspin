use std::{
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    path::{Path, PathBuf},
};

use anyhow::{Result, ensure};
use burn::{
    module::{ModuleVisitor, Param},
    optim::{GradientsParams, ModuleOptimizer, OptimizerRecord},
    prelude::*,
    tensor::activation::sigmoid,
};
use clap::Args;
use serde_json::{Value, json};

use crate::{
    Checkpoint, Mode, PositionOptions, adamw,
    data::{Augment, Corruption, Example, Split, read_data},
    depth_scale_probe, epoch_batches, evaluation_examples, load,
    model::{
        Batch, DepthTerm, PositionLoss, PositionObjective, Prediction, RayPrediction, RayTraining,
        ShotModel,
    },
    motion::{FlightKind, values},
    optimize_with_gradients, ray_inference, read_json, training_epoch, training_examples,
    validate_acceleration_weight, write_json,
};

const MEASURE_AT: &[usize] = &[1, 2, 5, 10, 25, 50, 100, 240, 480, 720];

#[derive(Args)]
pub struct ContinueArgs {
    data: PathBuf,
    warmup: PathBuf,
    output: PathBuf,
    #[arg(long)]
    warmup_epochs: usize,
    #[arg(long)]
    epochs: usize,
    #[arg(long)]
    depth_motion_loss: bool,
    /// Override the joint-training weight for the vertical gravity and drag residual.
    #[arg(long)]
    acceleration_loss_weight: Option<f32>,
    #[command(flatten)]
    position: PositionOptions,
    /// Require identical first training-mode predictions to a completed control arm.
    #[arg(long)]
    match_first_batch: Option<PathBuf>,
    /// Replay the preceding updates and probe the batch just before joint update 2–5.
    #[arg(long)]
    probe_depth_scale_at: Option<usize>,
    /// Record losses each update and raw gradient norms at the early and scheduled metric updates.
    #[arg(long, conflicts_with = "probe_depth_scale_at")]
    log_loss_gradients: bool,
}

#[derive(Args)]
pub struct CalibrationArgs {
    data: PathBuf,
    warmup: PathBuf,
    output: PathBuf,
    #[arg(long)]
    warmup_epochs: usize,
}

#[derive(Default)]
struct Weights(Vec<TensorData>);

impl ModuleVisitor for Weights {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        self.0.push(parameter.val().into_data());
    }
}

fn verify_weights(a: &ShotModel, b: &ShotModel) -> Result<usize> {
    let mut left = Weights::default();
    let mut right = Weights::default();
    a.visit(&mut left);
    b.visit(&mut right);
    ensure!(left.0.len() == right.0.len(), "parameter counts differ");
    for (i, (a, b)) in left.0.iter().zip(&right.0).enumerate() {
        ensure!(
            a.dtype() == b.dtype() && a.shape() == b.shape() && a.as_bytes() == b.as_bytes(),
            "replayed warmup parameter {i} differs"
        );
    }
    Ok(left.0.len())
}

pub(super) fn save_state(
    root: &Path,
    model: &ShotModel,
    optimizer: &ModuleOptimizer,
    config: &Checkpoint,
) -> Result<()> {
    fs::create_dir_all(root)?;
    model.valid().save_file(root.join("weights.bpk"))?;
    optimizer.to_record().save(root.join("adamw.bpk"))?;
    write_json(&root.join("model.json"), config)
}

fn measure(model: &ShotModel, config: &Checkpoint, examples: &[Example], device: &Device) -> Value {
    let model = model.valid();
    let settings = config.ray_spline.unwrap();
    let mut metrics = ray_inference::Evaluation::default();
    for batch in examples.chunks(config.batch_size) {
        let predictions =
            ray_inference::predict(&model, batch, &config.normalization, settings, device, true);
        for (example, prediction) in batch.iter().zip(&predictions) {
            metrics.add(example, prediction, true, settings);
        }
    }
    metrics.json(settings)
}

pub fn save_verified_warmup(
    model: &ShotModel,
    optimizer: &ModuleOptimizer,
    config: &Checkpoint,
    reference: &Path,
    output: &Path,
    device: &Device,
) -> Result<()> {
    let (saved_model, saved_config) = load(reference, device)?;
    let summary: Value = read_json(&reference.join("training-summary.json"))?;
    ensure!(
        serde_json::to_value(config)? == serde_json::to_value(&saved_config)?
            && summary["depth_warmup_steps"].as_u64() == Some(config.steps as u64)
            && summary["overfit"] == false,
        "replay settings or step count differ from the saved warmup"
    );
    let verified = verify_weights(&model.valid(), &saved_model)?;
    println!(
        "All {verified} parameter tensors match the saved warmup exactly at step {}",
        config.steps
    );
    save_state(output, model, optimizer, config)
}

fn batch_fingerprint(examples: &[Example], seed: u64) -> Result<u64> {
    let mut hash = DefaultHasher::new();
    seed.hash(&mut hash);
    for example in examples {
        example.id.hash(&mut hash);
        serde_json::to_vec(&example.input)?.hash(&mut hash);
        example
            .ray_truth
            .as_ref()
            .and_then(|truth| truth.clean.as_ref())
            .hash(&mut hash);
    }
    Ok(hash.finish())
}

fn prediction_fingerprint(prediction: &Prediction) -> u64 {
    let mut hash = DefaultHasher::new();
    let ray = prediction.ray.as_ref().unwrap();
    for tensor in [
        &ray.depth_m,
        &ray.confidence_logit,
        &prediction.spin,
        &prediction.stroke_logits,
    ] {
        for value in values(tensor.clone()) {
            value.to_bits().hash(&mut hash);
        }
    }
    hash.finish()
}

fn warmup_config(root: &Path, epochs: usize) -> Result<Checkpoint> {
    let config: Checkpoint = read_json(&root.join("model.json"))?;
    ensure!(
        epochs > 0
            && config.schema_version == 1
            && config.flight == FlightKind::RaySpline
            && config.mode == Mode::Joint
            && !config.depth_motion_loss
            && config.steps > 0
            && config.batch_size > 0
            && config.ray_spline.is_some(),
        "expected a joint-mode ray-spline warmup checkpoint"
    );
    ensure!(
        config.warmup_epochs.is_none_or(|saved| saved == epochs),
        "warmup epoch count differs from the checkpoint"
    );
    config.position.validate()?;
    validate_acceleration_weight(config.acceleration_loss_weight, config.flight)?;
    Ok(config)
}

fn warmup_model(root: &Path, config: &Checkpoint, device: &Device) -> Result<ShotModel> {
    Ok(
        ShotModel::with_ray_inputs(config.flight, config.ray_inputs, device)
            .try_load_file(root.join("weights.bpk"))?
            .train(),
    )
}

fn update_seed(config: &Checkpoint, step: usize) -> u64 {
    config.seed.wrapping_add((config.steps + step) as u64)
}

fn depth_norm(
    batch: &Batch,
    depth: &Tensor<2>,
    confidence: &Tensor<2>,
    config: &Checkpoint,
    position: PositionObjective,
    term: DepthTerm,
) -> Result<Option<f32>> {
    let depth = depth.clone().detach().require_grad();
    let Some(loss) = batch.depth_gradient_term(
        depth.clone(),
        confidence,
        &config.normalization,
        config.ray_spline.unwrap(),
        position,
        config.acceleration_loss_weight,
        term,
    ) else {
        return Ok(None);
    };
    let gradient = depth
        .grad(&loss.backward())
        .ok_or_else(|| anyhow::anyhow!("missing {} depth gradient", term.name()))?;
    let norm = gradient.square().sum().sqrt().into_scalar::<f32>();
    ensure!(norm.is_finite(), "nonfinite {} depth gradient", term.name());
    Ok(Some(norm))
}

struct GradientNorms<'a> {
    gradients: &'a GradientsParams,
    squared_norms: Vec<Tensor<1>>,
}

impl ModuleVisitor for GradientNorms<'_> {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        if let Some(gradient) = self.gradients.get::<D>(parameter.id) {
            self.squared_norms.push(gradient.square().sum());
        }
    }
}

fn gradient_summary(model: &ShotModel, gradients: &GradientsParams) -> Result<Value> {
    let mut norms = GradientNorms {
        gradients,
        squared_norms: Vec::new(),
    };
    model.visit(&mut norms);
    let squares = values(Tensor::cat(norms.squared_norms, 0));
    ensure!(
        squares.iter().all(|x| x.is_finite()),
        "nonfinite optimizer gradient norm"
    );
    Ok(json!({
        "global_l2":squares.iter().copied().map(f64::from).sum::<f64>().sqrt(),
        "max_parameter_l2":squares.iter().copied().fold(0., f32::max).sqrt(),
        "parameters_above_clip_norm":squares.iter().filter(|&&x| x > 1.).count(),
    }))
}

fn median(values: &mut [f32]) -> f32 {
    values.sort_by(f32::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

pub fn calibrate(args: CalibrationArgs, device: &Device) -> Result<()> {
    let config = warmup_config(&args.warmup, args.warmup_epochs)?;
    let records = read_data(&args.data)?;
    let selected = training_examples(&records);
    ensure!(
        selected.len() == config.training_shots,
        "training shot count differs from warmup"
    );
    let augment = Augment::load()?;
    let epoch = args.warmup_epochs;
    let data = training_epoch(
        &selected,
        config.seed,
        epoch,
        false,
        &augment,
        config.ray_inputs,
    );
    let train_device = device.clone().autodiff();
    let model = warmup_model(&args.warmup, &config, &train_device)?;
    let scaled = PositionObjective::default();
    let meter = PositionObjective {
        position_loss: PositionLoss::MeterHuber,
        ..scaled
    };
    let mut rows = Vec::new();
    let (mut scaled_norms, mut meter_norms) = (Vec::new(), Vec::new());
    let mut step = 0;
    for examples in epoch_batches(&data, config.batch_size, config.seed, epoch) {
        let input =
            Batch::with_ray_inputs(examples, config.flight, config.ray_inputs, &train_device);
        if input.counts[0] + input.counts[2] + input.counts[3] == 0 {
            continue;
        }
        let seed = update_seed(&config, step);
        train_device.seed(seed);
        step += 1;
        let ray = model.forward(&input).ray.unwrap();
        let confidence = sigmoid(ray.confidence_logit.detach());
        let norm = |position| {
            depth_norm(
                &input,
                &ray.depth_m,
                &confidence,
                &config,
                position,
                DepthTerm::Position,
            )
        };
        if let (Some(a), Some(b)) = (norm(scaled)?, norm(meter)?) {
            scaled_norms.push(a);
            meter_norms.push(b);
            rows.push(
                json!({"joint_update":step,"batch":batch_fingerprint(examples,seed)?,
                "scaled_huber_depth_l2":a,"meter_huber_depth_l2":b}),
            );
        }
    }
    ensure!(!rows.is_empty(), "no eligible calibration batches");
    let scaled_median = median(&mut scaled_norms);
    let meter_median = median(&mut meter_norms);
    let weight = scaled_median / meter_median;
    PositionObjective {
        position_loss_weight: weight,
        ..meter
    }
    .validate()?;
    write_json(
        &args.output,
        &json!({
            "seed":config.seed, "warmup_steps":config.steps, "first_joint_epoch":epoch + 1,
            "scaled_huber_median_depth_l2":scaled_median,"meter_huber_median_depth_l2":meter_median,
            "position_loss_weight":weight,"batches":rows,
        }),
    )?;
    println!(
        "Meter Huber weight {weight} from {} batches at the shared warmup",
        rows.len()
    );
    Ok(())
}

pub fn run(args: ContinueArgs, device: &Device) -> Result<()> {
    ensure!(
        !args.output.exists(),
        "continuation directory already exists"
    );
    ensure!(
        (1..args.epochs).contains(&args.warmup_epochs),
        "joint training requires an epoch after warmup"
    );
    if let Some(update) = args.probe_depth_scale_at {
        ensure!(
            (2..=depth_scale_probe::LAST_UPDATE).contains(&update),
            "select a joint update from 2 through 5"
        );
    }
    let mut config = warmup_config(&args.warmup, args.warmup_epochs)?;
    config.position = args.position.apply(config.position)?;
    config.depth_motion_loss = args.depth_motion_loss;
    if let Some(weight) = args.acceleration_loss_weight {
        validate_acceleration_weight(weight, config.flight)?;
        config.acceleration_loss_weight = weight;
    }
    let settings = config
        .ray_spline
        .ok_or_else(|| anyhow::anyhow!("warmup has no spline settings"))?;
    let records = read_data(&args.data)?;
    let selected = training_examples(&records);
    ensure!(
        selected.len() == config.training_shots,
        "training shot count differs from warmup"
    );
    let augment = Augment::load()?;
    let eval = |split| {
        let rows: Vec<_> = records.iter().filter(|r| r.split == split).collect();
        evaluation_examples(&rows, config.seed, Corruption::Clean, &augment).0
    };
    let validation = eval(Split::Validation);
    let training = eval(Split::Train);
    ensure!(
        !validation.is_empty() && !training.is_empty(),
        "missing clean comparison views"
    );

    let train_device = device.clone().autodiff();
    let mut model = warmup_model(&args.warmup, &config, &train_device)?;
    let optimizer = OptimizerRecord::load(args.warmup.join("adamw.bpk"))?;
    ensure!(!optimizer.is_empty(), "warmup AdamW state is empty");
    let mut optimizer = adamw().load_record(optimizer);
    let measure_both_splits = |model: &ShotModel| {
        json!({
            "validation":measure(model, &config, &validation, device),
            "training":measure(model, &config, &training, device),
        })
    };
    fs::create_dir(&args.output)?;
    let trace_path = args.output.join("joint-metrics.json");
    let mut trace = vec![json!({"joint_step":0,"metrics":measure_both_splits(&model)})];
    write_json(&trace_path, &trace)?;

    let mut step = 0;
    let mut batch_fingerprints = Vec::new();
    let mut loss_trace = Vec::new();
    let loss_trace_path = args.output.join("joint-loss-terms.json");
    for epoch in args.warmup_epochs..args.epochs {
        let data = training_epoch(
            &selected,
            config.seed,
            epoch,
            false,
            &augment,
            config.ray_inputs,
        );
        let batches = epoch_batches(&data, config.batch_size, config.seed, epoch);
        let batches_in_epoch = batches.len();
        for (batch_index, examples) in batches.into_iter().enumerate() {
            let input =
                Batch::with_ray_inputs(examples, config.flight, config.ray_inputs, &train_device);
            if input.counts[0] + input.counts[2] + input.counts[3] == 0 {
                continue;
            }
            let seed = update_seed(&config, step);
            let batch_hash = batch_fingerprint(examples, seed)?;
            batch_fingerprints.push(batch_hash);
            train_device.seed(seed);
            let prediction = model.forward(&input);
            if step == 0 {
                let fingerprint = json!({"batch":batch_hash,"training_predictions":prediction_fingerprint(&prediction)});
                if let Some(reference) = &args.match_first_batch {
                    let expected: Value = read_json(reference)?;
                    ensure!(
                        expected == fingerprint,
                        "first joint forward differs from control: {fingerprint} versus {expected}"
                    );
                    println!("First training-mode predictions match the control exactly");
                }
                write_json(&args.output.join("first-batch.json"), &fingerprint)?;
            }
            let probe = args.probe_depth_scale_at == Some(step + 1);
            let log_norms = args.log_loss_gradients
                && (step < 5
                    || MEASURE_AT.contains(&(step + 1))
                    || (epoch + 1 == args.epochs && batch_index + 1 == batches_in_epoch));
            let snapshot = (probe || log_norms).then(|| {
                let ray = prediction.ray.as_ref().unwrap();
                RayPrediction {
                    phase_logit: None,
                    depth_m: ray.depth_m.clone().detach(),
                    confidence_logit: ray.confidence_logit.clone().detach(),
                }
            });
            let mut loss_terms = Vec::new();
            let loss = input.loss_with_spline(
                prediction,
                config.flight,
                &config.normalization,
                true,
                config.flight_objective,
                config.position,
                Some(RayTraining {
                    settings,
                    warmup: false,
                    depth_motion_loss: args.depth_motion_loss,
                    acceleration_loss_weight: config.acceleration_loss_weight,
                }),
                args.log_loss_gradients.then_some(&mut loss_terms),
            );
            if probe {
                let value = loss.into_scalar::<f32>();
                let snapshot = depth_scale_probe::capture(step + 1, examples, snapshot.unwrap());
                write_json(
                    &args.output.join("batch-fingerprints.json"),
                    &batch_fingerprints,
                )?;
                write_json(
                    &args.output.join("probe-objective.json"),
                    &json!({
                        "joint_update":step + 1, "batch_loss":value,
                    }),
                )?;
                return write_json(
                    &args.output.join("depth-scale-probe.json"),
                    &depth_scale_probe::evaluate(&[snapshot], &config, device)?,
                );
            }
            let mut optimizer_norms = None;
            let (next, loss_value) = optimize_with_gradients(
                model,
                &mut optimizer,
                loss,
                config.learning_rate,
                config.steps + step,
                |model, gradients| {
                    if log_norms {
                        optimizer_norms = Some(gradient_summary(model, gradients)?);
                    }
                    Ok(())
                },
            )?;
            model = next;
            step += 1;
            if args.log_loss_gradients {
                let mut record = json!({
                    "joint_update":step,"batch":batch_hash,"total_loss":loss_value,
                    "loss_terms":loss_terms.into_iter().map(|(name,value)|
                        (name,value.into_scalar::<f32>())).collect::<std::collections::BTreeMap<_,_>>(),
                });
                if let Some(ray) = snapshot {
                    let confidence = sigmoid(ray.confidence_logit);
                    let mut norms = serde_json::Map::new();
                    for term in [
                        DepthTerm::Absolute,
                        DepthTerm::Motion,
                        DepthTerm::Position,
                        DepthTerm::Displacement,
                        DepthTerm::Speed,
                        DepthTerm::Acceleration,
                    ] {
                        if matches!(term, DepthTerm::Motion) && !config.depth_motion_loss {
                            continue;
                        }
                        if matches!(term, DepthTerm::Acceleration)
                            && config.acceleration_loss_weight == 0.
                        {
                            continue;
                        }
                        if let Some(norm) = depth_norm(
                            &input,
                            &ray.depth_m,
                            &confidence,
                            &config,
                            config.position,
                            term,
                        )? {
                            norms.insert(term.name().to_owned(), json!(norm));
                        }
                    }
                    record["loss_gradient_depth_l2"] = Value::Object(norms);
                    record["optimizer_gradient_before_clip"] = json!(optimizer_norms);
                }
                loss_trace.push(record);
            }
            if MEASURE_AT.contains(&step) {
                println!("Scoring joint update {step}, loss {loss_value:.6}");
                trace.push(json!({"joint_step":step,"batch_loss":loss_value,"metrics":measure_both_splits(&model)}));
                write_json(&trace_path, &trace)?;
            }
        }
        if args.log_loss_gradients {
            write_json(
                &loss_trace_path,
                &json!({
                    "position_objective":config.position,
                    "acceleration_loss_weight":config.acceleration_loss_weight,
                    "updates":loss_trace,
                }),
            )?;
        }
        println!(
            "Joint epoch {} completed, {step} updates",
            epoch + 1 - args.warmup_epochs
        );
    }
    ensure!(
        args.probe_depth_scale_at.is_none(),
        "selected probe update was not reached"
    );
    ensure!(step > 0, "no joint updates");
    if !MEASURE_AT.contains(&step) {
        trace.push(json!({"joint_step":step,"metrics":measure_both_splits(&model)}));
        write_json(&trace_path, &trace)?;
    }
    write_json(
        &args.output.join("batch-fingerprints.json"),
        &batch_fingerprints,
    )?;
    config.steps += step;
    config.warmup_epochs = None;
    save_state(&args.output, &model, &optimizer, &config)
}
