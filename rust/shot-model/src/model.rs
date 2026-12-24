use anyhow::{Result, ensure};
use burn::{
    module::Param,
    nn::{
        Initializer, Linear, LinearConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    prelude::*,
    tensor::activation::{gelu, log_softmax, sigmoid, softplus},
};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::{
    data::{CONTEXT_WIDTH, Example, STROKES, ShotRecord, TIME_WIDTH, time_features},
    geometry::{Vec3, mirror_direction, mirror_point, norm, sub, turn_direction, turn_point},
    motion::{
        FlightKind, GRAVITY, NODES, STEPS, decode, speed_from_nodes, speed_weights, speeds, tensor,
    },
    ray_features,
    ray_spline::{CONTROLS, FitGrid, MIN_SPAN_S, Settings, basis_at, evaluate_basis},
    two_arc_train::BounceBatch,
};

const WIDTH: usize = 96;
const DEPTH_SCALE_M: f32 = 5.;

#[derive(Clone, Copy)]
pub struct RayTraining {
    pub settings: Settings,
    pub warmup: bool,
    pub depth_motion_loss: bool,
    pub acceleration_loss_weight: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum PositionLoss {
    #[default]
    ScaledHuber,
    MeterHuber,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct PositionObjective {
    #[serde(default)]
    pub position_loss: PositionLoss,
    #[serde(default = "unit_weight")]
    pub position_loss_weight: f32,
}

fn unit_weight() -> f32 {
    1.
}

impl Default for PositionObjective {
    fn default() -> Self {
        Self {
            position_loss: PositionLoss::default(),
            position_loss_weight: unit_weight(),
        }
    }
}

impl PositionObjective {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.position_loss_weight.is_finite() && self.position_loss_weight > 0.,
            "position loss weight must be finite and positive"
        );
        Ok(self)
    }

    fn frame_loss(self, error: Tensor<3>, scale: Vec3) -> Tensor<3> {
        let error = match self.position_loss {
            PositionLoss::ScaledHuber => {
                let scale = tensor(scale.to_vec(), [1, 1, 3], &error.device());
                error / scale
            }
            PositionLoss::MeterHuber => error,
        };
        let loss = huber(error).mean_dim(2);
        if self.position_loss_weight == 1. {
            loss
        } else {
            loss * self.position_loss_weight
        }
    }

    fn per_view(self, error: Tensor<3>, scale: Vec3, frame_mask: Tensor<2>) -> Tensor<2> {
        let position = self.frame_loss(error, scale).reshape(frame_mask.dims());
        let count = frame_mask.clone().sum_dim(1).clamp_min(1.);
        (position * frame_mask).sum_dim(1) / count
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum FlightObjective {
    #[default]
    Current,
    StartDisplacement,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum RayInputs {
    #[default]
    Legacy,
    Geometry,
    Coupled,
}

impl RayInputs {
    fn camera_width(self) -> usize {
        match self {
            Self::Legacy => 4,
            Self::Geometry | Self::Coupled => 3,
        }
    }

    fn motion_width(self) -> usize {
        match self {
            Self::Legacy => 4,
            Self::Geometry => ray_features::WIDTH,
            Self::Coupled => ray_features::COUPLED_WIDTH,
        }
    }
}

#[derive(Module, Debug)]
pub struct ShotModel {
    #[module(skip)]
    ray_inputs: RayInputs,
    ray: Linear,
    time: Linear,
    camera: Linear,
    shot_token: Param<Tensor<3>>,
    encoder: TransformerEncoder,
    flight: Option<Linear>,
    spin: Linear,
    stroke_hidden: Linear,
    stroke: Linear,
    ray_heads: Option<RayHeads>,
}

#[derive(Module, Debug)]
struct RayHeads {
    motion: Linear,
    depth_hidden: Linear,
    depth: Linear,
    confidence_hidden: Linear,
    confidence: Linear,
    phase: Option<Linear>,
}

pub struct RayPrediction {
    pub depth_m: Tensor<2>,
    pub confidence_logit: Tensor<2>,
    pub phase_logit: Option<Tensor<2>>,
}

pub struct Prediction {
    pub flight: Option<Tensor<2>>,
    pub ray: Option<RayPrediction>,
    pub spin: Tensor<2>,
    pub stroke_logits: Tensor<2>,
}

impl ShotModel {
    pub fn new(kind: FlightKind, device: &Device) -> Self {
        Self::with_ray_inputs(kind, RayInputs::Legacy, device)
    }

    pub fn with_ray_inputs(kind: FlightKind, ray_inputs: RayInputs, device: &Device) -> Self {
        let (width, layers) = if ray_inputs == RayInputs::Coupled {
            (160, 4)
        } else {
            (WIDTH, 3)
        };
        Self::build(kind, ray_inputs, width, layers, device)
    }

    pub(crate) fn coupled(wide: bool, device: &Device) -> Self {
        if wide {
            Self::build(FlightKind::RaySpline, RayInputs::Coupled, 192, 5, device)
        } else {
            Self::with_ray_inputs(FlightKind::RaySpline, RayInputs::Coupled, device)
        }
    }

    fn build(
        kind: FlightKind,
        ray_inputs: RayInputs,
        width: usize,
        layers: usize,
        device: &Device,
    ) -> Self {
        Self {
            ray_inputs,
            ray: LinearConfig::new(3, width).init(device),
            time: LinearConfig::new(TIME_WIDTH, width).init(device),
            camera: LinearConfig::new(ray_inputs.camera_width(), width).init(device),
            shot_token: Initializer::Normal {
                mean: 0.,
                std: 0.02,
            }
            .init([1, 1, width], device),
            encoder: TransformerEncoderConfig::new(width, 2 * width, 4, layers)
                .with_dropout(0.1)
                .init(device),
            flight: (kind != FlightKind::RaySpline)
                .then(|| LinearConfig::new(width, kind.parameters()).init(device)),
            spin: LinearConfig::new(width, 2).init(device),
            stroke_hidden: LinearConfig::new(width + CONTEXT_WIDTH, 48).init(device),
            stroke: LinearConfig::new(48, STROKES.len()).init(device),
            ray_heads: (kind == FlightKind::RaySpline).then(|| RayHeads {
                motion: LinearConfig::new(ray_inputs.motion_width(), width).init(device),
                depth_hidden: LinearConfig::new(width, 32).init(device),
                depth: LinearConfig::new(32, 1).init(device),
                confidence_hidden: LinearConfig::new(width, 32).init(device),
                confidence: LinearConfig::new(32, 1).init(device),
                phase: (ray_inputs == RayInputs::Coupled)
                    .then(|| LinearConfig::new(width, 1).init(device)),
            }),
        }
    }

    pub fn ray_inputs(&self) -> RayInputs {
        self.ray_inputs
    }

    pub fn forward(&self, batch: &Batch) -> Prediction {
        let count = batch.durations.dims()[0];
        let width = self.shot_token.val().dims()[2];
        let mut observations =
            self.ray.forward(batch.rays.clone()) + self.time.forward(batch.times.clone());
        if let Some(heads) = &self.ray_heads {
            observations = observations
                + heads
                    .motion
                    .forward(batch.ray.as_ref().unwrap().motion.clone());
        }
        let query = self.shot_token.val()
            + self
                .camera
                .forward(batch.camera.clone())
                .reshape([count, 1, width]);
        let tokens = Tensor::cat(vec![query, observations], 1);
        let mut encoder = TransformerEncoderInput::new(tokens).mask_pad(batch.padding.clone());
        if let Some(attention) = &batch.arc_attention {
            encoder = encoder.mask_attn(attention.clone());
        }
        let encoded = self.encoder.forward(encoder);
        let shot = encoded.clone().narrow(1, 0, 1).reshape([count, width]);
        let stroke_features = Tensor::cat(vec![shot.clone(), batch.context.clone()], 1);
        Prediction {
            flight: self.flight.as_ref().map(|head| head.forward(shot.clone())),
            ray: self.ray_heads.as_ref().map(|heads| {
                let observations = encoded.narrow(1, 1, batch.rays.dims()[1]);
                let depth = heads
                    .depth
                    .forward(gelu(heads.depth_hidden.forward(observations.clone())));
                let phase_logit = heads
                    .phase
                    .as_ref()
                    .map(|phase| phase.forward(observations.clone()).squeeze_dim::<2>(2));
                let confidence = heads
                    .confidence
                    .forward(gelu(heads.confidence_hidden.forward(observations)));
                RayPrediction {
                    depth_m: (softplus(depth + 2., 1.) * 8. + 1.0e-4).squeeze_dim::<2>(2),
                    confidence_logit: confidence.squeeze_dim::<2>(2),
                    phase_logit,
                }
            }),
            spin: self.spin.forward(shot),
            stroke_logits: self
                .stroke
                .forward(gelu(self.stroke_hidden.forward(stroke_features))),
        }
    }
}

struct Moments<const N: usize> {
    sum: [f64; N],
    square: [f64; N],
    n: usize,
}

impl<const N: usize> Moments<N> {
    fn new() -> Self {
        Self {
            sum: [0.; N],
            square: [0.; N],
            n: 0,
        }
    }

    fn add(&mut self, value: [f32; N]) {
        self.n += 1;
        for (i, x) in value.into_iter().map(f64::from).enumerate() {
            self.sum[i] += x;
            self.square[i] += x * x;
        }
    }

    fn mean(&self) -> [f32; N] {
        self.sum.map(|x| (x / self.n.max(1) as f64) as f32)
    }

    fn scale(&self, floor: f32) -> [f32; N] {
        let n = self.n.max(1) as f64;
        std::array::from_fn(|i| {
            ((self.square[i] / n - (self.sum[i] / n).powi(2))
                .max(0.0)
                .sqrt() as f32)
                .max(floor)
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Normalization {
    pub position_mean: Vec3,
    pub position_scale: Vec3,
    pub velocity_mean: Vec3,
    pub velocity_scale: Vec3,
    pub speed_scale: f32,
    pub spin_mean: [f32; 2],
    pub spin_scale: [f32; 2],
}

impl Normalization {
    pub fn fit(records: &[&ShotRecord], ray_inputs: RayInputs) -> Result<Self> {
        let (mut position, mut velocity, mut speed, mut spin) = (
            Moments::<3>::new(),
            Moments::<3>::new(),
            Moments::<1>::new(),
            Moments::<2>::new(),
        );
        for record in records {
            let symmetric = ray_inputs == RayInputs::Geometry && record.input.is_none();
            if let Some(flight) = record.flight() {
                let (path, velocities) = flight.nodes();
                let opposite = record
                    .input
                    .as_ref()
                    .is_some_and(|input| input.camera.opposite_end());
                speed.add([speed_from_nodes(
                    &path,
                    flight.duration(),
                    0.0,
                    flight.duration(),
                )]);
                for p in path {
                    position.add(if opposite { turn_point(p) } else { p });
                    if symmetric {
                        position.add(mirror_point(p));
                        position.add(turn_point(p));
                        position.add(turn_point(mirror_point(p)));
                    }
                }
                for v in velocities {
                    velocity.add(if opposite { turn_direction(v) } else { v });
                    if symmetric {
                        velocity.add(mirror_direction(v));
                        velocity.add(turn_direction(v));
                        velocity.add(turn_direction(mirror_direction(v)));
                    }
                }
            }
            if let Some(label) = record.spin_rad_s {
                spin.add(label);
                if symmetric {
                    spin.add([label[0], -label[1]]);
                }
            }
        }
        ensure!(
            position.n > 0,
            "normalization requires at least one metric flight in the training split"
        );
        Ok(Self {
            position_mean: position.mean(),
            position_scale: position.scale(0.5),
            velocity_mean: velocity.mean(),
            velocity_scale: velocity.scale(1.0),
            speed_scale: speed.scale(5.0)[0],
            spin_mean: spin.mean(),
            spin_scale: spin.scale(10.0),
        })
    }

    pub fn flight_parameters(&self, kind: FlightKind, normalized: Tensor<2>) -> Tensor<2> {
        let device = normalized.device();
        let (mean, scale) = match kind {
            FlightKind::Drag => (
                [self.position_mean, self.velocity_mean].concat(),
                [self.position_scale, self.velocity_scale].concat(),
            ),
            FlightKind::Spline => (self.position_mean.repeat(6), self.position_scale.repeat(6)),
            FlightKind::RaySpline => unreachable!("ray depth is already in meters"),
        };
        // Very large initial predictions can make an explicit drag step unstable.
        normalized.clamp(-6., 6.) * tensor(scale, [1, kind.parameters()], &device)
            + tensor(mean, [1, kind.parameters()], &device)
    }

    pub fn spin(&self, normalized: Tensor<2>) -> Tensor<2> {
        let device = normalized.device();
        normalized * tensor(self.spin_scale.to_vec(), [1, 2], &device)
            + tensor(self.spin_mean.to_vec(), [1, 2], &device)
    }
}

pub struct Batch {
    rays: Tensor<3>,
    times: Tensor<3>,
    camera: Tensor<2>,
    context: Tensor<2>,
    padding: Tensor<2, Bool>,
    arc_attention: Option<Tensor<3, Bool>>,
    pub durations: Tensor<2>,
    positions: Tensor<3>,
    velocities: Tensor<3>,
    flight_mask: Tensor<2>,
    speed_target: Tensor<2>,
    speed_mask: Tensor<2>,
    speed_weights: Tensor<2>,
    pub speed_span: Tensor<2>,
    spin: Tensor<2>,
    spin_mask: Tensor<2>,
    stroke: Tensor<2, Int>,
    stroke_mask: Tensor<2>,
    pub counts: [usize; 4],
    ray: Option<RayBatch>,
}

impl Batch {
    pub fn set_encoded_duration(&mut self, duration_s: f32) {
        let [count, _] = self.camera.dims();
        let device = self.camera.device();
        let feature = Tensor::full([count, 1], duration_s / 2.0, &device);
        self.camera = self.camera.clone().slice_assign([0..count, 3..4], feature);
    }

    pub fn new(examples: &[Example], device: &Device) -> Self {
        Self::with_kind(examples, FlightKind::Drag, device)
    }

    pub fn with_kind(examples: &[Example], kind: FlightKind, device: &Device) -> Self {
        Self::with_ray_inputs(examples, kind, RayInputs::Legacy, device)
    }

    pub fn with_ray_inputs(
        examples: &[Example],
        kind: FlightKind,
        ray_inputs: RayInputs,
        device: &Device,
    ) -> Self {
        let n = examples.len();
        let ray_spline = kind == FlightKind::RaySpline;
        let tokens = examples
            .iter()
            .map(|ex| {
                ex.input.detections.len()
                    + if ray_spline {
                        let rebound = ex.input.rebound_range();
                        rebound.len() + usize::from(!rebound.is_empty())
                    } else {
                        0
                    }
            })
            .max()
            .unwrap()
            .max(1)
            .div_ceil(16)
            * 16;
        let mut rays = vec![0.; n * tokens * 3];
        let mut times = vec![0.; n * tokens * TIME_WIDTH];
        let mut padding = vec![true; n * (tokens + 1)];
        let sequence = tokens + 1;
        let mut arc_attention = (ray_spline
            && examples
                .iter()
                .any(|ex| !ex.input.rebound_range().is_empty()))
        .then(|| vec![false; n * sequence * sequence]);
        let motion_width = ray_inputs.motion_width();
        let mut motion =
            (kind == FlightKind::RaySpline).then(|| vec![0.; n * tokens * motion_width]);
        let (mut cameras, mut context, mut durations) = (Vec::new(), Vec::new(), Vec::new());
        let (mut positions, mut velocities) = (Vec::new(), Vec::new());
        let (mut flight_mask, mut speed_target, mut speed_mask, mut weights, mut spans) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut spin, mut spin_mask, mut stroke, mut stroke_mask) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut counts = [0; 4];
        for (i, example) in examples.iter().enumerate() {
            let input = &example.input;
            let duration = input.duration_s;
            let opposite = input.camera.opposite_end();
            let camera = if opposite {
                input.camera.half_turn()
            } else {
                input.camera.clone()
            };
            cameras.extend(ray_features::camera_position(&camera));
            let default_origin = match ray_inputs {
                RayInputs::Legacy => {
                    cameras.push(duration / 2.);
                    0.
                }
                RayInputs::Geometry => input.detections.first().map_or(0., |d| d.time_s),
                RayInputs::Coupled => input
                    .span()
                    .map_or(0., |(first, last)| (first + last) * 0.5),
            };
            let rebound = if kind == FlightKind::RaySpline {
                &input.outgoing_detections[input.rebound_range()]
            } else {
                &[]
            };
            let n_in = input.detections.len();
            if !rebound.is_empty() {
                let mark_index = n_in + rebound.len();
                let row = i * tokens + mark_index;
                times[row * TIME_WIDTH..(row + 1) * TIME_WIDTH].copy_from_slice(&time_features(
                    input.bounce.unwrap().time_s - default_origin,
                ));
                padding[i * sequence + mark_index + 1] = false;
                // Rebound tokens can attend to the incoming track and mark.
                // The original shot and incoming tokens are independent of the rebound.
                let mask = arc_attention.as_mut().unwrap();
                for query in 0..=n_in {
                    let first = (i * sequence + query) * sequence;
                    mask[first + n_in + 1..=first + mark_index + 1].fill(true);
                }
            }
            context.extend(input.context(&camera));
            durations.push(duration);
            padding[i * (tokens + 1)] = false;
            for (j, detection) in input.detections.iter().chain(rebound).enumerate() {
                let time_origin = if j < n_in {
                    default_origin
                } else {
                    input.bounce.unwrap().time_s
                };
                let row = i * tokens + j;
                rays[row * 3..row * 3 + 3].copy_from_slice(&camera.ray(detection.pixel));
                times[row * TIME_WIDTH..(row + 1) * TIME_WIDTH]
                    .copy_from_slice(&time_features(detection.time_s - time_origin));
                padding[i * (tokens + 1) + j + 1] = false;
            }
            if let Some(motion) = &mut motion {
                // Finite differences and curvature stop at the impact kink.
                for (start, detections) in [
                    (i * tokens, input.detections.as_slice()),
                    (i * tokens + input.detections.len(), rebound),
                ] {
                    let row_rays = rays[start * 3..(start + detections.len()) * 3]
                        .as_chunks::<3>()
                        .0;
                    match ray_inputs {
                        RayInputs::Legacy => {
                            for (j, pair) in detections.windows(2).enumerate() {
                                let row = (start + j + 1) * motion_width;
                                let change = sub(row_rays[j + 1], row_rays[j]);
                                motion[row..row + 3].copy_from_slice(&change.map(|v| 16. * v));
                                motion[row + 3] = 60. * (pair[1].time_s - pair[0].time_s);
                            }
                        }
                        RayInputs::Geometry => {
                            for j in 0..row_rays.len() {
                                let row = (start + j) * motion_width;
                                motion[row..row + motion_width].copy_from_slice(
                                    &ray_features::token(detections, row_rays, &camera, j),
                                );
                            }
                        }
                        RayInputs::Coupled => {
                            for j in 0..row_rays.len() {
                                let row = (start + j) * motion_width;
                                motion[row..row + motion_width].copy_from_slice(
                                    &ray_features::coupled_token(detections, row_rays, &camera, j),
                                );
                            }
                        }
                    }
                }
            }
            if let Some((p, v)) = &example.path {
                positions.extend(
                    p.iter()
                        .flat_map(|p| if opposite { turn_point(*p) } else { *p }),
                );
                velocities.extend(
                    v.iter()
                        .flat_map(|v| if opposite { turn_direction(*v) } else { *v }),
                );
                counts[0] += 1;
            } else {
                positions.extend([0.; NODES * 3]);
                velocities.extend([0.; NODES * 3]);
            }
            flight_mask.push(if example.path.is_some() { 1.0 } else { 0.0 });
            if let Some((a, b)) = input.span() {
                spans.push(b - a);
                weights.extend(speed_weights(duration, a, b));
            } else {
                spans.push(1.);
                weights.extend([0.; STEPS]);
            }
            let speed = example.speed();
            speed_target.push(speed.unwrap_or(0.0));
            speed_mask.push(if speed.is_some() { 1.0 } else { 0.0 });
            counts[1] += usize::from(speed.is_some());
            spin.extend(example.spin.unwrap_or([0.; 2]));
            spin_mask.push(if example.spin.is_some() { 1.0 } else { 0.0 });
            counts[2] += usize::from(example.spin.is_some());
            stroke.push(example.stroke.unwrap_or(0) as i64);
            stroke_mask.push(if example.stroke.is_some() { 1.0 } else { 0.0 });
            counts[3] += usize::from(example.stroke.is_some());
        }
        let ray = motion.map(|motion| {
            RayBatch::new(
                examples,
                tokens,
                tensor(motion, [n, tokens, motion_width], device),
                device,
            )
        });
        Self {
            rays: tensor(rays, [n, tokens, 3], device),
            times: tensor(times, [n, tokens, TIME_WIDTH], device),
            camera: tensor(cameras, [n, ray_inputs.camera_width()], device),
            context: tensor(context, [n, CONTEXT_WIDTH], device),
            padding: Tensor::from_data(TensorData::new(padding, [n, tokens + 1]), device),
            arc_attention: arc_attention.map(|mask| {
                Tensor::from_data(TensorData::new(mask, [n, sequence, sequence]), device)
            }),
            durations: tensor(durations, [n, 1], device),
            positions: tensor(positions, [n, NODES, 3], device),
            velocities: tensor(velocities, [n, NODES, 3], device),
            flight_mask: tensor(flight_mask, [n, 1], device),
            speed_target: tensor(speed_target, [n, 1], device),
            speed_mask: tensor(speed_mask, [n, 1], device),
            speed_weights: tensor(weights, [n, STEPS], device),
            speed_span: tensor(spans, [n, 1], device),
            spin: tensor(spin, [n, 2], device),
            spin_mask: tensor(spin_mask, [n, 1], device),
            stroke: Tensor::from_data(TensorData::new(stroke, [n, 1]), device),
            stroke_mask: tensor(stroke_mask, [n, 1], device),
            counts,
            ray,
        }
    }

    pub fn ray_candidates(&self, depth: Tensor<2>) -> Tensor<3> {
        self.rays.clone() * depth.unsqueeze_dim::<3>(2)
    }

    pub fn camera_origins(&self) -> Tensor<3> {
        self.ray.as_ref().unwrap().origins.clone()
    }

    pub fn has_ray_labels(&self) -> bool {
        self.ray
            .as_ref()
            .is_some_and(|r| r.clean_count + r.wrong_count > 0)
    }

    pub fn flight_loss(
        &self,
        flight: Tensor<2>,
        kind: FlightKind,
        normalization: &Normalization,
        objective: FlightObjective,
        position: PositionObjective,
    ) -> Tensor<1> {
        let device = self.durations.device();
        let n = self.durations.dims()[0];
        let mut total = Tensor::<1>::zeros([1], &device);
        if self.counts[0] > 0 {
            let (path, velocity) = decode(
                kind,
                normalization.flight_parameters(kind, flight),
                self.durations.clone(),
            );
            let v = tensor(normalization.velocity_scale.to_vec(), [1, 1, 3], &device);
            let reduce = |loss: Tensor<3>| loss.mean_dim(1).reshape([n, 1]);
            total = total
                + masked(
                    reduce(position.frame_loss(
                        path.clone() - self.positions.clone(),
                        normalization.position_scale,
                    )) + reduce(huber((velocity - self.velocities.clone()) / v).mean_dim(2)),
                    self.flight_mask.clone(),
                    self.counts[0],
                );
            if self.counts[1] > 0 {
                let speed = speeds(
                    path.clone(),
                    self.speed_weights.clone(),
                    self.speed_span.clone(),
                );
                total = total
                    + masked(
                        huber((speed - self.speed_target.clone()) / normalization.speed_scale),
                        self.speed_mask.clone(),
                        self.counts[1],
                    );
            }
            if objective == FlightObjective::StartDisplacement {
                let (start, displacement) = endpoint_errors(&path, &self.positions);
                total = total
                    + masked(
                        start * 0.1 + displacement * 0.1,
                        self.flight_mask.clone(),
                        self.counts[0],
                    );
            }
        }
        total
    }

    pub fn loss_with_spline(
        &self,
        prediction: Prediction,
        kind: FlightKind,
        normalization: &Normalization,
        joint: bool,
        objective: FlightObjective,
        position: PositionObjective,
        spline: Option<RayTraining>,
        mut terms: Option<&mut LossTerms>,
    ) -> Tensor<1> {
        let mut total = if let Some(ray) = prediction.ray {
            let RayTraining {
                settings,
                warmup,
                depth_motion_loss,
                acceleration_loss_weight,
            } = spline.expect("ray-spline training settings");
            let data = self.ray.as_ref().unwrap();
            let (depth, confidence) = data.detection_terms(&ray);
            record(&mut terms, "absolute_depth", &depth);
            record(&mut terms, "confidence", &confidence);
            let mut local = depth + confidence;
            if warmup {
                return local;
            }
            if depth_motion_loss {
                let motion = data.depth_motion_term(ray.depth_m.clone());
                record(&mut terms, "depth_motion", &motion);
                local = local + motion;
            }
            if data.curves == 0 {
                local
            } else {
                local
                    + self.ray_curve_loss(
                        ray.depth_m,
                        // The curve sees the same weights as inference. Only the reliability
                        // labels train the confidence head, since a trajectory error can also
                        // be reduced by downweighting a clean point with inaccurate depth.
                        sigmoid(ray.confidence_logit).detach(),
                        normalization,
                        settings,
                        position,
                        acceleration_loss_weight,
                        terms.as_deref_mut(),
                    )
            }
        } else {
            self.flight_loss(
                prediction.flight.unwrap(),
                kind,
                normalization,
                objective,
                position,
            )
        };
        if joint && self.counts[2] > 0 {
            let scale = tensor(
                normalization.spin_scale.to_vec(),
                [1, 2],
                &self.durations.device(),
            );
            let error = (normalization.spin(prediction.spin) - self.spin.clone()) / scale;
            let spin = masked(
                huber(error).mean_dim(1),
                self.spin_mask.clone(),
                self.counts[2],
            );
            record(&mut terms, "spin", &spin);
            total = total + spin;
        }
        if joint && self.counts[3] > 0 {
            let stroke = masked(
                -log_softmax(prediction.stroke_logits, 1).gather(1, self.stroke.clone()),
                self.stroke_mask.clone(),
                self.counts[3],
            );
            record(&mut terms, "stroke", &stroke);
            total = total + stroke;
        }
        total
    }

    pub fn probe_curve_terms(
        &self,
        depth: Tensor<2>,
        confidence: Tensor<2>,
        normalization: &Normalization,
        settings: Settings,
        position: PositionObjective,
        acceleration_loss_weight: f32,
    ) -> CurveTerms {
        let data = self.ray.as_ref().unwrap();
        let controls = data
            .fit
            .solve(self.ray_candidates(depth), confidence, settings.jerk);
        let acceleration_loss = (acceleration_loss_weight > 0.)
            .then(|| data.acceleration_term(controls.clone(), acceleration_loss_weight));
        let (position_loss, displacement_error, speed_error, displacement) =
            data.curve_inputs(controls, normalization, position, true);
        CurveTerms {
            position_loss,
            displacement_loss: displacement_error * 0.1,
            speed_loss: huber(speed_error),
            acceleration_loss,
            displacement: displacement.unwrap(),
        }
    }

    pub fn ray_curve_loss(
        &self,
        depth: Tensor<2>,
        confidence: Tensor<2>,
        normalization: &Normalization,
        settings: Settings,
        position: PositionObjective,
        acceleration_loss_weight: f32,
        terms: Option<&mut LossTerms>,
    ) -> Tensor<1> {
        let data = self.ray.as_ref().unwrap();
        let candidates = self.ray_candidates(depth);
        let controls = data
            .fit
            .solve(candidates.clone(), confidence, settings.jerk);
        let bounce = data
            .bounce
            .as_ref()
            .map(|b| b.loss(controls.clone(), data.origins.clone(), candidates));
        let curve = data.curve_loss(
            controls,
            normalization,
            position,
            acceleration_loss_weight,
            terms,
        );
        match bounce {
            Some(bounce) => curve + bounce,
            None => curve,
        }
    }

    pub fn depth_gradient_term(
        &self,
        depth: Tensor<2>,
        confidence: &Tensor<2>,
        normalization: &Normalization,
        settings: Settings,
        position: PositionObjective,
        acceleration_loss_weight: f32,
        term: DepthTerm,
    ) -> Option<Tensor<1>> {
        let data = self.ray.as_ref().unwrap();
        Some(match term {
            DepthTerm::Absolute => data.absolute_depth_term(depth),
            DepthTerm::Motion => data.depth_motion_term(depth),
            _ if data.curves == 0 => return None,
            DepthTerm::Position => {
                let controls = data.fit.solve(
                    self.ray_candidates(depth),
                    confidence.clone(),
                    settings.jerk,
                );
                let path = evaluate_basis(&data.frame_basis, controls) + data.origins.clone();
                data.mean_curve_term(data.position_term(path, normalization, position))
            }
            DepthTerm::Acceleration => {
                let controls = data.fit.solve(
                    self.ray_candidates(depth),
                    confidence.clone(),
                    settings.jerk,
                );
                data.mean_curve_term(data.acceleration_term(controls, acceleration_loss_weight))
            }
            DepthTerm::Displacement | DepthTerm::Speed => {
                let terms = self.probe_curve_terms(
                    depth,
                    confidence.clone(),
                    normalization,
                    settings,
                    position,
                    0.,
                );
                data.mean_curve_term(match term {
                    DepthTerm::Displacement => terms.displacement_loss,
                    _ => terms.speed_loss,
                })
            }
        })
    }

    pub fn curve_targets(&self) -> (Tensor<2>, Tensor<2>) {
        let data = self.ray.as_ref().unwrap();
        (data.curve_mask.clone(), data.displacement.clone())
    }
}

pub type LossTerms = Vec<(&'static str, Tensor<1>)>;

fn record(terms: &mut Option<&mut LossTerms>, name: &'static str, loss: &Tensor<1>) {
    if let Some(terms) = terms {
        terms.push((name, loss.clone().detach()));
    }
}

#[derive(Clone, Copy)]
pub enum DepthTerm {
    Absolute,
    Motion,
    Position,
    Displacement,
    Speed,
    Acceleration,
}

impl DepthTerm {
    pub fn name(self) -> &'static str {
        match self {
            Self::Absolute => "absolute_depth",
            Self::Motion => "depth_motion",
            Self::Position => "position",
            Self::Displacement => "displacement",
            Self::Speed => "speed",
            Self::Acceleration => "vertical_acceleration",
        }
    }
}

pub struct CurveTerms {
    pub position_loss: Tensor<2>,
    pub displacement_loss: Tensor<2>,
    pub speed_loss: Tensor<2>,
    pub acceleration_loss: Option<Tensor<2>>,
    pub displacement: Tensor<2>,
}

struct RayBatch {
    motion: Tensor<3>,
    origins: Tensor<3>,
    depths: Tensor<2>,
    clean: Tensor<2>,
    wrong: Tensor<2>,
    clean_count: usize,
    wrong_count: usize,
    rebound_labels: Option<(Tensor<2>, Tensor<2>, usize, usize)>,
    fit: FitGrid,
    frame_basis: Tensor<3>,
    positions: Tensor<3>,
    frame_mask: Tensor<2>,
    displacement: Tensor<2>,
    first_basis: Tensor<3>,
    last_basis: Tensor<3>,
    path_length: Tensor<2>,
    time_span: Tensor<2>,
    curve_mask: Tensor<2>,
    curves: usize,
    bounce: Option<BounceBatch>,
}

impl RayBatch {
    fn new(examples: &[Example], tokens: usize, motion: Tensor<3>, device: &Device) -> Self {
        let n = examples.len();
        let spans: Vec<_> = examples.iter().map(|ex| ex.input.span()).collect();
        let mut depths = vec![0.; n * tokens];
        let mut clean = vec![0.; n * tokens];
        let mut wrong = vec![0.; n * tokens];
        let mut clean_out = clean.clone();
        let mut wrong_out = wrong.clone();
        let mut origins = Vec::with_capacity(n * 3);
        let frames = examples
            .iter()
            .filter_map(|ex| ex.ray_truth.as_ref().map(|truth| truth.frames.len()))
            .max()
            .unwrap_or(2)
            .max(2);
        let mut frame_basis = vec![0.; n * frames * CONTROLS];
        let mut positions = vec![0.; n * frames * 3];
        let mut frame_mask = vec![0.; n * frames];
        let mut first_basis = vec![0.; n * CONTROLS];
        let mut last_basis = vec![0.; n * CONTROLS];
        let mut displacement = vec![0.; n * 3];
        let mut path_length = vec![0.; n];
        let mut time_span = vec![1.; n];
        let mut curve_mask = vec![0.; n];
        for (i, example) in examples.iter().enumerate() {
            let opposite = example.input.camera.opposite_end();
            let canonical = |p| if opposite { turn_point(p) } else { p };
            origins.extend(canonical(example.input.camera.position_m));
            if let Some(bounce) = &example.bounce_truth {
                let camera = &example.input.camera;
                for (j, detection) in example.input.rebound_range().enumerate() {
                    let row = i * tokens + example.input.detections.len() + j;
                    if bounce.outgoing_clean[detection] {
                        clean_out[row] = 1.;
                        depths[row] = crate::geometry::dot(
                            sub(bounce.outgoing_positions_m[detection], camera.position_m),
                            camera.ray(example.input.outgoing_detections[detection].pixel),
                        );
                    } else {
                        wrong_out[row] = 1.;
                    }
                }
            }
            let Some(truth) = &example.ray_truth else {
                continue;
            };
            if let Some(labels) = &truth.clean {
                for (j, &correct) in labels.iter().enumerate() {
                    let row = i * tokens + j;
                    if correct {
                        clean[row] = 1.;
                        depths[row] = truth.depth(&example.input, j).unwrap();
                    } else {
                        wrong[row] = 1.;
                    }
                }
            }
            let Some((start, end)) = spans[i] else {
                continue;
            };
            let covered: Vec<_> = truth
                .frames
                .iter()
                .zip(&truth.positions)
                .filter(|(frame, _)| (start..=end).contains(&frame.time_s))
                .collect();
            if covered.len() < 2 || end - start < MIN_SPAN_S {
                continue;
            }
            for (j, (frame, position)) in covered.iter().enumerate() {
                let row = i * frames + j;
                frame_basis[row * CONTROLS..(row + 1) * CONTROLS]
                    .copy_from_slice(&basis_at(frame.time_s, (start, end)));
                positions[row * 3..(row + 1) * 3].copy_from_slice(&canonical(**position));
                frame_mask[row] = 1.;
            }
            let (first, first_position) = covered[0];
            let (last, last_position) = covered[covered.len() - 1];
            first_basis[i * CONTROLS..(i + 1) * CONTROLS]
                .copy_from_slice(&basis_at(first.time_s, (start, end)));
            last_basis[i * CONTROLS..(i + 1) * CONTROLS]
                .copy_from_slice(&basis_at(last.time_s, (start, end)));
            displacement[i * 3..(i + 1) * 3]
                .copy_from_slice(&sub(canonical(*last_position), canonical(*first_position)));
            path_length[i] = covered
                .windows(2)
                .map(|w| norm(sub(*w[1].1, *w[0].1)))
                .sum();
            time_span[i] = last.time_s - first.time_s;
            curve_mask[i] = 1.;
        }
        let clean_count = clean.iter().filter(|&&v| v > 0.).count();
        let wrong_count = wrong.iter().filter(|&&v| v > 0.).count();
        let clean_out_count = clean_out.iter().filter(|&&v| v > 0.).count();
        let wrong_out_count = wrong_out.iter().filter(|&&v| v > 0.).count();
        let curves = curve_mask.iter().filter(|&&v| v > 0.).count();
        Self {
            motion,
            origins: tensor(origins, [n, 1, 3], device),
            depths: tensor(depths, [n, tokens], device),
            clean: tensor(clean, [n, tokens], device),
            wrong: tensor(wrong, [n, tokens], device),
            clean_count,
            wrong_count,
            rebound_labels: (clean_out_count + wrong_out_count > 0).then(|| {
                (
                    tensor(clean_out, [n, tokens], device),
                    tensor(wrong_out, [n, tokens], device),
                    clean_out_count,
                    wrong_out_count,
                )
            }),
            fit: FitGrid::new(examples, &spans, tokens, device),
            frame_basis: tensor(frame_basis, [n, frames, CONTROLS], device),
            positions: tensor(positions, [n, frames, 3], device),
            frame_mask: tensor(frame_mask, [n, frames], device),
            displacement: tensor(displacement, [n, 3], device),
            first_basis: tensor(first_basis, [n, 1, CONTROLS], device),
            last_basis: tensor(last_basis, [n, 1, CONTROLS], device),
            path_length: tensor(path_length, [n, 1], device),
            time_span: tensor(time_span, [n, 1], device),
            curve_mask: tensor(curve_mask, [n, 1], device),
            curves,
            bounce: BounceBatch::new(examples, tokens, device),
        }
    }

    fn absolute_depth_term(&self, depth: Tensor<2>) -> Tensor<1> {
        masked(
            huber((depth - self.depths.clone()) / DEPTH_SCALE_M),
            self.clean.clone(),
            self.clean_count.max(1),
        )
    }

    fn depth_motion_term(&self, depth: Tensor<2>) -> Tensor<1> {
        centered_depth_loss(depth - self.depths.clone(), self.clean.clone())
    }

    fn detection_terms(&self, ray: &RayPrediction) -> (Tensor<1>, Tensor<1>) {
        let good = masked(
            softplus(-ray.confidence_logit.clone(), 1.),
            self.clean.clone(),
            self.clean_count.max(1),
        );
        let bad = masked(
            softplus(ray.confidence_logit.clone(), 1.),
            self.wrong.clone(),
            self.wrong_count.max(1),
        );
        let classes = usize::from(self.clean_count > 0) + usize::from(self.wrong_count > 0);
        let mut depth = self.absolute_depth_term(ray.depth_m.clone());
        let mut confidence = (good + bad) / classes.max(1) as f32;
        if let Some((clean, wrong, n_clean, n_wrong)) = &self.rebound_labels {
            let good = masked(
                softplus(-ray.confidence_logit.clone(), 1.),
                clean.clone(),
                (*n_clean).max(1),
            );
            let bad = masked(
                softplus(ray.confidence_logit.clone(), 1.),
                wrong.clone(),
                (*n_wrong).max(1),
            );
            let classes = usize::from(*n_clean > 0) + usize::from(*n_wrong > 0);
            confidence = confidence + (good + bad) / classes as f32;
            depth = depth
                + masked(
                    huber((ray.depth_m.clone() - self.depths.clone()) / DEPTH_SCALE_M),
                    clean.clone(),
                    (*n_clean).max(1),
                );
        }
        (depth, confidence)
    }

    fn mean_curve_term(&self, loss: Tensor<2>) -> Tensor<1> {
        masked(loss, self.curve_mask.clone(), self.curves)
    }

    fn curve_loss(
        &self,
        controls: Tensor<3>,
        normalization: &Normalization,
        position: PositionObjective,
        acceleration_loss_weight: f32,
        mut terms: Option<&mut LossTerms>,
    ) -> Tensor<1> {
        let acceleration = (acceleration_loss_weight > 0.)
            .then(|| self.acceleration_term(controls.clone(), acceleration_loss_weight));
        let (position_loss, displacement_error, speed_error, _) =
            self.curve_inputs(controls, normalization, position, false);
        let displacement_loss = displacement_error * 0.1;
        let speed_loss = huber(speed_error);
        if let Some(terms) = &mut terms {
            for (term, loss) in [
                (DepthTerm::Position, &position_loss),
                (DepthTerm::Displacement, &displacement_loss),
                (DepthTerm::Speed, &speed_loss),
            ] {
                terms.push((term.name(), self.mean_curve_term(loss.clone().detach())));
            }
        }
        let flight = self.mean_curve_term(position_loss + displacement_loss + speed_loss);
        if let Some(acceleration) = acceleration {
            let acceleration = self.mean_curve_term(acceleration);
            record(&mut terms, DepthTerm::Acceleration.name(), &acceleration);
            flight + acceleration
        } else {
            flight
        }
    }

    fn acceleration_term(&self, controls: Tensor<3>, weight: f32) -> Tensor<2> {
        let residual = self.fit.vertical_acceleration_residual(controls);
        huber(residual / GRAVITY.abs()).mean_dim(1) * weight
    }

    fn position_term(
        &self,
        path: Tensor<3>,
        normalization: &Normalization,
        position: PositionObjective,
    ) -> Tensor<2> {
        position.per_view(
            path - self.positions.clone(),
            normalization.position_scale,
            self.frame_mask.clone(),
        )
    }

    fn curve_inputs(
        &self,
        controls: Tensor<3>,
        normalization: &Normalization,
        position: PositionObjective,
        keep_displacement: bool,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Option<Tensor<2>>) {
        let [n, frames, _] = self.positions.dims();
        let path = evaluate_basis(&self.frame_basis, controls.clone()) + self.origins.clone();
        let mean_position = self.position_term(path.clone(), normalization, position);
        let displacement = evaluate_basis(&self.last_basis, controls.clone())
            - evaluate_basis(&self.first_basis, controls);
        let predicted_displacement =
            keep_displacement.then(|| displacement.clone().squeeze_dim::<2>(1));
        let displacement_error = vector_distance(
            displacement.squeeze_dim::<2>(1) - self.displacement.clone(),
            1,
        );
        let delta = path.clone().narrow(1, 1, frames - 1) - path.narrow(1, 0, frames - 1);
        let length = (vector_distance(delta, 2).reshape([n, frames - 1])
            * self.frame_mask.clone().narrow(1, 1, frames - 1))
        .sum_dim(1);
        let speed_error = (length - self.path_length.clone()) * 3.6
            / (self.time_span.clone() * normalization.speed_scale);
        (
            mean_position,
            displacement_error,
            speed_error,
            predicted_displacement,
        )
    }
}

fn vector_distance<const D: usize>(delta: Tensor<D>, dim: usize) -> Tensor<D> {
    (delta.square().sum_dim(dim) + 1.0e-12).sqrt() - 1.0e-6
}

fn endpoint_errors(path: &Tensor<3>, target: &Tensor<3>) -> (Tensor<2>, Tensor<2>) {
    let last = path.dims()[1] - 1;
    let start = path.clone().narrow(1, 0, 1);
    let truth_start = target.clone().narrow(1, 0, 1);
    let displacement = path.clone().narrow(1, last, 1) - start.clone();
    let truth_displacement = target.clone().narrow(1, last, 1) - truth_start.clone();
    let distance = |error: Tensor<3>| {
        let squared = error.square().sum_dim(2).squeeze_dim::<2>(2);
        // The Euclidean norm is exact, with a zero subgradient at coincident endpoints.
        let zero = squared.clone().equal_elem(0.0);
        squared
            .mask_fill(zero.clone(), 1.0)
            .sqrt()
            .mask_fill(zero, 0.0)
    };
    (
        distance(start - truth_start),
        distance(displacement - truth_displacement),
    )
}

pub fn huber<const D: usize>(error: Tensor<D>) -> Tensor<D> {
    let magnitude = error.abs();
    let quadratic = magnitude.clone().clamp_max(1.0);
    quadratic.clone().square() * 0.5 + magnitude - quadratic
}

fn masked(loss: Tensor<2>, mask: Tensor<2>, count: usize) -> Tensor<1> {
    (loss * mask).sum() / count as f32
}

fn centered_depth_loss(error: Tensor<2>, clean: Tensor<2>) -> Tensor<1> {
    let counts = clean.clone().sum_dim(1);
    let eligible = counts.clone().greater_equal_scalar(2.).float();
    let denominator = counts.clamp_min(1.);
    // Centering the depth error is equivalent to subtracting both clean-depth means.
    let bias = (error.clone() * clean.clone()).sum_dim(1) / denominator.clone();
    let per_view = (huber((error - bias) / DEPTH_SCALE_M) * clean).sum_dim(1) / denominator;
    (per_view * eligible.clone()).sum() / eligible.sum().clamp_min(1.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::values;
    use rand::SeedableRng;

    #[test]
    fn marked_rebound_preserves_the_incoming_encoder_outputs() {
        use crate::data::{BounceMark, Detection, ShotInput};
        let device = Device::cuda(0);
        let camera = crate::geometry::camera_pair(
            1,
            true,
            false,
            &mut rand_chacha::ChaCha8Rng::seed_from_u64(731),
        )
        .0;
        let incoming = (0..16)
            .map(|i| Detection {
                time_s: i as f32 / 60.,
                pixel: [920. + 2. * i as f32, 520.],
            })
            .collect();
        let mut input = ShotInput {
            duration_s: 0.26,
            camera,
            detections: incoming,
            bounce: Some(BounceMark {
                time_s: 0.27,
                sigma_s: 0.01,
                half_interval_s: None,
            }),
            outgoing_detections: vec![],
            pre_contact: None,
            score_frames: vec![],
        };
        let model =
            ShotModel::with_ray_inputs(FlightKind::RaySpline, RayInputs::Geometry, &device).valid();
        let predict = |input| {
            model.forward(&Batch::with_ray_inputs(
                &[Example::observations(input)],
                FlightKind::RaySpline,
                RayInputs::Geometry,
                &device,
            ))
        };
        let masked = predict(input.clone());
        input.outgoing_detections = (1..=7)
            .map(|i| Detection {
                time_s: 0.27 + i as f32 / 60.,
                pixel: [952. + 2. * i as f32, 520. - i as f32],
            })
            .collect();
        let marked = predict(input);
        for (a, b) in [
            (masked.spin, marked.spin),
            (masked.stroke_logits, marked.stroke_logits),
            (masked.ray.unwrap().depth_m, marked.ray.unwrap().depth_m),
        ] {
            for (a, b) in values(a).into_iter().zip(values(b)) {
                assert!(
                    (a - b).abs() < 2e-4,
                    "rebound changed the independent incoming tokens: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn meter_position_huber_is_axis_symmetric_and_has_unit_tail_slope() {
        let device = Device::cuda(0).autodiff();
        let objective = PositionObjective {
            position_loss: PositionLoss::MeterHuber,
            ..PositionObjective::default()
        };
        for (miss, loss, slope) in [(0.5, 0.125, 0.5), (1., 0.5, 1.), (-2., 1.5, -1.)] {
            let error = tensor(
                vec![miss, 0., 0., 0., miss, 0., 0., 0., miss],
                [3, 1, 3],
                &device,
            )
            .require_grad();
            let per_view = objective.per_view(
                error.clone(),
                [5.26, 2.10, 2.29],
                Tensor::ones([3, 1], &device),
            );
            let losses = values(per_view.clone());
            assert_eq!(losses, vec![losses[0]; 3]);
            assert!((losses[0] - loss / 3.).abs() <= 1e-7);
            let gradient = values(error.grad(&per_view.sum().backward()).unwrap());
            assert_eq!(
                gradient,
                vec![
                    gradient[0],
                    0.,
                    0.,
                    0.,
                    gradient[0],
                    0.,
                    0.,
                    0.,
                    gradient[0]
                ]
            );
            assert!((gradient[0] - slope / 3.).abs() <= 1e-7);
        }
    }

    #[test]
    fn meter_position_huber_ignores_padding_and_weights_views_equally() {
        let device = Device::cuda(0).autodiff();
        let objective = PositionObjective {
            position_loss: PositionLoss::MeterHuber,
            ..PositionObjective::default()
        };
        let error = tensor(
            vec![
                1., 0., 0., 10., 20., 30., // one real frame and arbitrary padding
                1., 0., 0., 1., 0., 0., // two real frames
                0., 0., 0., -10., -20., -30., // perfect prediction at the target
                12., 13., 14., 25., 26., 27., // ineligible view
            ],
            [4, 2, 3],
            &device,
        )
        .require_grad();
        let per_view = objective.per_view(
            error.clone(),
            [5.26, 2.10, 2.29],
            tensor(vec![1., 0., 1., 1., 1., 0., 0., 0.], [4, 2], &device),
        );
        let losses = values(per_view.clone());
        assert_eq!(losses, vec![losses[0], losses[0], 0., 0.]);
        assert!((losses[0] - 1. / 6.).abs() <= 1e-7);
        let loss = masked(per_view, tensor(vec![1., 1., 1., 0.], [4, 1], &device), 3);
        assert!((loss.clone().into_scalar::<f32>() - 1. / 9.).abs() <= 1e-7);
        let gradient = values(error.grad(&loss.backward()).unwrap());
        for (index, gradient) in gradient.into_iter().enumerate() {
            let expected = match index {
                0 => 1. / 9.,
                6 | 9 => 1. / 18.,
                _ => 0.,
            };
            assert!(
                (gradient - expected).abs() <= 1e-7,
                "position gradient {index}"
            );
        }
    }

    #[test]
    fn geometry_inputs_ignore_contact_clock_and_shot_duration() {
        let device = Device::cuda(0);
        let camera = crate::geometry::Camera {
            position_m: [30., 5.5, 2.],
            world_to_camera: [[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]],
            focal_px: [1600.; 2],
            principal_px: [960., 544.],
            image_size_px: [1920., 1088.],
        };
        let make = |origin: f32, duration_s| Example {
            render_camera: None,
            id: String::new(),
            input: crate::data::ShotInput {
                bounce: None,
                outgoing_detections: vec![],
                duration_s,
                camera: camera.clone(),
                detections: [0.1875, 0.25, 0.375]
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| crate::data::Detection {
                        time_s: t + origin,
                        pixel: [960. + i as f32 * 4., 544.],
                    })
                    .collect(),
                pre_contact: None,
                score_frames: vec![],
            },
            path: None,
            spin: None,
            stroke: None,
            region: 0,
            missing_count: 0,
            wrong_track: false,
            bounce_truth: None,
            ray_truth: None,
        };
        let encode = |example| {
            Batch::with_ray_inputs(
                &[example],
                FlightKind::RaySpline,
                RayInputs::Geometry,
                &device,
            )
        };
        let a = encode(make(0., 0.75));
        let b = encode(make(0.125, 1.5));
        assert_eq!(a.camera.dims(), [1, 3]);
        assert_eq!(values(a.camera), values(b.camera));
        assert_eq!(values(a.times), values(b.times));
        assert_eq!(values(a.ray.unwrap().motion), values(b.ray.unwrap().motion));
    }

    #[test]
    fn centered_depth_scores_motion_and_averages_eligible_views_equally() {
        let device = Device::cuda(0).autodiff();
        let depth_error = tensor(
            vec![
                -6., 0., 6., 99., 2., 2., 99., -99., 77., 22., 33., 44., 42., 43., 44., 45.,
            ],
            [4, 4],
            &device,
        )
        .require_grad();
        let clean = tensor(
            vec![
                1., 1., 1., 0., 1., 1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.,
            ],
            [4, 4],
            &device,
        );
        let loss = centered_depth_loss(depth_error.clone(), clean);
        assert!((loss.clone().into_scalar::<f32>() - 0.7 / 3.).abs() < 1e-6);
        let gradient = values(depth_error.grad(&loss.backward()).unwrap());
        assert!(gradient[0] < 0. && gradient[2] > 0.);
        assert!(gradient[..3].iter().sum::<f32>().abs() < 1e-6);
        assert!(gradient[3..].iter().all(|g| g.abs() < 1e-6));
    }

    #[test]
    fn endpoint_errors_keep_direction_and_backpropagate_at_zero() {
        let device = Device::cuda(0).autodiff();
        let target = tensor(
            vec![0., 0., 0., 3., 4., 0., 0., 0., 0., 3., 4., 0.],
            [2, 2, 3],
            &device,
        );
        let path = tensor(
            vec![0., 0., 2., -3., -4., 2., 0., 0., 0., 3., 4., 0.],
            [2, 2, 3],
            &device,
        )
        .require_grad();
        let (start, displacement) = endpoint_errors(&path, &target);
        assert_eq!(values(start.clone()), vec![2., 0.]);
        assert_eq!(values(displacement.clone()), vec![10., 0.]);
        let backward = (start.sum() + displacement.sum()).backward();
        let gradient = values(path.grad(&backward).unwrap());
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert_eq!(gradient[6..], [0.; 6]);
    }
}
