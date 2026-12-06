use anyhow::{Result, ensure};
use burn::{
    module::Param,
    nn::{
        Initializer, Linear, LinearConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    prelude::*,
    tensor::activation::{gelu, log_softmax},
};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::{
    data::{CONTEXT_WIDTH, Example, STROKES, ShotRecord, TIME_WIDTH, time_features},
    geometry::{Vec3, turn_direction, turn_point},
    motion::{FlightKind, NODES, STEPS, decode, speed_from_nodes, speed_weights, speeds, tensor},
};

const WIDTH: usize = 96;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum FlightObjective {
    #[default]
    Current,
    StartDisplacement,
}

#[derive(Module, Debug)]
pub struct ShotModel {
    ray: Linear,
    time: Linear,
    camera: Linear,
    shot_token: Param<Tensor<3>>,
    encoder: TransformerEncoder,
    flight: Linear,
    spin: Linear,
    stroke_hidden: Linear,
    stroke: Linear,
}

pub struct Prediction {
    pub flight: Tensor<2>,
    pub spin: Tensor<2>,
    pub stroke_logits: Tensor<2>,
}

impl ShotModel {
    pub fn new(kind: FlightKind, device: &Device) -> Self {
        Self {
            ray: LinearConfig::new(3, WIDTH).init(device),
            time: LinearConfig::new(TIME_WIDTH, WIDTH).init(device),
            camera: LinearConfig::new(4, WIDTH).init(device),
            shot_token: Initializer::Normal {
                mean: 0.,
                std: 0.02,
            }
            .init([1, 1, WIDTH], device),
            encoder: TransformerEncoderConfig::new(WIDTH, 192, 4, 3)
                .with_dropout(0.1)
                .init(device),
            flight: LinearConfig::new(WIDTH, kind.parameters()).init(device),
            spin: LinearConfig::new(WIDTH, 2).init(device),
            stroke_hidden: LinearConfig::new(WIDTH + CONTEXT_WIDTH, 48).init(device),
            stroke: LinearConfig::new(48, STROKES.len()).init(device),
        }
    }

    pub fn forward(&self, batch: &Batch) -> Prediction {
        let count = batch.durations.dims()[0];
        let observations =
            self.ray.forward(batch.rays.clone()) + self.time.forward(batch.times.clone());
        let query = self.shot_token.val()
            + self
                .camera
                .forward(batch.camera.clone())
                .reshape([count, 1, WIDTH]);
        let tokens = Tensor::cat(vec![query, observations], 1);
        let shot = self
            .encoder
            .forward(TransformerEncoderInput::new(tokens).mask_pad(batch.padding.clone()))
            .narrow(1, 0, 1)
            .reshape([count, WIDTH]);
        let stroke_features = Tensor::cat(vec![shot.clone(), batch.context.clone()], 1);
        Prediction {
            flight: self.flight.forward(shot.clone()),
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
    pub fn fit(records: &[&ShotRecord]) -> Result<Self> {
        let (mut position, mut velocity, mut speed, mut spin) = (
            Moments::<3>::new(),
            Moments::<3>::new(),
            Moments::<1>::new(),
            Moments::<2>::new(),
        );
        for record in records {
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
                }
                for v in velocities {
                    velocity.add(if opposite { turn_direction(v) } else { v });
                }
            }
            if let Some(label) = record.spin_rad_s {
                spin.add(label);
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
}

impl Batch {
    pub fn set_encoded_duration(&mut self, duration_s: f32) {
        let [count, _] = self.camera.dims();
        let device = self.camera.device();
        let feature = Tensor::full([count, 1], duration_s / 2.0, &device);
        self.camera = self.camera.clone().slice_assign([0..count, 3..4], feature);
    }

    pub fn new(examples: &[Example], device: &Device) -> Self {
        let n = examples.len();
        let tokens = examples
            .iter()
            .map(|ex| ex.input.detections.len())
            .max()
            .unwrap()
            .div_ceil(16)
            * 16;
        let mut rays = vec![0.; n * tokens * 3];
        let mut times = vec![0.; n * tokens * TIME_WIDTH];
        let mut padding = vec![true; n * (tokens + 1)];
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
            let [x, y, z] = camera.position_m;
            cameras.extend([x / 30., y / 12., z / 4., duration / 2.]);
            context.extend(input.context(&camera));
            durations.push(duration);
            padding[i * (tokens + 1)] = false;
            for (j, detection) in input.detections.iter().enumerate() {
                let row = i * tokens + j;
                rays[row * 3..row * 3 + 3].copy_from_slice(&camera.ray(detection.pixel));
                times[row * TIME_WIDTH..(row + 1) * TIME_WIDTH]
                    .copy_from_slice(&time_features(detection.time_s));
                padding[i * (tokens + 1) + j + 1] = false;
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
        Self {
            rays: tensor(rays, [n, tokens, 3], device),
            times: tensor(times, [n, tokens, TIME_WIDTH], device),
            camera: tensor(cameras, [n, 4], device),
            context: tensor(context, [n, CONTEXT_WIDTH], device),
            padding: Tensor::from_data(TensorData::new(padding, [n, tokens + 1]), device),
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
        }
    }

    pub fn flight_loss(
        &self,
        flight: Tensor<2>,
        kind: FlightKind,
        normalization: &Normalization,
        objective: FlightObjective,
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
            let p = tensor(normalization.position_scale.to_vec(), [1, 1, 3], &device);
            let v = tensor(normalization.velocity_scale.to_vec(), [1, 1, 3], &device);
            let robust = |error: Tensor<3>| huber(error).mean_dim(2).mean_dim(1).reshape([n, 1]);
            total = total
                + masked(
                    robust((path.clone() - self.positions.clone()) / p)
                        + robust((velocity - self.velocities.clone()) / v),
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

    pub fn loss(
        &self,
        prediction: Prediction,
        kind: FlightKind,
        normalization: &Normalization,
        joint: bool,
        objective: FlightObjective,
    ) -> Tensor<1> {
        let mut total = self.flight_loss(prediction.flight, kind, normalization, objective);
        if joint && self.counts[2] > 0 {
            let scale = tensor(
                normalization.spin_scale.to_vec(),
                [1, 2],
                &self.durations.device(),
            );
            let error = (normalization.spin(prediction.spin) - self.spin.clone()) / scale;
            total = total
                + masked(
                    huber(error).mean_dim(1),
                    self.spin_mask.clone(),
                    self.counts[2],
                );
        }
        if joint && self.counts[3] > 0 {
            total = total
                + masked(
                    -log_softmax(prediction.stroke_logits, 1).gather(1, self.stroke.clone()),
                    self.stroke_mask.clone(),
                    self.counts[3],
                );
        }
        total
    }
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

fn huber<const D: usize>(error: Tensor<D>) -> Tensor<D> {
    let magnitude = error.abs();
    let quadratic = magnitude.clone().clamp_max(1.0);
    quadratic.clone().square() * 0.5 + magnitude - quadratic
}

fn masked(loss: Tensor<2>, mask: Tensor<2>, count: usize) -> Tensor<1> {
    (loss * mask).sum() / count as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::values;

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
