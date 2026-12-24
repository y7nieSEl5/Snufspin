use burn::prelude::*;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::geometry::{Vec3, add, norm, scale, sub};

pub const STEPS: usize = 48;
pub const NODES: usize = STEPS + 1;
pub const DRAG: f32 = 0.044_888_824;
pub const GRAVITY: f32 = -9.80665;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum FlightKind {
    Drag,
    Spline,
    RaySpline,
}

impl FlightKind {
    pub fn parameters(self) -> usize {
        match self {
            Self::Drag => 6,
            Self::Spline => 18,
            Self::RaySpline => unreachable!("the ray spline predicts one depth per detection"),
        }
    }
}

pub fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

pub fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .expect("FP32 tensor")
}

fn acceleration(v: Tensor<2>, gravity: &Tensor<2>) -> Tensor<2> {
    let speed = (v.clone().square().sum_dim(1) + 1.0e-12).sqrt();
    gravity.clone() - v * speed * DRAG
}

fn drag(parameters: Tensor<2>, duration: Tensor<2>) -> (Tensor<3>, Tensor<3>) {
    let step = duration / STEPS as f32;
    let half = step.clone() * 0.5;
    let sixth = step.clone() / 6.0;
    let gravity = tensor(vec![0.0, 0.0, GRAVITY], [1, 3], &parameters.device());
    let mut p = parameters.clone().narrow(1, 0, 3);
    let mut v = parameters.narrow(1, 3, 3);
    let mut positions = vec![p.clone()];
    let mut velocities = vec![v.clone()];
    for _ in 0..STEPS {
        let a1 = acceleration(v.clone(), &gravity);
        let v2 = v.clone() + a1.clone() * half.clone();
        let a2 = acceleration(v2.clone(), &gravity);
        let v3 = v.clone() + a2.clone() * half.clone();
        let a3 = acceleration(v3.clone(), &gravity);
        let v4 = v.clone() + a3.clone() * step.clone();
        let a4 = acceleration(v4.clone(), &gravity);
        p = p + (v.clone() + (v2 + v3) * 2.0 + v4) * sixth.clone();
        v = v + (a1 + (a2 + a3) * 2.0 + a4) * sixth.clone();
        positions.push(p.clone());
        velocities.push(v.clone());
    }
    (
        Tensor::<2>::stack::<3>(positions, 1),
        Tensor::<2>::stack::<3>(velocities, 1),
    )
}

pub const SPLINE_KNOTS: [f64; 10] = [0., 0., 0., 0., 1. / 3., 2. / 3., 1., 1., 1., 1.];

pub fn spline_basis(u: f32) -> ([f32; 6], [f32; 6]) {
    let knots = SPLINE_KNOTS.map(|knot| knot as f32);
    let t = u.min(1.0 - f32::EPSILON / 2.0);
    let mut lower: [f32; 9] = std::array::from_fn(|i| {
        if t >= knots[i] && t < knots[i + 1] {
            1.0
        } else {
            0.0
        }
    });
    for degree in 1..=2 {
        lower = std::array::from_fn(|i| {
            if i + degree + 1 >= knots.len() {
                return 0.0;
            }
            let left = knots[i + degree] - knots[i];
            let right = knots[i + degree + 1] - knots[i + 1];
            let first = if left > 0.0 {
                (t - knots[i]) / left * lower[i]
            } else {
                0.0
            };
            let second = if right > 0.0 {
                (knots[i + degree + 1] - t) / right * lower[i + 1]
            } else {
                0.0
            };
            first + second
        });
    }
    let mut b = [0.0; 6];
    let mut derivative = [0.0; 6];
    for i in 0..6 {
        let left = knots[i + 3] - knots[i];
        let right = knots[i + 4] - knots[i + 1];
        let a = if left > 0.0 { lower[i] / left } else { 0.0 };
        let c = if right > 0.0 {
            lower[i + 1] / right
        } else {
            0.0
        };
        b[i] = (t - knots[i]) * a + (knots[i + 4] - t) * c;
        derivative[i] = 3.0 * (a - c);
    }
    if u == 1.0 {
        b = [0., 0., 0., 0., 0., 1.];
    }
    (b, derivative)
}

fn spline(parameters: Tensor<2>, duration: Tensor<2>) -> (Tensor<3>, Tensor<3>) {
    let device = parameters.device();
    let count = parameters.dims()[0];
    let (basis, derivative): (Vec<_>, Vec<_>) = (0..NODES)
        .map(|i| spline_basis(i as f32 / STEPS as f32))
        .unzip();
    let basis = tensor(
        basis.into_iter().flatten().collect(),
        [1, NODES, 6, 1],
        &device,
    );
    let derivative = tensor(
        derivative.into_iter().flatten().collect(),
        [1, NODES, 6, 1],
        &device,
    );
    let control = parameters.reshape([count, 1, 6, 3]);
    // A six-term reduction keeps the decoder FP32 on GPUs with reduced-precision GEMM.
    let positions = (basis * control.clone())
        .sum_dim(2)
        .reshape([count, NODES, 3]);
    let velocities = (derivative * control).sum_dim(2).reshape([count, NODES, 3]);
    (positions, velocities / duration.reshape([count, 1, 1]))
}

pub fn decode(
    kind: FlightKind,
    parameters: Tensor<2>,
    duration: Tensor<2>,
) -> (Tensor<3>, Tensor<3>) {
    match kind {
        FlightKind::Drag => drag(parameters, duration),
        FlightKind::Spline => spline(parameters, duration),
        FlightKind::RaySpline => unreachable!("the ray spline is fitted from 3D candidates"),
    }
}

/// Overlap of each piecewise-linear path segment with the observed time span.
pub fn speed_weights(duration: f32, start: f32, end: f32) -> [f32; STEPS] {
    let step = duration / STEPS as f32;
    std::array::from_fn(|i| {
        let left = i as f32 * step;
        let right = (i + 1) as f32 * step;
        (end.min(right) - start.max(left)).max(0.0) / step
    })
}

pub fn speeds(path: Tensor<3>, weights: Tensor<2>, span: Tensor<2>) -> Tensor<2> {
    let count = path.dims()[0];
    let delta = path.clone().narrow(1, 1, STEPS) - path.narrow(1, 0, STEPS);
    let lengths = (delta.square().sum_dim(2).reshape([count, STEPS]) + 1.0e-12).sqrt() - 1.0e-6;
    (lengths * weights).sum_dim(1) * 3.6 / span
}

pub fn speed_from_nodes(nodes: &[Vec3], duration: f32, start: f32, end: f32) -> f32 {
    let length: f32 = speed_weights(duration, start, end)
        .into_iter()
        .zip(nodes.windows(2))
        .map(|(w, p)| w * norm(sub(p[1], p[0])))
        .sum();
    3.6 * length / (end - start)
}

/// Hermite interpolation of the decoded path using its endpoint velocities.
pub fn sample_node_path(
    nodes: &[Vec3],
    velocity: &[Vec3],
    duration: f32,
    time: f32,
) -> (Vec3, Vec3) {
    let step = duration / STEPS as f32;
    let coordinate = (time / step).clamp(0.0, STEPS as f32);
    let i = (coordinate as usize).min(STEPS - 1);
    let t = coordinate - i as f32;
    let t2 = t * t;
    let t3 = t2 * t;
    let p = add(
        add(
            scale(nodes[i], 2.0 * t3 - 3.0 * t2 + 1.0),
            scale(nodes[i + 1], -2.0 * t3 + 3.0 * t2),
        ),
        add(
            scale(velocity[i], step * (t3 - 2.0 * t2 + t)),
            scale(velocity[i + 1], step * (t3 - t2)),
        ),
    );
    let v = add(
        scale(sub(nodes[i], nodes[i + 1]), (6.0 * t2 - 6.0 * t) / step),
        add(
            scale(velocity[i], 3.0 * t2 - 4.0 * t + 1.0),
            scale(velocity[i + 1], 3.0 * t2 - 2.0 * t),
        ),
    );
    (p, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_speed_clips_partial_segments() {
        let path: Vec<_> = (0..NODES)
            .map(|i| [i as f32 * 12.0 / STEPS as f32, 4.0, 2.0])
            .collect();
        let speed = speed_from_nodes(&path, 2.0, 0.137, 1.701);
        assert!((speed - 21.6).abs() < 0.0001);
        assert_eq!(speed_weights(2.0, 0.137, 1.701)[0], 0.0);
    }
}
