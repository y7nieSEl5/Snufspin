//! One weighted QR factorization for two clamped cubic arcs with shared contact.

use anyhow::{Result, ensure};
use burn::prelude::*;
use snufspin_shot::physics::BALL_RADIUS_M;

use crate::{
    data::Detection,
    geometry::{Camera, Vec3},
    motion::{spline_basis, tensor, values},
    ray_spline::{
        CONTROLS as ARC_CONTROLS, Span, basis_at, jerk_rows, least_squares, physics_rows,
    },
};

pub(crate) const CONTROLS: usize = 2 * ARC_CONTROLS - 1;
const SHARED: usize = ARC_CONTROLS - 1;
const JERK: f32 = 1.0e-7;
const COURT_WEIGHT: f32 = 0.25;
pub(crate) type ArcSpans = [Option<Span>; 2];
pub(crate) type Controls = [Vec3; CONTROLS];

fn embed(row: [f32; ARC_CONTROLS], arc: usize) -> [f32; CONTROLS] {
    let mut result = [0.0; CONTROLS];
    result[arc * SHARED..arc * SHARED + ARC_CONTROLS].copy_from_slice(&row);
    result
}

pub(crate) fn position_row(t: f32, span: Span, arc: usize) -> [f32; CONTROLS] {
    embed(basis_at(t, span), arc)
}

pub(crate) fn velocity_row(t: f32, span: Span, arc: usize) -> [f32; CONTROLS] {
    let dt = span.1 - span.0;
    let (_, derivative) = spline_basis(((t - span.0) / dt).clamp(0.0, 1.0));
    embed(derivative.map(|x| x / dt), arc)
}

pub(crate) fn force_rows(span: Span, arc: usize) -> [([f32; CONTROLS], [f32; CONTROLS]); 6] {
    let dt = span.1 - span.0;
    physics_rows().map(|(v, a)| {
        (
            embed(v.map(|x| x / dt), arc),
            embed(a.map(|x| x / dt.powi(2)), arc),
        )
    })
}

pub(crate) struct TwoArcFitGrid {
    design: Tensor<3>,
    mask: Tensor<2>,
    regularization: Tensor<3>,
    contact_row: Tensor<3>,
    contact_z: Tensor<3>,
}

impl TwoArcFitGrid {
    pub(crate) fn new<'a>(
        clips: impl IntoIterator<Item = (&'a [Detection], &'a Camera, ArcSpans)>,
        count: usize,
        tokens: usize,
        device: &Device,
    ) -> Self {
        let mut design = vec![0.0; count * tokens * CONTROLS];
        let mut mask = vec![0.0; count * tokens];
        let mut penalties = Vec::with_capacity(count * (6 + CONTROLS) * CONTROLS);
        let mut contacts = vec![0.0; count * CONTROLS];
        let mut heights = Vec::with_capacity(count);
        for (i, (detections, camera, spans)) in clips.into_iter().enumerate() {
            for (j, d) in detections.iter().enumerate() {
                for (arc, span) in spans.into_iter().enumerate() {
                    if let Some(span) = span
                        && (span.0..=span.1).contains(&d.time_s)
                    {
                        let k = (i * tokens + j) * CONTROLS;
                        design[k..k + CONTROLS].copy_from_slice(&position_row(d.time_s, span, arc));
                        mask[i * tokens + j] = 1.0;
                        break;
                    }
                }
            }
            for (arc, span) in spans.into_iter().enumerate() {
                let scale = span.map_or(0.0, |(a, b)| (JERK / (b - a).powi(5)).sqrt());
                for row in jerk_rows() {
                    penalties.extend(embed(row.map(|v| v * scale), arc));
                }
            }
            // The unused five columns of a one-arc clip have only a zero-target ridge.
            for column in 0..CONTROLS {
                penalties.extend((0..CONTROLS).map(|j| if j == column { 1e-3 } else { 0.0 }));
            }
            if spans[1].is_some() {
                contacts[i * CONTROLS + SHARED] = COURT_WEIGHT.sqrt();
            }
            heights.push(BALL_RADIUS_M as f32 - camera.position_m[2]);
        }
        Self {
            design: tensor(design, [count, tokens, CONTROLS], device),
            mask: tensor(mask, [count, tokens], device),
            regularization: tensor(penalties, [count, 6 + CONTROLS, CONTROLS], device),
            contact_row: tensor(contacts, [count, 1, CONTROLS], device),
            contact_z: tensor(heights, [count, 1, 1], device),
        }
    }

    /// Fit camera-relative XYZ targets. The two systems share all data and jerk
    /// rows. Only Z receives the soft court row. Both systems run in one QR batch.
    pub(crate) fn solve(&self, targets: Tensor<3>, weights: Tensor<2>) -> Tensor<3> {
        let device = targets.device();
        let [count, tokens, _] = targets.dims();
        let weights = weights * self.mask.clone();
        let weights = weights.clone() / weights.sum_dim(1).clamp_min(1e-8);
        let weights = weights.reshape([count, tokens, 1]);
        let origin = (targets.clone() * weights.clone()).sum_dim(1);
        let scale = (weights + 1e-20).sqrt();
        let matrix = Tensor::cat(
            vec![
                self.design.clone() * scale.clone(),
                self.regularization.clone(),
            ],
            1,
        );
        let rhs = Tensor::cat(
            vec![
                (targets - origin.clone()) * scale,
                Tensor::zeros([count, 6 + CONTROLS, 3], &device),
            ],
            1,
        );
        let court_z = (self.contact_z.clone() - origin.clone().narrow(2, 2, 1))
            * self.contact_row.clone().narrow(2, SHARED, 1);
        let matrix_xy = Tensor::cat(
            vec![matrix.clone(), Tensor::zeros_like(&self.contact_row)],
            1,
        );
        let matrix_z = Tensor::cat(vec![matrix, self.contact_row.clone()], 1);
        let rhs_xy = Tensor::cat(
            vec![
                rhs.clone().narrow(2, 0, 2),
                Tensor::zeros([count, 1, 2], &device),
            ],
            1,
        );
        let z = rhs.narrow(2, 2, 1);
        let rhs_z = Tensor::cat(
            vec![
                Tensor::cat(vec![z.clone(), Tensor::zeros_like(&z)], 2),
                Tensor::cat(vec![court_z, Tensor::zeros([count, 1, 1], &device)], 2),
            ],
            1,
        );
        let fit = least_squares(
            Tensor::cat(vec![matrix_xy, matrix_z], 0),
            Tensor::cat(vec![rhs_xy, rhs_z], 0),
        );
        Tensor::cat(
            vec![
                fit.clone().narrow(0, 0, count),
                fit.narrow(0, count, count).narrow(2, 0, 1),
            ],
            2,
        ) + origin
    }
}

pub(crate) fn verify(device: &Device) -> Result<()> {
    const N: usize = 128;
    const TOKENS: usize = 32;
    let camera = crate::geometry::look_at([30.0, 5.0, 2.1], [10.0, 5.0, 1.0], 1200.0);
    let clips: Vec<_> = (0..N)
        .map(|i| {
            let step = if i % 4 == 0 { 1. / 30. } else { 1. / 60. };
            let n = 19 + i % 9;
            let times: Vec<_> = (0..n)
                .map(|j| Detection {
                    time_s: (j as f32 + 0.31) * step,
                    pixel: [1., 1.],
                })
                .collect();
            let end = times.last().unwrap().time_s;
            let bounce = 12.8 * step;
            let spans = if i % 4 == 0 {
                [Some((0., end)), None]
            } else {
                [Some((0., bounce)), Some((bounce, end))]
            };
            (times, spans)
        })
        .collect();
    let depth: Vec<_> = (0..N * TOKENS * 3)
        .map(|i| 4. + (i as f32 / 137.0).sin() + (i as f32 / 58.0).cos() * 0.21)
        .collect();
    let weights: Vec<_> = (0..N * TOKENS)
        .map(|i| 0.3 + 0.05 * (i % 11) as f32)
        .collect();
    let evaluate = |input: Vec<f32>, dev: &Device, grad: bool| {
        let target = tensor(input, [N, TOKENS, 3], dev);
        let target = if grad { target.require_grad() } else { target };
        let grid = TwoArcFitGrid::new(
            clips.iter().map(|(d, s)| (d.as_slice(), &camera, *s)),
            N,
            TOKENS,
            dev,
        );
        let w = tensor(weights.clone(), [N, TOKENS], dev);
        let loss = grid
            .solve(target.clone(), w)
            .square()
            .mean_dim(2)
            .mean_dim(1)
            .reshape([N]);
        (target, loss)
    };
    let backward = || {
        let dev = device.clone().autodiff();
        let (target, loss) = evaluate(depth.clone(), &dev, true);
        let value = values(loss.clone());
        let gradient = loss.sum().backward();
        (value, values(target.grad(&gradient).unwrap()))
    };
    let (loss, grad) = backward();
    for _ in 0..2 {
        let next = backward();
        ensure!(
            loss == next.0 && grad == next.1,
            "coupled QR backward is nondeterministic"
        );
    }
    ensure!(
        loss.iter().chain(&grad).all(|x| x.is_finite()),
        "coupled QR returned nonfinite values"
    );
    for (i, (points, _)) in clips.iter().enumerate() {
        let padded = (i * TOKENS + points.len()) * 3..(i + 1) * TOKENS * 3;
        ensure!(
            grad[padded].iter().all(|g| *g == 0.),
            "padded coupled QR row has a gradient"
        );
    }
    let direction: Vec<_> = (0..depth.len())
        .map(|i| ((i % 251) as f32 / 11.).sin() * 0.5)
        .collect();
    let dx = 0.02;
    let perturb = |step| {
        depth
            .iter()
            .zip(&direction)
            .map(|(x, d)| x + step * d)
            .collect()
    };
    let lo = values(evaluate(perturb(-dx), device, false).1);
    let hi = values(evaluate(perturb(dx), device, false).1);
    let mut max_error = 0.0_f32;
    for i in 0..N {
        let row = i * TOKENS * 3..(i + 1) * TOKENS * 3;
        let fd = (hi[i] - lo[i]) / (2. * dx);
        let ad: f32 = grad[row.clone()]
            .iter()
            .zip(&direction[row])
            .map(|(g, d)| g * d)
            .sum();
        max_error = max_error.max((ad - fd).abs());
        ensure!(
            (ad - fd).abs() < 0.002 + 0.01 * fd.abs(),
            "coupled QR gradient row {i}: AD {ad}, FD {fd}"
        );
    }
    println!(
        "coupled QR batch=128: deterministic, masked gradients zero, max finite-difference discrepancy {max_error:.6}"
    );
    Ok(())
}
