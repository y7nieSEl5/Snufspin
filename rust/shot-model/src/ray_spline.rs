use anyhow::{Result, ensure};
use burn::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    data::{Detection, Example, RayTruth, ScoreFrame, ShotInput},
    geometry::{Camera, Vec3, norm, sub},
    model::{Batch, Normalization},
    motion::{DRAG, FlightKind, GRAVITY, SPLINE_KNOTS, spline_basis, tensor, values},
};

pub const CONTROLS: usize = 6;
const RIDGE_TO_JERK: f32 = 0.01;
const MIN_RIDGE: f32 = 1.0e-10;
const MAX_RIDGE: f32 = 1.0e-6;
const ROBUST_METERS: f32 = 0.6;
const MIN_ANCHORS: usize = 6;
pub const MIN_SPAN_S: f32 = 0.12;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct Settings {
    pub jerk: f32,
    pub confidence: f32,
    pub max_gap_s: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            jerk: 1.0e-7,
            confidence: 0.5,
            max_gap_s: 0.20,
        }
    }
}

pub type Span = (f32, f32);
pub type Controls = [Vec3; CONTROLS];
type BasisRow = [f32; CONTROLS];
const PHYSICS_SAMPLES: usize = 6;

pub struct Evidence {
    pub span: Span,
    pub max_gap_s: f32,
}

pub fn reliable_evidence(
    input: &ShotInput,
    confidence: &[f32],
    threshold: f32,
) -> Option<Evidence> {
    let anchors: Vec<_> = input
        .detections
        .iter()
        .zip(confidence)
        .filter_map(|(d, &w)| (w >= threshold).then_some(d.time_s))
        .collect();
    if anchors.len() < MIN_ANCHORS || anchors[anchors.len() - 1] - anchors[0] < MIN_SPAN_S {
        return None;
    }
    let max_gap_s = anchors
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .fold(0., f32::max);
    Some(Evidence {
        span: (anchors[0], anchors[anchors.len() - 1]),
        max_gap_s,
    })
}

pub fn support(
    input: &ShotInput,
    confidence: &[f32],
    settings: Settings,
) -> Result<Span, &'static str> {
    let evidence = reliable_evidence(input, confidence, settings.confidence)
        .ok_or("insufficient_reliable_detections")?;
    if evidence.max_gap_s > settings.max_gap_s {
        return Err("unsupported_gap");
    }
    Ok(evidence.span)
}

pub fn basis_at(time: f32, (start, end): Span) -> [f32; CONTROLS] {
    spline_basis(((time - start) / (end - start)).clamp(0., 1.)).0
}

pub fn sample(control: &Controls, time: f32, (start, end): Span) -> (Vec3, Vec3) {
    let span = end - start;
    let (basis, derivative) = spline_basis(((time - start) / span).clamp(0., 1.));
    let apply = |weights: [f32; CONTROLS]| {
        std::array::from_fn(|axis| weights.iter().zip(control).map(|(w, p)| w * p[axis]).sum())
    };
    (apply(basis), apply(derivative.map(|d| d / span)))
}

fn acceleration_controls(p: [f64; CONTROLS]) -> [f64; 4] {
    let v: [f64; 5] = std::array::from_fn(|j| {
        3. * (p[j + 1] - p[j]) / (SPLINE_KNOTS[j + 4] - SPLINE_KNOTS[j + 1])
    });
    std::array::from_fn(|j| 2. * (v[j + 1] - v[j]) / (SPLINE_KNOTS[j + 4] - SPLINE_KNOTS[j + 2]))
}

/// A row for each knot interval, where the cubic spline has constant jerk.
pub(crate) fn jerk_rows() -> [[f32; CONTROLS]; 3] {
    std::array::from_fn(|span| {
        let width = SPLINE_KNOTS[span + 4] - SPLINE_KNOTS[span + 3];
        std::array::from_fn(|i| {
            let mut p = [0.; CONTROLS];
            p[i] = 1.;
            let a = acceleration_controls(p);
            ((a[span + 1] - a[span]) / width.sqrt()) as f32
        })
    })
}

/// First and second derivative rows in normalized time at two interior points per knot interval.
pub(crate) fn physics_rows() -> [(BasisRow, BasisRow); PHYSICS_SAMPLES] {
    let acceleration: [[f64; 4]; CONTROLS] = std::array::from_fn(|control| {
        let mut p = [0.; CONTROLS];
        p[control] = 1.;
        acceleration_controls(p)
    });
    std::array::from_fn(|row| {
        let interval = row / 2;
        let fraction = [0.211_324_865_4, 0.788_675_134_6][row % 2];
        let start = SPLINE_KNOTS[interval + 3];
        let width = SPLINE_KNOTS[interval + 4] - start;
        let (_, velocity) = spline_basis((start + fraction * width) as f32);
        let acceleration = acceleration
            .map(|a| ((1. - fraction) * a[interval] + fraction * a[interval + 1]) as f32);
        (velocity, acceleration)
    })
}

pub fn vertical_acceleration_rmse(control: &Controls, (start, end): Span) -> f32 {
    let duration = end - start;
    let errors = physics_rows().map(|(velocity, acceleration)| {
        let centered = |i: usize, axis: usize| control[i][axis] - control[0][axis];
        let v = std::array::from_fn(|axis| {
            (0..CONTROLS)
                .map(|i| velocity[i] * centered(i, axis))
                .sum::<f32>()
                / duration
        });
        let a_z = (0..CONTROLS)
            .map(|i| acceleration[i] * centered(i, 2))
            .sum::<f32>()
            / duration.powi(2);
        (a_z - GRAVITY + DRAG * norm(v) * v[2]).powi(2)
    });
    (errors.iter().sum::<f32>() / PHYSICS_SAMPLES as f32).sqrt()
}

pub struct FitGrid {
    basis: Tensor<3>,
    observations: Tensor<2>,
    span: Tensor<3>,
}

impl FitGrid {
    pub fn new(
        examples: &[Example],
        spans: &[Option<Span>],
        tokens: usize,
        device: &Device,
    ) -> Self {
        Self::from_times(
            examples
                .iter()
                .map(|ex| ex.input.detections.iter().map(|d| d.time_s)),
            spans,
            tokens,
            device,
        )
    }

    fn from_times<I: Iterator<Item = f32>>(
        times: impl IntoIterator<Item = I>,
        spans: &[Option<Span>],
        tokens: usize,
        device: &Device,
    ) -> Self {
        let count = spans.len();
        let mut basis = vec![0.; count * tokens * CONTROLS];
        let mut observations = vec![0.; count * tokens];
        let mut duration = Vec::with_capacity(count);
        for (i, (times, span)) in times.into_iter().zip(spans).enumerate() {
            duration.push(span.map_or(1., |(a, b)| (b - a).max(MIN_SPAN_S)));
            if let Some((a, b)) = span {
                for (j, time) in times.enumerate() {
                    if (*a..=*b).contains(&time) {
                        let row = i * tokens + j;
                        observations[row] = 1.;
                        basis[row * CONTROLS..(row + 1) * CONTROLS]
                            .copy_from_slice(&basis_at(time, (*a, *b)));
                    }
                }
            }
        }
        Self {
            basis: tensor(basis, [count, tokens, CONTROLS], device),
            observations: tensor(observations, [count, tokens], device),
            span: tensor(duration, [count, 1, 1], device),
        }
    }

    pub fn solve(&self, targets: Tensor<3>, confidence: Tensor<2>, jerk: f32) -> Tensor<3> {
        let device = targets.device();
        let [batch, tokens, _] = targets.dims();
        // Use relative confidence so lowering every logit cannot increase the
        // effective strength of the jerk penalty.
        let weights = confidence * self.observations.clone();
        let total = weights.clone().sum_dim(1).clamp_min(1.0e-8);
        let weights = weights / total;
        // A ridge on centered coordinates stabilizes the solve without
        // pulling an unsupported part of the curve toward the camera.
        let origin = (targets.clone() * weights.clone().unsqueeze_dim::<3>(2)).sum_dim(1);
        let targets = targets - origin.clone();
        // The integrated jerk penalty is proportional to duration⁻⁵.
        let jerk_strength = self.span.clone().powf_scalar(5.).recip() * jerk;
        let rows = tensor(
            jerk_rows().into_iter().flatten().collect(),
            [1, 3, CONTROLS],
            &device,
        ) * jerk_strength.clone().sqrt();
        // Keep the numerical ridge subordinate to jerk on ordinary flights.
        let ridge_strength = (jerk_strength * RIDGE_TO_JERK).clamp(MIN_RIDGE, MAX_RIDGE);
        let ridge =
            Tensor::<2>::eye(CONTROLS, &device).unsqueeze_dim::<3>(0) * ridge_strength.sqrt();
        let penalty = Tensor::cat(vec![rows, ridge], 1);
        let zero = Tensor::zeros([batch, 3 + CONTROLS, 3], &device);
        let basis = &self.basis;
        let fit = |weights: Tensor<2>| {
            let weight = (weights.reshape([batch, tokens, 1]) + 1.0e-20).sqrt();
            let matrix = Tensor::cat(vec![basis.clone() * weight.clone(), penalty.clone()], 1);
            let rhs = Tensor::cat(vec![targets.clone() * weight, zero.clone()], 1);
            least_squares(matrix, rhs)
        };
        let mut controls = fit(weights.clone());
        for _ in 0..2 {
            let residual = evaluate_basis(basis, controls) - targets.clone();
            let relative =
                residual.square().sum_dim(2).reshape([batch, tokens]) / ROBUST_METERS.powi(2);
            let robust_weight = (relative + 1.).sqrt().recip();
            controls = fit(weights.clone() * robust_weight);
        }
        controls + origin
    }

    pub fn vertical_acceleration_residual(&self, controls: Tensor<3>) -> Tensor<2> {
        let device = controls.device();
        let batch = controls.dims()[0];
        let rows = physics_rows();
        let basis = |rows: [BasisRow; PHYSICS_SAMPLES]| {
            tensor(
                rows.into_iter().flatten().collect(),
                [1, PHYSICS_SAMPLES, CONTROLS],
                &device,
            )
        };
        // Both derivatives annihilate constant translations.
        let centered = controls.clone() - controls.narrow(1, 0, 1);
        let velocity =
            basis(rows.map(|(velocity, _)| velocity)).matmul(centered.clone()) / self.span.clone();
        let a_z = basis(rows.map(|(_, acceleration)| acceleration))
            .matmul(centered.narrow(2, 2, 1))
            / self.span.clone().square();
        let v_z = velocity.clone().narrow(2, 2, 1);
        let speed = (velocity.square().sum_dim(2) + 1.0e-12).sqrt();
        (a_z - GRAVITY + v_z * speed * DRAG).reshape([batch, PHYSICS_SAMPLES])
    }
}

pub fn evaluate_basis(basis: &Tensor<3>, controls: Tensor<3>) -> Tensor<3> {
    let [batch, times, _] = basis.dims();
    (basis.clone().reshape([batch, times, CONTROLS, 1]) * controls.reshape([batch, 1, CONTROLS, 3]))
        .sum_dim(2)
        .reshape([batch, times, 3])
}

/// Modified Gram–Schmidt QR avoids squaring the condition number of the
/// design matrix. The three coordinate solves use the same Q and R.
pub(crate) fn least_squares(mut matrix: Tensor<3>, mut rhs: Tensor<3>) -> Tensor<3> {
    let count = matrix.dims()[2];
    let mut factors = Vec::with_capacity(count - 1);
    let unit_column = |column: Tensor<3>| {
        let norm = column.clone().square().sum_dim(1).sqrt();
        (column / norm.clone(), norm)
    };
    for remaining in (2..=count).rev() {
        let (unit, diagonal) = unit_column(matrix.clone().narrow(2, 0, 1));
        let rest = matrix.narrow(2, 1, remaining - 1);
        let projection = (unit.clone() * rest.clone()).sum_dim(1);
        let target = (unit.clone() * rhs.clone()).sum_dim(1);
        matrix = rest - unit.clone() * projection.clone();
        rhs = rhs - unit * target.clone();
        factors.push((projection / diagonal.clone(), target / diagonal));
    }
    let (unit, diagonal) = unit_column(matrix);
    let mut solution = (unit * rhs).sum_dim(1) / diagonal;
    for (top, first) in factors.into_iter().rev() {
        let row = first - (top.swap_dims(1, 2) * solution.clone()).sum_dim(1);
        solution = Tensor::cat(vec![row, solution], 1);
    }
    solution
}

#[derive(Deserialize)]
struct ReferenceCase {
    label: String,
    jerk: f32,
    detection_times_s: Vec<f32>,
    targets_m: Vec<Vec3>,
    confidence: Vec<f32>,
    score_times_s: Vec<f32>,
    fitted_positions_m: Vec<Vec3>,
}

pub fn verify(path: &std::path::Path, device: &Device) -> Result<()> {
    let cases: Vec<ReferenceCase> = crate::read_json(path)?;
    ensure!(!cases.is_empty(), "empty ray-spline reference fixture");
    let train = device.clone().autodiff();
    for case in cases {
        let n = case.detection_times_s.len();
        ensure!(
            n >= 6
                && case.targets_m.len() == n
                && case.confidence.len() == n
                && case.score_times_s.len() == case.fitted_positions_m.len(),
            "invalid reference shapes"
        );
        let span = (case.detection_times_s[0], case.detection_times_s[n - 1]);
        let grid = |device| {
            FitGrid::from_times(
                [case.detection_times_s.iter().copied()],
                &[Some(span)],
                n,
                device,
            )
        };
        let xyz: Vec<_> = case.targets_m.into_iter().flatten().collect();
        let controls = values(grid(device).solve(
            tensor(xyz.clone(), [1, n, 3], device),
            tensor(case.confidence.clone(), [1, n], device),
            case.jerk,
        ));
        let controls: Controls =
            std::array::from_fn(|i| controls[i * 3..i * 3 + 3].try_into().unwrap());
        let scaled = values(grid(device).solve(
            tensor(xyz.clone(), [1, n, 3], device),
            tensor(
                case.confidence.iter().map(|w| w * 0.1).collect(),
                [1, n],
                device,
            ),
            case.jerk,
        ));
        ensure!(
            scaled
                .into_iter()
                .zip(controls.into_iter().flatten())
                .all(|(a, b)| (a - b).abs() < 0.003),
            "{}: scaling all confidence changed the fit",
            case.label
        );
        let max_error = case
            .score_times_s
            .iter()
            .zip(&case.fitted_positions_m)
            .map(|(&time, &expected)| {
                crate::geometry::norm(crate::geometry::sub(
                    sample(&controls, time, span).0,
                    expected,
                ))
            })
            .fold(0.0, f32::max);
        ensure!(
            max_error < 0.003,
            "{}: Python path difference was {max_error:.6} m",
            case.label
        );

        let basis = |device| {
            tensor(
                basis_at(case.score_times_s[case.score_times_s.len() / 2], span).to_vec(),
                [1, 1, CONTROLS],
                device,
            )
        };
        let objective = |grid: &FitGrid, basis: &Tensor<3>, xyz: Tensor<3>, conf: Tensor<2>| {
            evaluate_basis(basis, grid.solve(xyz, conf, case.jerk))
                .narrow(2, 0, 1)
                .sum()
        };
        let target = tensor(xyz.clone(), [1, n, 3], &train).require_grad();
        let weight = tensor(case.confidence.clone(), [1, n], &train).require_grad();
        let gradients = objective(
            &grid(&train),
            &basis(&train),
            target.clone(),
            weight.clone(),
        )
        .backward();
        let index = n / 3;
        let analytic = [
            values(target.grad(&gradients).unwrap())[index * 3],
            values(weight.grad(&gradients).unwrap())[index],
        ];
        let finite_difference = |vary_weight| {
            let step = 0.002;
            let evaluate = |offset| {
                let mut p = xyz.clone();
                let mut weights = case.confidence.clone();
                if vary_weight {
                    weights[index] += offset;
                } else {
                    p[index * 3] += offset;
                }
                objective(
                    &grid(device),
                    &basis(device),
                    tensor(p, [1, n, 3], device),
                    tensor(weights, [1, n], device),
                )
                .into_scalar::<f32>()
            };
            (evaluate(step) - evaluate(-step)) / (2. * step)
        };
        let gradient_errors = [
            (analytic[0] - finite_difference(false)).abs(),
            (analytic[1] - finite_difference(true)).abs(),
        ];
        let grad_error = gradient_errors.into_iter().fold(0.0, f32::max);
        ensure!(
            gradient_errors.into_iter().all(|e| e < 0.01),
            "{}: finite-difference gradient error {grad_error:.6}",
            case.label
        );
        println!(
            "{}: Python path difference {max_error:.6} m, gradient difference {grad_error:.6}",
            case.label
        );
    }
    verify_large_gap(device)?;
    verify_batched_gradients(device, 0.)?;
    verify_batched_gradients(device, 0.05)
}

fn verify_large_gap(device: &Device) -> Result<()> {
    let times = [0., 0.04, 0.08, 0.12, 0.16, 1.34, 1.38, 1.42, 1.46, 1.5];
    let span = (0., 1.5);
    let grid = FitGrid::from_times([times.into_iter()], &[Some(span)], times.len(), device);
    let path = |t: f32| {
        [
            18. + 2. * t + 0.5 * t * t,
            -3. + 4. * t,
            2. + 3. * t - 2. * t * t,
        ]
    };
    let fit = |offset: Vec3| {
        let targets = times
            .into_iter()
            .flat_map(|t| crate::geometry::add(path(t), offset))
            .collect();
        let control = values(grid.solve(
            tensor(targets, [1, times.len(), 3], device),
            Tensor::ones([1, times.len()], device),
            Settings::default().jerk,
        ));
        std::array::from_fn(|i| control[3 * i..3 * i + 3].try_into().unwrap())
    };
    let offset = [32., -17., 8.];
    let base = fit([0.; 3]);
    let shifted = fit(offset);
    let max_error = (1..10)
        .map(|i| {
            let t = i as f32 * 0.15;
            let p = sample(&base, t, span).0;
            let q = sub(sample(&shifted, t, span).0, offset);
            norm(sub(p, path(t))).max(norm(sub(p, q)))
        })
        .fold(0., f32::max);
    ensure!(
        max_error.is_finite() && max_error < 2e-4,
        "quadratic interpolation or translation changed across the 1.18 s gap by {max_error:.6} m"
    );
    println!(
        "1.5 s quadratic flight, 1.18 s gap: interpolation/translation error {max_error:.6} m"
    );
    Ok(())
}

fn batched_examples() -> Vec<Example> {
    let camera = Camera {
        position_m: [28., 5.5, 3.],
        world_to_camera: [[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]],
        focal_px: [900.; 2],
        principal_px: [960., 544.],
        image_size_px: [1920., 1088.],
    };
    (0..128)
        .map(|i| {
            let duration_s = 0.7 + (i % 11) as f32 * 0.15;
            let n = 65 + i % 27;
            let frames: Vec<_> = (0..n)
                .map(|frame| ScoreFrame {
                    frame,
                    time_s: duration_s * frame as f32 / (n - 1) as f32,
                })
                .collect();
            let sign = if i % 2 == 0 { 1. } else { -1. };
            let positions: Vec<_> = frames
                .iter()
                .map(|f| {
                    let u = f.time_s / duration_s;
                    [
                        14. + sign * 14. * (u - 0.5),
                        4.5 + 2. * u,
                        0.45 + 5.6 * u * (1. - u),
                    ]
                })
                .collect();
            let velocities = frames
                .iter()
                .map(|f| {
                    let u = f.time_s / duration_s;
                    [
                        sign * 14. / duration_s,
                        2. / duration_s,
                        5.6 * (1. - 2. * u) / duration_s,
                    ]
                })
                .collect();
            let (detections, clean): (Vec<_>, Vec<_>) = frames
                .iter()
                .zip(&positions)
                .filter(|(f, _)| {
                    if i % 7 == 1 {
                        f.frame <= i % 2
                    } else {
                        f.frame == n - 1
                            || (f.frame % (1 + i % 3) == 0
                                && (i % 4 == 0 || !(n / 3..2 * n / 3).contains(&f.frame)))
                    }
                })
                .map(|(f, &p)| {
                    let correct = i % 5 != 0 || !(18..22).contains(&f.frame);
                    let mut pixel = camera.project(p).unwrap();
                    if !correct {
                        pixel[0] += 60.;
                        pixel[1] -= 27.;
                    }
                    (
                        Detection {
                            time_s: f.time_s,
                            pixel,
                        },
                        correct,
                    )
                })
                .unzip();
            Example {
                render_camera: None,
                id: format!("batched-fixture/{i}"),
                input: ShotInput {
                    bounce: None,
                    outgoing_detections: vec![],
                    duration_s,
                    camera: camera.clone(),
                    detections,
                    pre_contact: None,
                    score_frames: Vec::new(),
                },
                path: None,
                spin: None,
                stroke: Some(0),
                region: 0,
                missing_count: 0,
                wrong_track: clean.contains(&false),
                bounce_truth: None,
                ray_truth: (i % 7 != 0).then_some(RayTruth {
                    clean: Some(clean),
                    frames,
                    positions,
                    velocities,
                }),
            }
        })
        .collect()
}

fn verify_batched_gradients(device: &Device, acceleration_loss_weight: f32) -> Result<()> {
    let examples = batched_examples();
    let count = examples.len();
    let tokens = examples
        .iter()
        .map(|e| e.input.detections.len())
        .max()
        .unwrap()
        .div_ceil(16)
        * 16;
    let shape = [count, tokens];
    let mut depths = vec![24.; count * tokens];
    let mut confidence = vec![0.65; count * tokens];
    for (i, example) in examples.iter().enumerate() {
        for (j, _) in example.input.detections.iter().enumerate() {
            let label = example
                .ray_truth
                .as_ref()
                .and_then(|t| t.depth(&example.input, j));
            depths[i * tokens + j] = label.unwrap_or(15.) + 0.4 + ((i + 3 * j) as f32).sin() * 0.8;
            confidence[i * tokens + j] = 0.4 + ((i + j) % 11) as f32 * 0.04;
        }
    }
    let normalization = Normalization {
        position_mean: [0.; 3],
        position_scale: [5., 2.5, 2.],
        velocity_mean: [0.; 3],
        velocity_scale: [1.; 3],
        speed_scale: 20.,
        spin_mean: [0.; 2],
        spin_scale: [1.; 2],
    };
    let settings = Settings::default();
    let batch = Batch::with_kind(&examples, FlightKind::RaySpline, device);
    let mask = values(batch.curve_targets().0);
    let eligible = mask.iter().filter(|&&m| m == 1.).count();
    ensure!(
        eligible > 0 && eligible < count,
        "batched fixture needs both curve masks"
    );

    let evaluate_gradients = || {
        let train = device.clone().autodiff();
        let batch = Batch::with_kind(&examples, FlightKind::RaySpline, &train);
        let d = tensor(depths.clone(), shape, &train).require_grad();
        let w = tensor(confidence.clone(), shape, &train).require_grad();
        let loss = batch.ray_curve_loss(
            d.clone(),
            w.clone(),
            &normalization,
            settings,
            Default::default(),
            acceleration_loss_weight,
            None,
        );
        let value = loss.clone().into_scalar::<f32>();
        let grad = loss.backward();
        (
            value,
            values(d.grad(&grad).unwrap()),
            values(w.grad(&grad).unwrap()),
        )
    };
    let first = evaluate_gradients();
    for repeat in 1..3 {
        ensure!(
            first == evaluate_gradients(),
            "batched curve loss or gradients changed on repeat {repeat}"
        );
    }
    ensure!(
        first.0.is_finite() && first.1.iter().chain(&first.2).all(|g| g.is_finite()),
        "batched curve loss or gradients were nonfinite"
    );
    for i in 0..count {
        let invalid = if mask[i] == 0. {
            0
        } else {
            examples[i].input.detections.len()
        };
        let range = i * tokens + invalid..(i + 1) * tokens;
        ensure!(
            first.1[range.clone()]
                .iter()
                .chain(&first.2[range])
                .all(|&g| g == 0.),
            "masked view or padded token received a gradient in row {i}"
        );
    }

    // Perturb each row in an independent direction. Since fits do not couple
    // across rows, this checks each view without cancellation in the batch mean.
    let row_losses = |d, w| {
        let terms = batch.probe_curve_terms(
            tensor(d, shape, device),
            tensor(w, shape, device),
            &normalization,
            settings,
            Default::default(),
            acceleration_loss_weight,
        );
        let total = terms.position_loss + terms.displacement_loss + terms.speed_loss;
        values(match terms.acceleration_loss {
            Some(acceleration) => total + acceleration,
            None => total,
        })
    };
    let sums = row_losses(depths.clone(), confidence.clone());
    let mean = sums.iter().zip(&mask).map(|(l, m)| l * m).sum::<f32>() / eligible as f32;
    ensure!(
        (mean - first.0).abs() < 1e-6,
        "per-view losses disagree with the masked training loss"
    );
    let mut errors = [0.0_f32; 2];
    let step = 0.02;
    for (axis, gradient) in [&first.1, &first.2].into_iter().enumerate() {
        let direction: Vec<_> = (0..count * tokens)
            .map(|j| 0.5 * ((j % 127 + 71 * axis) as f32).sin())
            .collect();
        let at = |offset: f32| {
            let perturb = |input: &[f32]| {
                input
                    .iter()
                    .zip(&direction)
                    .map(|(x, v)| x + offset * v)
                    .collect()
            };
            if axis == 0 {
                row_losses(perturb(&depths), confidence.clone())
            } else {
                row_losses(depths.clone(), perturb(&confidence))
            }
        };
        let (lower, upper) = (at(-step), at(step));
        for (i, &valid) in mask.iter().enumerate() {
            if valid == 0. {
                continue;
            }
            let row = i * tokens..(i + 1) * tokens;
            let analytic = gradient[row.clone()]
                .iter()
                .zip(&direction[row])
                .map(|(g, v)| g * v)
                .sum::<f32>()
                * eligible as f32;
            let numeric = (upper[i] - lower[i]) / (2. * step);
            let error = (analytic - numeric).abs();
            ensure!(
                error <= 4e-4 + 0.025 * numeric.abs(),
                "batched row {i}, input {axis}: gradient {analytic:.6}, finite difference {numeric:.6}"
            );
            errors[axis] = errors[axis].max(error);
        }
    }
    println!(
        "Batch {count}: {eligible} curve rows, {} masked rows, deterministic loss and gradients at acceleration weight {acceleration_loss_weight}",
        count - eligible
    );
    println!(
        "Maximum finite-difference errors: depth {:.6}, confidence {:.6}",
        errors[0], errors[1]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{Detection, ShotInput},
        geometry::camera_pair,
    };
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn physical_residual_uses_metric_time_and_quadratic_drag() {
        let device = Device::cuda(0);
        let spans = [(0., 0.75), (2., 3.5)];
        let controls: [Controls; 2] = spans.map(|(start, end)| {
            let duration = f64::from(end - start);
            std::array::from_fn(|i| {
                let [a, b, c] = [
                    SPLINE_KNOTS[i + 1],
                    SPLINE_KNOTS[i + 2],
                    SPLINE_KNOTS[i + 3],
                ];
                let time = duration * (a + b + c) / 3.;
                let time_square = duration.powi(2) * (a * b + a * c + b * c) / 3.;
                [
                    8. + (3. * time) as f32,
                    -12. + (4. * time) as f32,
                    2. + (2. * time + 0.5 * f64::from(GRAVITY) * time_square) as f32,
                ]
            })
        });
        let fit = FitGrid::from_times(
            spans.map(|_| std::iter::empty()),
            &spans.map(Some),
            1,
            &device,
        );
        let residual = values(fit.vertical_acceleration_residual(tensor(
            controls.into_iter().flatten().flatten().collect(),
            [2, CONTROLS, 3],
            &device,
        )));
        for ((start, end), (control, row)) in spans
            .into_iter()
            .zip(controls.iter().zip(residual.chunks_exact(PHYSICS_SAMPLES)))
        {
            for (i, &error) in row.iter().enumerate() {
                let sign = if i % 2 == 0 { -1. } else { 1. };
                let fraction = (1. + sign / 3_f32.sqrt()) / 2.;
                let t = (end - start) * ((i / 2) as f32 + fraction) / 3.;
                let vz = 2. + GRAVITY * t;
                let expected = DRAG * (25. + vz * vz).sqrt() * vz;
                assert!((error - expected).abs() < 3e-4, "{error} versus {expected}");
            }
            let rmse = (row.iter().map(|x| x * x).sum::<f32>() / PHYSICS_SAMPLES as f32).sqrt();
            assert!((vertical_acceleration_rmse(control, (start, end)) - rmse).abs() < 3e-4);
        }
    }

    #[test]
    fn support_trims_untrusted_ends_and_rejects_a_long_internal_gap() {
        let (camera, _) = camera_pair(0, true, false, &mut ChaCha8Rng::seed_from_u64(42));
        let input = ShotInput {
            bounce: None,
            outgoing_detections: vec![],
            duration_s: 1.,
            camera,
            detections: [0., 0.02, 0.04, 0.19, 0.21, 0.23, 0.25, 0.50]
                .map(|time_s| Detection {
                    time_s,
                    pixel: [0., 0.],
                })
                .to_vec(),
            pre_contact: None,
            score_frames: Vec::new(),
        };
        let weights = [0.1, 0.9, 0.9, 0.8, 0.9, 0.9, 0.9, 0.1];
        let settings = Settings {
            max_gap_s: 0.16,
            ..Settings::default()
        };
        assert_eq!(support(&input, &weights, settings), Ok((0.02, 0.25)));
        assert_eq!(
            support(
                &input,
                &weights,
                Settings {
                    max_gap_s: 0.1,
                    ..settings
                }
            ),
            Err("unsupported_gap")
        );
        assert_eq!(
            support(&input, &[0.1; 8], settings),
            Err("insufficient_reliable_detections")
        );
    }
}
