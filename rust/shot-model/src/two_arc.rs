//! Numerical copy of the 150 ms shared-contact benchmark. All fit inputs are observations.
use serde::{Deserialize, Serialize};

use crate::{
    data::{BounceMark, Detection},
    geometry::{Camera, Vec3},
    motion::SPLINE_KNOTS,
    ray_spline::{Controls, Span},
};

const RADIUS: f64 = 0.033;
const G: V = [0., 0., -9.80665];
const DRAG: f64 = 0.04504524528467302;
const MAGNUS: f64 = 0.0008209116728806724;
const ACCEL_RMS: f64 = 2.511892664909873;
const PRIOR_SD: f64 = 1.328497718589004;
const VELOCITY: [(f64, f64); 3] = [(-65., 65.), (-65., 65.), (0., 30.)];
// Shared-fit velocity is [forward, left, up] in the incoming impact frame.
const REBOUND_VELOCITY: [(f64, f64); 3] = [(0., 65.), (-65., 65.), (0., 30.)];
// Selected on the matched AD validation window audit; not a universal bounce law.
const REBOUND_HEADING_SD: f64 = 8. * std::f64::consts::PI / 180.;
const REBOUND_HEADING_WEIGHT: f64 = 1.;
const XY: [(f64, f64); 2] = [(-10., 34.), (-12., 23.)];
const UNBOUNDED: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
type V = [f64; 3];
type B = [f64; 6];
type C = [V; 6];

fn magnitude(a: V) -> f64 {
    dot(a, a).sqrt()
}

fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

fn offset(a: V, b: V, factor: f64) -> V {
    std::array::from_fn(|i| a[i] + factor * b[i])
}

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: V) -> V {
    let length = magnitude(a).max(1e-8);
    a.map(|x| x / length)
}

pub(crate) fn rebound_velocity(before: V, local: V) -> V {
    let forward = unit([before[0], before[1], 0.]);
    [
        local[0] * forward[0] - local[1] * forward[1],
        local[0] * forward[1] + local[1] * forward[0],
        local[2],
    ]
}

fn rebound_heading_prior(local: V) -> f64 {
    // The small offset keeps atan2 and its derivatives defined at zero speed.
    REBOUND_HEADING_WEIGHT.sqrt() * local[1].atan2(local[0] + 0.001) / REBOUND_HEADING_SD
}

fn forward_rebound(before: V, after: V) -> bool {
    let horizontal = before[0].hypot(before[1]);
    // Reject a degenerate incoming heading or a solution stuck on the
    // zero-forward bound; neither supports a forward-travelling rebound.
    horizontal > 1e-8 && (before[0] * after[0] + before[1] * after[1]) / horizontal > 0.02
}

fn plausible_rebound_speed(before: V, after: V) -> bool {
    // A passive court can exchange translational and spin energy, so allow
    // modest speed gain, while suppressing unconstrained short-arc estimates.
    forward_rebound(before, after) && magnitude(after) <= 1.10 * magnitude(before) + 2.
}

pub(crate) struct Camera64 {
    origin: V,
    rotation: [V; 3],
    focal: [f64; 2],
    principal: [f64; 2],
}

impl From<&Camera> for Camera64 {
    fn from(c: &Camera) -> Self {
        Self {
            origin: c.position_m.map(f64::from),
            rotation: c.world_to_camera.map(|r| r.map(f64::from)),
            focal: c.focal_px.map(f64::from),
            principal: c.principal_px.map(f64::from),
        }
    }
}

impl Camera64 {
    pub(crate) fn project(&self, xyz: V) -> ([f64; 2], f64) {
        let v = sub(xyz, self.origin);
        let z = dot(self.rotation[2], v);
        (
            std::array::from_fn(|i| {
                dot(self.rotation[i], v) * self.focal[i] / z.max(0.05) + self.principal[i]
            }),
            z,
        )
    }

    pub(crate) fn distance(&self, xyz: V) -> f64 {
        magnitude(sub(xyz, self.origin))
    }

    fn ray(&self, pixel: [f64; 2]) -> V {
        let x = (pixel[0] - self.principal[0]) / self.focal[0];
        let y = (pixel[1] - self.principal[1]) / self.focal[1];
        unit(offset(
            offset(self.rotation[2], self.rotation[0], x),
            self.rotation[1],
            y,
        ))
    }
}

/// Port of the pilot's short coherent WASB run, using elapsed time for frame gaps.
pub fn select(detections: &[Detection], marked: f32, width: f32, cadence: f32) -> Vec<usize> {
    let cutoff_sq = (width / 480.).max(2.).powi(2);
    let mut best = Vec::new();
    let mut best_error = f32::INFINITY;
    for (first, a) in detections.iter().enumerate() {
        for b in &detections[first + 1..] {
            let fit = |t: f32| -> [f32; 2] {
                let alpha = (t - a.time_s) / (b.time_s - a.time_s);
                std::array::from_fn(|j| a.pixel[j] + alpha * (b.pixel[j] - a.pixel[j]))
            };
            let mut run = Vec::new();
            let mut error = 0.;
            let mut consider = |run: &mut Vec<usize>, error: f32| {
                if run.len() >= 4
                    && (run.len() > best.len() || (run.len() == best.len() && error < best_error))
                {
                    let start = detections[run[0]].time_s;
                    let end = detections[*run.last().unwrap()].time_s;
                    let (p, q) = (fit(start), fit(end));
                    if start - marked <= 0.075
                        && end - start >= 0.045
                        && (0..2).map(|j| (p[j] - q[j]).powi(2)).sum::<f32>() >= cutoff_sq
                    {
                        best.clone_from(run);
                        best_error = error;
                    }
                }
                run.clear();
            };
            for (i, d) in detections.iter().enumerate() {
                let pixel = fit(d.time_s);
                let e = (0..2).map(|j| (pixel[j] - d.pixel[j]).powi(2)).sum::<f32>();
                if e > cutoff_sq {
                    continue;
                }
                if run
                    .last()
                    .is_some_and(|&j: &usize| d.time_s - detections[j].time_s > 2.05 * cadence)
                {
                    consider(&mut run, error);
                    error = 0.;
                }
                run.push(i);
                error += e;
            }
            consider(&mut run, error);
        }
    }
    best
}

/// Extend a supported short arc in overlapping 150 ms blocks. The caller must
/// supply a single flight ending before the next hit/bounce; gaps cannot be bridged.
pub fn extend(detections: &[Detection], initial: &[usize], width: f32, cadence: f32) -> Vec<usize> {
    let mut chosen = initial.to_vec();
    while chosen.len() >= 4 && chosen[chosen.len() - 1] + 1 < detections.len() {
        let start = chosen[chosen.len() - 3];
        let stop =
            detections.partition_point(|d| d.time_s <= detections[start].time_s + 0.150 + 1e-6);
        let next: Vec<_> = select(
            &detections[start..stop],
            detections[start].time_s,
            width,
            cadence,
        )
        .into_iter()
        .map(|j| start + j)
        .collect();
        if next.iter().filter(|j| chosen.contains(j)).count() < 2
            || next.last().is_none_or(|&j| j <= chosen[chosen.len() - 1])
        {
            break;
        }
        let last = chosen[chosen.len() - 1];
        chosen.extend(next.into_iter().filter(|&j| j > last));
    }
    chosen
}

pub fn cadence(detections: &[Detection]) -> f32 {
    let mut intervals: Vec<_> = detections
        .windows(2)
        .map(|v| v[1].time_s - v[0].time_s)
        .collect();
    intervals.sort_unstable_by(f32::total_cmp);
    intervals
        .get(intervals.len() / 2)
        .copied()
        .unwrap_or(1001. / 60000.)
        .clamp(1. / 240., 1. / 24.)
}

/// Cubic basis and derivative rows in seconds. Extend an endpoint tangent outside the interval.
fn basis(time: f64, span: (f64, f64)) -> (B, B, B) {
    let width = span.1 - span.0;
    let limit = time.clamp(span.0, span.1);
    let u = (limit - span.0) / width;
    let t = u.min(1. - f64::EPSILON);
    let k = SPLINE_KNOTS;
    let mut row: [f64; 9] = std::array::from_fn(|i| f64::from(k[i] <= t && t < k[i + 1]));
    let divide = |val: f64, den: f64| if den > 0. { val / den } else { 0. };
    let elevate = |row: [f64; 9], degree: usize| -> [f64; 9] {
        std::array::from_fn(|i| {
            if i + degree + 1 >= k.len() {
                return 0.;
            }
            divide((t - k[i]) * row[i], k[i + degree] - k[i])
                + divide(
                    (k[i + degree + 1] - t) * row[i + 1],
                    k[i + degree + 1] - k[i + 1],
                )
        })
    };
    row = elevate(row, 1);
    let q = elevate(row, 2);
    let c = elevate(q, 3);
    let d2: [f64; 7] = std::array::from_fn(|i| {
        2. * (divide(row[i], k[i + 2] - k[i]) - divide(row[i + 1], k[i + 3] - k[i + 1]))
    });
    let derivative: B = std::array::from_fn(|i| {
        3. / width * (divide(q[i], k[i + 3] - k[i]) - divide(q[i + 1], k[i + 4] - k[i + 1]))
    });
    let acceleration = std::array::from_fn(|i| {
        3. / width.powi(2)
            * (divide(d2[i], k[i + 3] - k[i]) - divide(d2[i + 1], k[i + 4] - k[i + 1]))
    });
    let mut b: B = c[..6].try_into().unwrap();
    if u == 1. {
        b = [0., 0., 0., 0., 0., 1.];
    }
    (
        std::array::from_fn(|i| b[i] + (time - limit) * derivative[i]),
        derivative,
        acceleration,
    )
}

fn apply(b: B, c: &C) -> V {
    std::array::from_fn(|i| dot(b, c.map(|p| p[i])))
}

fn flatten(c: C) -> [f64; 18] {
    std::array::from_fn(|j| c[j / 3][j % 3])
}

fn reshape(c: &[f64]) -> C {
    std::array::from_fn(|j| c[3 * j..3 * j + 3].try_into().unwrap())
}

pub fn tangent(controls: &Controls, span: Span, time: f32) -> (Vec3, Vec3) {
    let c = controls.map(|p| p.map(f64::from));
    let (b, v, _) = basis(time.into(), (span.0.into(), span.1.into()));
    (
        apply(b, &c).map(|x| x as f32),
        apply(v, &c).map(|x| x as f32),
    )
}

pub fn contact_basis(span: Span, time_s: f32) -> ([f32; 6], [f32; 6]) {
    let (p, v, _) = basis(time_s.into(), (span.0.into(), span.1.into()));
    (p.map(|x| x as f32), v.map(|x| x as f32))
}

struct Incoming {
    span: (f64, f64),
    controls: C,
    detections: Vec<(B, [f64; 2], f64, V)>,
    physics: [(B, B); 12],
    omega: V,
    soft_height: f64,
    marked: f64,
    last: f64,
}

impl Incoming {
    fn new(input: &RefineInput<'_>) -> Option<Self> {
        let span = (f64::from(input.span.0), f64::from(input.span.1));
        let controls = input.controls.map(|p| p.map(f64::from));
        let marked = input.mark.time_s.into();
        let forward = unit(apply(basis(span.0, span).1, &controls));
        let left = unit(cross([0., 0., 1.], forward));
        let up = cross(forward, left);
        let omega = offset(
            left.map(|x| x * f64::from(input.spin[0]) * MAGNUS),
            up,
            f64::from(input.spin[1]) * MAGNUS,
        );
        let pre: Vec<_> = input
            .incoming
            .iter()
            .zip(input.incoming_confidence)
            .filter(|(d, _)| (input.span.0..=input.span.1).contains(&d.time_s))
            .collect();
        let last = pre.last()?.0.time_s.into();
        let sum = pre
            .iter()
            .map(|(_, w)| f64::from(**w))
            .sum::<f64>()
            .max(1e-8);
        let detections = pre
            .into_iter()
            .map(|(d, w)| {
                let b = basis(d.time_s.into(), span).0;
                (
                    b,
                    d.pixel.map(f64::from),
                    (f64::from(*w) / sum).sqrt() / 3.,
                    apply(b, &controls),
                )
            })
            .collect();
        let physics = std::array::from_fn(|i| {
            let t = span.0 + (i as f64 + 0.5) / 12. * (span.1 - span.0);
            let (_, v, a) = basis(t, span);
            (v, a)
        });
        let vz = apply(basis(marked, span).1, &controls)[2];
        Some(Self {
            span,
            controls,
            detections,
            physics,
            omega,
            soft_height: RADIUS.hypot(vz * f64::from(input.mark.sigma_s)),
            marked,
            last,
        })
    }

    fn residual(&self, c: &C, camera: &Camera64, soft: bool, r: &mut Vec<f64>) {
        let wd = 1. / ((self.detections.len() as f64).sqrt() * PRIOR_SD);
        for &(b, px, wp, target) in &self.detections {
            let xyz = apply(b, c);
            let (pred, z) = camera.project(xyz);
            r.extend((0..2).map(|i| (pred[i] - px[i]) * wp));
            r.extend(sub(xyz, target).map(|d| d * wd));
            r.push((0.05 - z).max(0.) * 10.);
        }
        if soft {
            r.push((apply(basis(self.marked, self.span).0, c)[2] - RADIUS) / self.soft_height);
        }
        let wa = (10_f64 / 12.).sqrt() / ACCEL_RMS;
        for &(v, a) in &self.physics {
            let velocity = apply(v, c);
            let acc = offset(
                sub(sub(apply(a, c), G), cross(self.omega, velocity)),
                velocity,
                DRAG * magnitude(velocity),
            );
            r.extend(acc.map(|x| x * wa));
        }
    }

    fn visible(&self, c: &C, camera: &Camera64, time: f64) -> bool {
        let (b, d, _) = basis(time, self.span);
        let v = apply(d, c);
        v[2] < 0.
            && magnitude(v) < 85.
            && camera.project(apply(b, c)).1 > 0.05
            && self
                .detections
                .iter()
                .all(|&(b, ..)| camera.project(apply(b, c)).1 > 0.05)
    }
}

fn integrate(v: V, elapsed: f64, steps: usize) -> (V, V) {
    let mut velocity = v;
    let mut p = [0.; 3];
    let dt = elapsed / steps as f64;
    let accel = |velocity| offset(G, velocity, -DRAG * magnitude(velocity));
    for _ in 0..steps {
        let a1 = accel(velocity);
        let v2 = offset(velocity, a1, dt / 2.);
        let a2 = accel(v2);
        let v3 = offset(velocity, a2, dt / 2.);
        let a3 = accel(v3);
        let v4 = offset(velocity, a3, dt);
        let a4 = accel(v4);
        for i in 0..3 {
            p[i] += dt / 6. * (velocity[i] + 2. * v2[i] + 2. * v3[i] + v4[i]);
            velocity[i] += dt / 6. * (a1[i] + 2. * a2[i] + 2. * a3[i] + a4[i]);
        }
    }
    (p, velocity)
}

struct Outgoing<'a> {
    camera: &'a Camera64,
    observed: Vec<(f64, [f64; 2], f64)>,
}

impl Outgoing<'_> {
    fn initial_xy(&self, time: f64) -> Option<[f64; 2]> {
        let n = self.observed.len() as f64;
        let mean_t = self.observed.iter().map(|d| d.0).sum::<f64>() / n;
        let variance = self
            .observed
            .iter()
            .map(|d| (d.0 - mean_t).powi(2))
            .sum::<f64>();
        let pixel = std::array::from_fn(|j| {
            self.observed
                .iter()
                .map(|d| d.1[j] * (1. / n + (time - mean_t) * (d.0 - mean_t) / variance))
                .sum()
        });
        let ray = self.camera.ray(pixel);
        if ray[2] >= -1e-6 || self.camera.origin[2] <= RADIUS {
            return None;
        }
        let pos = offset(
            self.camera.origin,
            ray,
            (RADIUS - self.camera.origin[2]) / ray[2],
        );
        Some([pos[0], pos[1]])
    }

    fn initial_velocity(&self, pos: V, time: f64) -> V {
        let mut h = vec![vec![0.; 3]; 3];
        let mut rhs = vec![0.; 3];
        for &(t, px, _) in &self.observed {
            let ray = self.camera.ray(px);
            let dt = t - time;
            let target = offset(sub(self.camera.origin, pos), G, -0.5 * dt * dt);
            for i in 0..3 {
                for j in 0..3 {
                    h[i][j] += dt * dt * (f64::from(i == j) - ray[i] * ray[j]);
                }
                rhs[i] += dt * (target[i] - ray[i] * dot(ray, target));
            }
        }
        let v = cholesky(h, rhs).unwrap_or_else(|| vec![0., 0., 2.]);
        std::array::from_fn(|i| v[i].clamp(VELOCITY[i].0 + 0.001, VELOCITY[i].1 - 0.001))
    }

    fn residual(&self, pos: V, velocity: V, time: f64, r: &mut Vec<f64>) {
        let steps =
            (((self.observed.last().unwrap().0 - time).abs() / 0.05).ceil() as usize).max(1);
        for &(t, px, w) in &self.observed {
            let (fit, z) =
                self.camera
                    .project(offset(pos, integrate(velocity, t - time, steps).0, 1.));
            for i in 0..2 {
                let err = (fit[i] - px[i]) / 3.;
                r.push(err * w * (2. / ((1. + err * err).sqrt() + 1.)).sqrt());
            }
            r.push((0.05 - z).max(0.) * 10. * w);
        }
    }

    fn check(&self, pos: V, velocity: V, time: f64) -> Option<f64> {
        if velocity[2] <= 0.02 || magnitude(velocity) >= 70. {
            return None;
        }
        let mut squared = 0.;
        for &(t, px, _) in &self.observed {
            let p = offset(pos, integrate(velocity, t - time, 4).0, 1.);
            let (fit, z) = self.camera.project(p);
            if p[2] < RADIUS - 0.08 || z <= 0.05 {
                return None;
            }
            squared += (fit[0] - px[0]).powi(2) + (fit[1] - px[1]).powi(2);
        }
        Some((squared / (self.observed.len() as f64)).sqrt())
    }

    fn independent_velocity(&self, pos: V, time: f64) -> Option<V> {
        let seed = self.initial_xy(time)?;
        let seed: [f64; 2] = std::array::from_fn(|i| seed[i].clamp(XY[i].0, XY[i].1));
        let b = [seed[0], seed[1], RADIUS];
        let seed = [seed.as_slice(), self.initial_velocity(b, time).as_slice()].concat();
        let limits = [XY.as_slice(), VELOCITY.as_slice()].concat();
        let result = minimize(seed, &limits, |x, r| {
            self.residual([x[0], x[1], RADIUS], x[2..5].try_into().unwrap(), time, r)
        })?;
        let xy = [result.x[0], result.x[1], RADIUS];
        let velocity = result.x[2..5].try_into().unwrap();
        (magnitude(sub(xy, pos)) < 0.5 && self.check(xy, velocity, time)? <= 3.).then_some(velocity)
    }
}

pub(crate) fn cholesky(mut a: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    for i in 0..a.len() {
        for j in 0..i {
            let terms = (0..j).map(|k| a[i][k] * a[j][k]).sum::<f64>();
            a[i][j] = (a[i][j] - terms) / a[j][j];
        }
        let d = a[i][i] - (0..i).map(|k| a[i][k].powi(2)).sum::<f64>();
        if !d.is_finite() || d <= 0. {
            return None;
        }
        a[i][i] = d.sqrt();
        rhs[i] = (rhs[i] - (0..i).map(|k| a[i][k] * rhs[k]).sum::<f64>()) / a[i][i];
    }
    for i in (0..a.len()).rev() {
        rhs[i] = (rhs[i] - (i + 1..a.len()).map(|k| a[k][i] * rhs[k]).sum::<f64>()) / a[i][i];
    }
    Some(rhs)
}

pub(crate) struct Minimum {
    pub(crate) x: Vec<f64>,
    pub(crate) cost: f64,
}

/// Small diagonally scaled damped least squares, with projected box bounds.
pub(crate) fn minimize(
    x: Vec<f64>,
    limits: &[(f64, f64)],
    residual: impl Fn(&[f64], &mut Vec<f64>),
) -> Option<Minimum> {
    minimize_with_step(x, limits, 1e-5, residual)
}

pub(crate) fn minimize_with_step(
    mut x: Vec<f64>,
    limits: &[(f64, f64)],
    relative_step: f64,
    residual: impl Fn(&[f64], &mut Vec<f64>),
) -> Option<Minimum> {
    let mut r = Vec::new();
    residual(&x, &mut r);
    let cost = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>() * 0.5;
    let mut value = cost(&r);
    let mut damping = 1e-3;
    if !value.is_finite() {
        return None;
    }
    let n = x.len();
    let mut columns = vec![vec![0.; r.len()]; n];
    let mut work = Vec::with_capacity(r.len());
    for _ in 0..80 {
        for (i, column) in columns.iter_mut().enumerate() {
            let saved = x[i];
            let eps = relative_step * (1. + saved.abs());
            x[i] += eps;
            work.clear();
            residual(&x, &mut work);
            x[i] = saved;
            for j in 0..r.len() {
                column[j] = (work[j] - r[j]) / eps;
            }
        }
        let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let mut jtj: Vec<Vec<f64>> = columns
            .iter()
            .map(|a| columns.iter().map(|b| product(a, b)).collect())
            .collect();
        let mut gradient: Vec<_> = columns.iter().map(|c| -product(c, &r)).collect();
        // Freeze variables whose feasible direction points uphill.
        for (i, &(lo, hi)) in limits.iter().enumerate() {
            if (x[i] <= lo + 1e-9 && gradient[i] < 0.) || (x[i] >= hi - 1e-9 && gradient[i] > 0.) {
                gradient[i] = 0.;
                for j in 0..n {
                    jtj[i][j] = 0.;
                    jtj[j][i] = 0.;
                }
            }
        }
        if gradient.iter().all(|g| g.abs() < 1e-7) {
            return Some(Minimum { x, cost: value });
        }
        let mut improved = false;
        for _ in 0..12 {
            let mut h = jtj.clone();
            for (i, row) in h.iter_mut().enumerate() {
                row[i] += (jtj[i][i] + 1e-10) * damping;
            }
            if let Some(step) = cholesky(h, gradient.clone()) {
                let candidate: Vec<_> = (0..n)
                    .map(|i| (x[i] + step[i]).clamp(limits[i].0, limits[i].1))
                    .collect();
                work.clear();
                residual(&candidate, &mut work);
                let next = cost(&work);
                if next < value {
                    let reduction = value - next;
                    x = candidate;
                    std::mem::swap(&mut r, &mut work);
                    value = next;
                    if reduction < 1e-8 * (1. + value) {
                        return Some(Minimum { x, cost: value });
                    }
                    damping = (damping * 0.28).max(1e-9);
                    improved = true;
                    break;
                }
            }
            damping *= 5.;
        }
        if !improved {
            return Some(Minimum { x, cost: value });
        }
    }
    None
}

pub struct RefineInput<'a> {
    pub camera: &'a Camera,
    pub span: Span,
    pub controls: Controls,
    pub incoming: &'a [Detection],
    pub incoming_confidence: &'a [f32],
    pub outgoing: &'a [Detection],
    pub outgoing_confidence: &'a [f32],
    pub mark: BounceMark,
    pub spin: [f32; 2],
}

#[derive(Clone, Debug, Serialize)]
pub struct SharedFit {
    pub controls: Controls,
    pub time_s: f32,
    pub contact_m: Vec3,
    pub incoming_velocity_m_s: Vec3,
    pub outgoing_velocity_m_s: Vec3,
    pub outgoing_rms_px: f64,
    pub seed_separation_m: Option<f64>,
    pub timing_boundary: bool,
    pub outgoing_speed_supported: bool,
}

impl SharedFit {
    pub fn outgoing_at(&self, time_s: f32) -> (Vec3, Vec3) {
        let dt = f64::from(time_s - self.time_s);
        let (path, velocity) = integrate(self.outgoing_velocity_m_s.map(f64::from), dt, 4);
        let p = offset(self.contact_m.map(f64::from), path, 1.);
        (p.map(|x| x as f32), velocity.map(|x| x as f32))
    }
}

pub fn fit(input: &RefineInput<'_>) -> Result<SharedFit, &'static str> {
    if input.incoming.len() != input.incoming_confidence.len()
        || input.outgoing.len() != input.outgoing_confidence.len()
    {
        return Err("mismatched_detection_confidence");
    }
    if input.outgoing.len() < 4 {
        return Err("insufficient_outgoing_evidence");
    }
    let incoming = Incoming::new(input).ok_or("insufficient_incoming_evidence")?;
    let camera = Camera64::from(input.camera);
    let marked = incoming.marked;
    let weight_sum = input
        .outgoing_confidence
        .iter()
        .map(|&w| f64::from(w))
        .sum::<f64>()
        .max(1e-8);
    let outgoing = Outgoing {
        camera: &camera,
        observed: input
            .outgoing
            .iter()
            .zip(input.outgoing_confidence)
            .map(|(d, &w)| {
                (
                    d.time_s.into(),
                    d.pixel.map(f64::from),
                    (f64::from(w) / weight_sum).sqrt(),
                )
            })
            .collect(),
    };
    let (first, end) = input.mark.interval();
    let free_time = input.mark.sigma_s > 0. && end > first;
    let (first, end) = if free_time {
        (first.max(incoming.last), end.min(outgoing.observed[0].0))
    } else {
        (marked, marked)
    };
    if first > end {
        return Err("inconsistent_bounce_interval");
    }
    let movable_time = end - first > 1e-8;
    let t0 = marked.clamp(first, end);
    let soft = minimize(
        flatten(incoming.controls).to_vec(),
        &[UNBOUNDED; 18],
        |x, r| incoming.residual(&reshape(x), &camera, true, r),
    )
    .map_or(incoming.controls, |m| reshape(&m.x));
    let event = basis(marked, incoming.span).0;
    let anchor = apply(event, &soft);
    let pivot = (0..6)
        .max_by(|&i, &j| event[i].abs().total_cmp(&event[j].abs()))
        .unwrap();
    let initial_event = basis(t0, incoming.span).0;
    let unpack = |x: &[f64]| {
        let t = if movable_time {
            marked + x[20] / 60.
        } else {
            t0
        };
        let (b, v, _) = basis(t, incoming.span);
        let mut c = [[0.; 3]; 6];
        let mut src = x[..17].iter().copied();
        for (i, p) in c.iter_mut().enumerate() {
            for (j, a) in p.iter_mut().enumerate() {
                if i != pivot || j != 2 {
                    *a = src.next().unwrap();
                }
            }
        }
        c[pivot][2] = (RADIUS - apply(b, &c)[2]) / b[pivot];
        let mut point = apply(b, &c);
        point[2] = RADIUS;
        let vin = apply(v, &c);
        let vout = rebound_velocity(vin, x[17..20].try_into().unwrap());
        (t, c, point, vin, vout)
    };
    let from_seed = |seed: [f64; 2]| {
        let mut start = soft;
        let p = apply(initial_event, &start);
        let scale = dot(initial_event, initial_event);
        for i in 0..6 {
            for j in 0..2 {
                start[i][j] += initial_event[i] / scale * (seed[j] - p[j]);
            }
        }
        let mut params = flatten(start).to_vec();
        params.remove(3 * pivot + 2);
        let vin = apply(basis(t0, incoming.span).1, &start);
        let forward = unit([vin[0], vin[1], 0.]);
        let world = outgoing.initial_velocity([seed[0], seed[1], RADIUS], t0);
        let local = [
            dot(forward, world),
            -forward[1] * world[0] + forward[0] * world[1],
            world[2],
        ];
        params.extend(
            local
                .into_iter()
                .zip(REBOUND_VELOCITY)
                .map(|(v, (lo, hi))| v.clamp(lo + 0.001, hi - 0.001)),
        );
        let mut limits = vec![UNBOUNDED; 17];
        limits.extend(REBOUND_VELOCITY);
        if movable_time {
            params.push((t0 - marked) * 60.);
            limits.push(((first - marked) * 60., (end - marked) * 60.));
        }
        let optimum = minimize(params, &limits, |x, r| {
            let (t, c, p, _, v) = unpack(x);
            incoming.residual(&c, &camera, false, r);
            outgoing.residual(p, v, t, r);
            r.push(rebound_heading_prior(x[17..20].try_into().unwrap()));
            if movable_time {
                r.push((t - marked) / f64::from(input.mark.sigma_s));
            }
        })?;
        let (time, c, p, vin, vout) = unpack(&optimum.x);
        let px = outgoing.check(p, vout, time)?;
        (incoming.visible(&c, &camera, time) && forward_rebound(vin, vout)).then_some((
            optimum.cost,
            time,
            c,
            p,
            vin,
            vout,
            px,
        ))
    };
    let a = from_seed([anchor[0], anchor[1]]);
    let b = outgoing
        .initial_xy(marked)
        .and_then(|xy| from_seed(std::array::from_fn(|i| xy[i].clamp(XY[i].0, XY[i].1))));
    let disagreement = a
        .as_ref()
        .zip(b.as_ref())
        .map(|(a, b)| magnitude(sub(a.3, b.3)));
    if let Some((a, b)) = a.as_ref().zip(b.as_ref())
        && disagreement.is_some_and(|d| d > 0.25)
        && (a.0 - b.0).abs() < 0.5
        && (a.6 - b.6).abs() < 0.25
    {
        return Err("ambiguous_contact");
    }
    let (_, time, c, p, vin, vout, px) = a
        .into_iter()
        .chain(b)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or("unresolved_shared_fit")?;
    let boundary = movable_time && (time - first).min(end - time) < 0.0002;
    let span = outgoing.observed.last().unwrap().0 - outgoing.observed[0].0;
    // Velocities from a short monocular track need an independent stability check.
    let reliable = input.outgoing.len() >= 6
        && span >= 0.080
        && px <= 3.
        && !boundary
        && plausible_rebound_speed(vin, vout)
        && outgoing
            .independent_velocity(p, time)
            .is_some_and(|v| magnitude(sub(v, vout)) <= 3_f64.max(0.15 * magnitude(vout)));
    Ok(SharedFit {
        controls: c.map(|row| row.map(|x| x as f32)),
        time_s: time as f32,
        contact_m: p.map(|x| x as f32),
        incoming_velocity_m_s: vin.map(|x| x as f32),
        outgoing_velocity_m_s: vout.map(|x| x as f32),
        outgoing_rms_px: px,
        timing_boundary: boundary,
        seed_separation_m: disagreement,
        outgoing_speed_supported: reliable,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impact_speed_gate_rejects_large_speed_gain_and_reversed_direction() {
        let before = [21., 3., -7.];
        assert!(plausible_rebound_speed(before, [17., 1., 5.]));
        assert!(!plausible_rebound_speed(before, [58., 12., 9.]));
        assert!(!plausible_rebound_speed(before, [-17., -1., 5.]));
    }

    #[test]
    fn forward_constraint_follows_incoming_heading() {
        for before in [[21., 3., -7.], [-21., -3., -7.], [0., 21., -7.]] {
            let after = rebound_velocity(before, [17., 2., 5.]);
            assert!(forward_rebound(before, after));
            assert!(!forward_rebound(before, after.map(|x| -x)));
            assert!(!forward_rebound(
                before,
                rebound_velocity(before, [0., 17., 5.])
            ));
        }
        assert!(!forward_rebound([0., 0., -7.], [17., 0., 5.]));
    }

    #[test]
    fn heading_prior_prefers_alignment_without_fixing_speed() {
        for speed in [5., 20., 50.] {
            assert_eq!(rebound_heading_prior([speed, 0., 4.]), 0.);
        }
        assert!(rebound_heading_prior([16., 5., 4.]) > 0.);
        assert_eq!(rebound_heading_prior([0., 0., 0.]), 0.);
        assert_eq!(
            rebound_heading_prior([16., 5., 4.]),
            -rebound_heading_prior([16., -5., 4.])
        );
    }

    fn synthetic(direction: f64, reverse: bool, jitter: bool) -> (Fixture, V) {
        let camera = Camera {
            position_m: [0., -9., 3.],
            world_to_camera: [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]],
            focal_px: [900., 900.],
            principal_px: [960., 540.],
            image_size_px: [1920., 1080.],
        };
        let projection = Camera64::from(&camera);
        let span = (0., 0.35);
        let contact = [11., 5., RADIUS];
        let before = [20. * direction, 3. * direction, -6.];
        let sign = if reverse { -direction } else { direction };
        let after = [16. * sign, 2.4 * sign, 4.];
        let mut normal = vec![vec![0.; 6]; 6];
        let mut rhs = [[0.; 6]; 3];
        for i in 0..60 {
            let t = span.1 * i as f64 / 59.;
            let b = basis(t, span).0;
            let p = offset(contact, integrate(before, t - span.1, 16).0, 1.);
            for j in 0..6 {
                for k in 0..6 {
                    normal[j][k] += b[j] * b[k];
                }
                for axis in 0..3 {
                    rhs[axis][j] += b[j] * p[axis];
                }
            }
        }
        let axes = rhs.map(|r| cholesky(normal.clone(), r.to_vec()).unwrap());
        let c: C = std::array::from_fn(|i| std::array::from_fn(|j| axes[j][i]));
        let detection = |time_s: f64, p| Detection {
            time_s: time_s as f32,
            pixel: projection.project(p).0.map(|x| x as f32),
        };
        let detections = (0..21)
            .map(|i| {
                let t = 0.33 * i as f64 / 20.;
                detection(t, apply(basis(t, span).0, &c))
            })
            .collect();
        let selected = (1..10)
            .map(|i| {
                let dt = i as f64 / 60.;
                detection(span.1 + dt, offset(contact, integrate(after, dt, 4).0, 1.))
            })
            .collect();
        (
            Fixture {
                camera,
                span: (span.0 as f32, span.1 as f32),
                controls: c.map(|p| p.map(|x| x as f32)),
                detections,
                confidence: vec![1.; 21],
                selected,
                mark: BounceMark {
                    time_s: if jitter { 0.346 } else { 0.35 },
                    sigma_s: if jitter { 0.008 } else { 0. },
                    half_interval_s: Some(if jitter { 0.016 } else { 0. }),
                },
                spin: [0., 0.],
            },
            after,
        )
    }

    #[test]
    fn shared_fit_recovers_forward_rebounds_with_fixed_and_free_time() {
        for direction in [1., -1.] {
            for jitter in [false, true] {
                let (fixture, expected) = synthetic(direction, false, jitter);
                let fitted = fixture.fit().expect("clean forward rebound should fit");
                let before = fitted.incoming_velocity_m_s.map(f64::from);
                let after = fitted.outgoing_velocity_m_s.map(f64::from);
                assert!(forward_rebound(before, after));
                assert!(magnitude(sub(after, expected)) < if jitter { 2. } else { 0.3 });
            }
        }
    }

    #[test]
    fn shared_fit_rejects_backward_evidence() {
        for direction in [1., -1.] {
            let (fixture, _) = synthetic(direction, true, false);
            assert!(fixture.fit().is_err());
        }
    }

    #[test]
    fn rebound_observations_can_exceed_heading_prior_scale() {
        for direction in [1., -1.] {
            let (mut fixture, _) = synthetic(direction, false, false);
            // Make the sideways kick visible across the image, rather than along depth.
            fixture.camera.position_m = [-9., 0., 3.];
            fixture.camera.world_to_camera = [[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]];
            let camera = Camera64::from(&fixture.camera);
            let c = fixture.controls.map(|p| p.map(f64::from));
            for detection in &mut fixture.detections {
                let p = apply(basis(f64::from(detection.time_s), (0., 0.35)).0, &c);
                detection.pixel = camera.project(p).0.map(|x| x as f32);
            }
            fixture.selected = (1..=18)
                .map(|i| Detection {
                    time_s: 0.35 + i as f32 / 60.,
                    pixel: [0.; 2],
                })
                .collect();
            for detection in &mut fixture.selected {
                let elapsed = f64::from(detection.time_s) - 0.35;
                let p = offset(
                    [11., 5., RADIUS],
                    integrate([16. * direction, 10. * direction, 4.], elapsed, 4).0,
                    1.,
                );
                detection.pixel = camera.project(p).0.map(|x| x as f32);
            }
            let fit = fixture.fit().expect("observed sideways kick should fit");
            let before = fit.incoming_velocity_m_s.map(f64::from);
            let after = fit.outgoing_velocity_m_s.map(f64::from);
            let angle = (before[0] * after[1] - before[1] * after[0])
                .atan2(before[0] * after[0] + before[1] * after[1]);
            assert!(angle > REBOUND_HEADING_SD);
        }
    }

    #[test]
    fn longer_selection_stops_at_track_gaps() {
        let detections: Vec<_> = (1..=36)
            .map(|i| Detection {
                time_s: i as f32 / 60.,
                pixel: [500. + 8. * i as f32, 300. + 0.06 * (i * i) as f32],
            })
            .collect();
        let initial = select(&detections[..9], 0., 1920., 1. / 60.);
        let all = extend(&detections, &initial, 1920., 1. / 60.);
        assert_eq!(all.last(), Some(&35));
        let broken: Vec<_> = detections
            .into_iter()
            .filter(|d| d.time_s < 0.25 || d.time_s >= 0.4)
            .collect();
        let selected = extend(&broken, &initial, 1920., 1. / 60.);
        assert!(broken[*selected.last().unwrap()].time_s < 0.25);
    }
}

#[derive(Deserialize)]
pub struct Fixture {
    pub camera: Camera,
    pub span: Span,
    pub controls: Controls,
    pub detections: Vec<Detection>,
    pub confidence: Vec<f32>,
    pub selected: Vec<Detection>,
    pub mark: BounceMark,
    pub spin: [f32; 2],
}

impl Fixture {
    pub fn fit(&self) -> Result<SharedFit, &'static str> {
        fit(&RefineInput {
            camera: &self.camera,
            span: self.span,
            controls: self.controls,
            incoming: &self.detections,
            incoming_confidence: &self.confidence,
            outgoing: &self.selected,
            outgoing_confidence: &vec![1.; self.selected.len()],
            mark: self.mark,
            spin: self.spin,
        })
    }
}
