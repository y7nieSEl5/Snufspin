//! CPU inference for marked rebounds with a shared court contact and two RK4 arcs.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use snufspin_shot::physics::{
    AeroParams, BALL_RADIUS_M, BounceParams, FlightState, GRAVITY_M_S2, Vector3,
};
use std::path::Path;

use crate::{
    geometry::Camera,
    read_json,
    two_arc::{Camera64, cholesky, minimize, rebound_velocity},
    write_json,
};

const DIM: usize = 11;
const PX_SD: f64 = 2.5;
pub(crate) const DEFAULT_DEPTH_SIGMA_M: f64 = 1.5;
const HUBER_TRANSITION: f64 = 2.5;
const MIN_CONFIDENCE: f64 = 0.15;
// The first outgoing measurement brackets the impact with the last incoming
// one. Later gaps are occlusions within the same continuous rebound.
pub(crate) const IMPACT_GAP_S: f64 = 0.225;
// Nine 59.94 Hz intervals take 150.15 ms.
pub(crate) const REBOUND_GAP_S: f64 = 0.151;
const MAX_FLIGHT_SPEED_M_S: f64 = 100.0;
const RAD_PER_RPM: f64 = std::f64::consts::TAU / 60.0;
const TOP_RANGE: (f64, f64) = (-2000.0 * RAD_PER_RPM, 3000.0 * RAD_PER_RPM);
const SIDE_LIMIT: f64 = 3000.0 * RAD_PER_RPM;
const TOP_SPIN_PRIOR_RAD_S: f64 = 200.0;
const SIDE_SPIN_PRIOR_RAD_S: f64 = 80.0;

type Params = [f64; DIM];
type Matrix = [[f64; DIM]; DIM];

#[derive(Clone, Copy, Deserialize)]
pub(crate) struct Pixel {
    pub(crate) time_s: f64,
    pub(crate) pixel: [f64; 2],
    pub(crate) confidence: f64,
}

#[derive(Deserialize)]
pub(crate) struct View {
    pub(crate) camera: Camera,
    pub(crate) incoming: Vec<Pixel>,
    pub(crate) outgoing: Vec<Pixel>,
}

#[derive(Deserialize)]
pub(crate) struct Seed {
    pub(crate) time_s: f64,
    pub(crate) landing_xy_m: [f64; 2],
    pub(crate) incoming_velocity_m_s: Vector3,
    pub(crate) outgoing_velocity_m_s: Option<Vector3>,
    pub(crate) spin_rad_s: [f64; 2],
    /// Range from the first camera to the ball at its incoming midpoint.
    pub(crate) depth_m: Option<f64>,
}

#[derive(Deserialize)]
pub(crate) struct Case {
    pub(crate) id: String,
    pub(crate) views: Vec<View>,
    pub(crate) seed: Seed,
    /// The caller cuts tracks at the next hit or bounce. The refiner also
    /// stops at a gap or the requested 300–600 ms elapsed-time limit.
    pub(crate) rebound_window_s: Option<f64>,
    pub(crate) depth_anchor_sigma_m: Option<f64>,
}

#[derive(Clone, Copy)]
struct Measurement {
    view: usize,
    pixel: Pixel,
}

#[derive(Clone, Copy, clap::Args)]
pub(crate) struct Surface {
    #[arg(long, default_value_t = 1.8)]
    pub(crate) forward_sigma: f64,
    #[arg(long, default_value_t = 0.70)]
    pub(crate) friction: f64,
    #[arg(long, default_value_t = 0.10)]
    pub(crate) tangential_restitution: f64,
}

impl Surface {
    fn bounce(self) -> BounceParams {
        BounceParams {
            friction: self.friction,
            tangential_restitution: self.tangential_restitution,
            ..BounceParams::default()
        }
    }
}

struct Problem {
    surface: Surface,
    cameras: Vec<Camera64>,
    incoming: Vec<Measurement>,
    outgoing: Vec<Measurement>,
    earliest_bounce: f64,
    latest_bounce: f64,
    depth_anchor: Option<(f64, f64, f64)>,
}

fn inliers(camera: &Camera, pixels: &[Pixel]) -> Result<Vec<Pixel>, &'static str> {
    if pixels.iter().any(|p| {
        !p.time_s.is_finite()
            || !(0.0..=1.0).contains(&p.confidence)
            || !camera.contains(p.pixel.map(|v| v as f32))
    }) || pixels.windows(2).any(|p| p[0].time_s >= p[1].time_s)
    {
        return Err("invalid_observations");
    }
    Ok(pixels
        .iter()
        .copied()
        .filter(|p| p.confidence >= MIN_CONFIDENCE)
        .collect())
}

fn spin_prior_residual(spin_rad_s: f64, scale_rad_s: f64) -> f64 {
    let normalized = spin_rad_s / scale_rad_s;
    if normalized.abs() <= 1.0 {
        normalized
    } else {
        // Half the squared residual is the Huber loss with a unit transition.
        (2.0 * normalized.abs() - 1.0).sqrt().copysign(normalized)
    }
}

impl Problem {
    fn new(case: &Case) -> Result<Self, &'static str> {
        let window = case.rebound_window_s.unwrap_or(0.6);
        if !(0.3..=0.6).contains(&window) || case.views.is_empty() {
            return Err("invalid_window_or_camera");
        }
        let mut cameras = Vec::new();
        let mut incoming = Vec::new();
        let mut outgoing = Vec::new();
        let mut depth_anchor = None;
        for (view, input) in case.views.iter().enumerate() {
            input.camera.validate().map_err(|_| "invalid_camera")?;
            cameras.push(Camera64::from(&input.camera));
            let pre = inliers(&input.camera, &input.incoming)?;
            let post = inliers(&input.camera, &input.outgoing)?;
            let Some((first, last)) = pre.first().zip(pre.last()) else {
                continue;
            };
            if view == 0
                && let Some(depth) = case.seed.depth_m.filter(|d| d.is_finite() && *d > 0.0)
            {
                let sigma = case.depth_anchor_sigma_m.unwrap_or(DEFAULT_DEPTH_SIGMA_M);
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Err("invalid_depth_sigma");
                }
                depth_anchor = Some((0.5 * (first.time_s + last.time_s), depth, sigma));
            }
            let mut previous = last.time_s;
            let mut max_gap = IMPACT_GAP_S;
            incoming.extend(pre.iter().copied().map(|pixel| Measurement { view, pixel }));
            for pixel in post {
                if pixel.time_s <= previous {
                    return Err("overlapping_arcs");
                }
                if pixel.time_s - previous > max_gap || pixel.time_s - last.time_s > window {
                    break;
                }
                previous = pixel.time_s;
                max_gap = REBOUND_GAP_S;
                outgoing.push(Measurement { view, pixel });
            }
        }
        incoming.sort_by(|a, b| b.pixel.time_s.total_cmp(&a.pixel.time_s));
        outgoing.sort_by(|a, b| a.pixel.time_s.total_cmp(&b.pixel.time_s));
        if incoming.len() < 6 || outgoing.len() < 4 {
            return Err("insufficient_two_arc_support");
        }
        let earliest_bounce = incoming[0].pixel.time_s;
        let latest_bounce = outgoing[0].pixel.time_s;
        if latest_bounce < earliest_bounce {
            return Err("overlapping_arcs");
        }
        let incoming_span = earliest_bounce - incoming.last().unwrap().pixel.time_s;
        if !(0.10..=8.0).contains(&incoming_span)
            || outgoing.last().unwrap().pixel.time_s - latest_bounce < 0.045
        {
            return Err("insufficient_two_arc_span");
        }
        Ok(Self {
            surface: Surface {
                forward_sigma: 1.8,
                friction: 0.70,
                tangential_restitution: 0.10,
            },
            cameras,
            incoming,
            outgoing,
            earliest_bounce,
            latest_bounce,
            depth_anchor,
        })
    }

    fn seed_and_bounds(&self, seed: &Seed) -> (Params, [(f64, f64); DIM]) {
        let [vx, vy, vz] = seed.incoming_velocity_m_s;
        let impact = Impact {
            time_s: seed.time_s,
            position_m: [seed.landing_xy_m[0], seed.landing_xy_m[1], BALL_RADIUS_M],
            incoming_m_s: [vx, vy, vz.clamp(-35.0, -0.35)],
            outgoing_local_m_s: [0.0; 3],
            spin_rad_s: seed.spin_rad_s,
        };
        let [fx, fy] = impact.heading();
        let h = vx.hypot(vy).max(1e-5);
        let [ox, oy, oz] = seed
            .outgoing_velocity_m_s
            .unwrap_or_else(|| impact.cross_state(self.surface).velocity_m_s);
        let ratio = [
            (fx * ox + fy * oy) / h,
            (fx * oy - fy * ox) / (0.35 * h + 1.5),
            oz / -impact.incoming_m_s[2],
        ];
        let bounds = [
            (self.earliest_bounce, self.latest_bounce),
            (-10.0, 34.0),
            (-12.0, 23.0),
            (-60.0, 60.0),
            (-60.0, 60.0),
            (-35.0, -0.35),
            (0.25, 1.05),
            (-1.0, 1.0),
            (0.40, 0.95),
            TOP_RANGE,
            (-SIDE_LIMIT, SIDE_LIMIT),
        ];
        let mut x = [
            seed.time_s,
            seed.landing_xy_m[0],
            seed.landing_xy_m[1],
            vx,
            vy,
            impact.incoming_m_s[2],
            ratio[0],
            ratio[1],
            ratio[2],
            seed.spin_rad_s[0],
            seed.spin_rad_s[1],
        ];
        for (v, (lo, hi)) in x.iter_mut().zip(bounds) {
            *v = v.clamp(lo, hi);
        }
        (x, bounds)
    }

    fn states(&self, impact: Impact) -> Option<(Vec<FlightState>, Vec<FlightState>)> {
        if impact.incoming_m_s[0].hypot(impact.incoming_m_s[1]) < 0.5 {
            return None;
        }
        Some((
            propagate(impact.time_s, impact.incoming(), &self.incoming)?,
            propagate(impact.time_s, impact.outgoing(self.surface), &self.outgoing)?,
        ))
    }

    fn residual(&self, impact: Impact, out: &mut Vec<f64>, robust: bool) {
        let Some((incoming, outgoing)) = self.states(impact) else {
            out.resize(2 * (self.incoming.len() + self.outgoing.len()) + 6, 1e6);
            return;
        };
        for (obs, state) in self
            .incoming
            .iter()
            .chain(&self.outgoing)
            .zip(incoming.iter().chain(&outgoing))
        {
            let (pixel, z) = self.cameras[obs.view].project(state.position_m);
            let scale = obs.pixel.confidence.sqrt() / PX_SD;
            let [x, y] = std::array::from_fn(|i| (pixel[i] - obs.pixel.pixel[i]) * scale);
            let norm = x.hypot(y);
            if z <= 0.05 {
                out.extend([1e5 + z.abs() * 100.0; 2]);
            } else if robust && norm > HUBER_TRANSITION {
                // This rescaling makes squared loss equal to vector Huber loss.
                let factor = (HUBER_TRANSITION * (2.0 * norm - HUBER_TRANSITION)).sqrt() / norm;
                out.extend([x * factor, y * factor]);
            } else {
                out.extend([x, y]);
            }
        }
        let [vf, vl, vz] = impact.outgoing_local_m_s;
        let [fx, fy] = impact.heading();
        let prediction = impact.cross_state(self.surface).velocity_m_s;
        out.extend([
            vl.atan2(vf) / 7.0_f64.to_radians(),
            (vf - (fx * prediction[0] + fy * prediction[1])) / self.surface.forward_sigma,
            (-vz / impact.incoming_m_s[2] - 0.74) / 0.08,
            spin_prior_residual(impact.spin_rad_s[0], TOP_SPIN_PRIOR_RAD_S),
            spin_prior_residual(impact.spin_rad_s[1], SIDE_SPIN_PRIOR_RAD_S),
            self.depth_anchor.map_or(0.0, |(t, depth, sigma)| {
                let p = aero()
                    .integrate(impact.incoming(), t - impact.time_s)
                    .position_m;
                (self.cameras[0].distance(p) - depth) / sigma
            }),
        ]);
    }
}

#[derive(Clone, Copy)]
struct Impact {
    time_s: f64,
    position_m: Vector3,
    incoming_m_s: Vector3,
    outgoing_local_m_s: Vector3,
    spin_rad_s: [f64; 2],
}

impl Impact {
    fn from_ratios(x: &[f64]) -> Self {
        let mut impact = Self::from_physical(x);
        let h = x[3].hypot(x[4]);
        impact.outgoing_local_m_s = [x[6] * h, x[7] * (0.35 * h + 1.5), -x[8] * x[5]];
        impact
    }

    fn from_physical(x: &[f64]) -> Self {
        Self {
            time_s: x[0],
            position_m: [x[1], x[2], BALL_RADIUS_M],
            incoming_m_s: [x[3], x[4], x[5]],
            outgoing_local_m_s: [x[6], x[7], x[8]],
            spin_rad_s: [x[9], x[10]],
        }
    }

    fn physical(self) -> Params {
        let [x, y, _] = self.position_m;
        let [vx, vy, vz] = self.incoming_m_s;
        let [vf, vl, vo] = self.outgoing_local_m_s;
        let [top, side] = self.spin_rad_s;
        [self.time_s, x, y, vx, vy, vz, vf, vl, vo, top, side]
    }

    fn heading(self) -> [f64; 2] {
        let [vx, vy, _] = self.incoming_m_s;
        let h = vx.hypot(vy).max(1e-5);
        [vx / h, vy / h]
    }

    fn incoming(self) -> FlightState {
        let [fx, fy] = self.heading();
        let [top, side] = self.spin_rad_s;
        FlightState {
            position_m: self.position_m,
            velocity_m_s: self.incoming_m_s,
            spin_rad_s: [-fy * top, fx * top, side],
        }
    }

    fn cross_state(self, surface: Surface) -> FlightState {
        surface.bounce().bounce(self.incoming())
    }

    fn outgoing(self, surface: Surface) -> FlightState {
        FlightState {
            velocity_m_s: rebound_velocity(self.incoming_m_s, self.outgoing_local_m_s),
            ..self.cross_state(surface)
        }
    }
}

pub(crate) fn aero() -> AeroParams {
    AeroParams {
        spin_decay_per_s: 0.05,
        ..AeroParams::default()
    }
}

fn propagate(
    mut time: f64,
    mut state: FlightState,
    observations: &[Measurement],
) -> Option<Vec<FlightState>> {
    let mut states = Vec::with_capacity(observations.len());
    for obs in observations {
        let next_time = obs.pixel.time_s;
        state = aero().integrate(state, next_time - time);
        time = next_time;
        let speed_squared = state.velocity_m_s.iter().map(|v| v * v).sum::<f64>();
        if !state.position_m.into_iter().all(f64::is_finite)
            || state.position_m[2] < BALL_RADIUS_M - 0.08
            || !(0.0..=MAX_FLIGHT_SPEED_M_S.powi(2)).contains(&speed_squared)
        {
            return None;
        }
        states.push(state);
    }
    Some(states)
}

pub(crate) fn inverse_normal<const N: usize>(
    columns: &[Vec<f64>],
    weights: &[f64],
) -> Option<[[f64; N]; N]> {
    let normal: [[f64; N]; N] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            columns[i]
                .iter()
                .zip(&columns[j])
                .zip(weights)
                .map(|((a, b), w)| a * b * w)
                .sum()
        })
    });
    let scale: [f64; N] = std::array::from_fn(|i| normal[i][i].sqrt());
    if scale.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return None;
    }
    let normalized: Vec<Vec<_>> = (0..N)
        .map(|i| {
            (0..N)
                .map(|j| normal[i][j] / (scale[i] * scale[j]))
                .collect()
        })
        .collect();
    let mut covariance = [[0.0; N]; N];
    for j in 0..N {
        let mut rhs = vec![0.0; N];
        rhs[j] = 1.0;
        let column = cholesky(normalized.clone(), rhs)?;
        if column[j] > 1e9 || column.iter().any(|v| !v.is_finite()) {
            return None;
        }
        for i in 0..N {
            covariance[i][j] = column[i] / (scale[i] * scale[j]);
        }
    }
    Some(covariance)
}

fn covariance(problem: &Problem, impact: Impact) -> (Option<Matrix>, Option<f64>) {
    let mut x = impact.physical();
    let mut raw = Vec::new();
    let mut plus = Vec::new();
    let mut minus = Vec::new();
    problem.residual(impact, &mut raw, false);
    let columns: Vec<_> = (0..DIM)
        .map(|i| {
            let saved = x[i];
            let step = 1e-5 * (1.0 + saved.abs());
            x[i] = saved + step;
            plus.clear();
            problem.residual(Impact::from_physical(&x), &mut plus, false);
            x[i] = saved - step;
            minus.clear();
            problem.residual(Impact::from_physical(&x), &mut minus, false);
            x[i] = saved;
            plus.iter()
                .zip(&minus)
                .map(|(a, b)| (a - b) / (2.0 * step))
                .collect()
        })
        .collect();
    let pixel_count = raw.len() - 6;
    let mut weights = vec![1.0; raw.len()];
    for (pair, w) in raw[..pixel_count]
        .chunks_exact(2)
        .zip(weights.chunks_exact_mut(2))
    {
        let norm = pair[0].hypot(pair[1]);
        w.fill((HUBER_TRANSITION / norm).min(1.0));
    }
    // Inflate the covariance if the assumed pixel noise underestimates the residuals.
    let variance = (raw[..pixel_count]
        .iter()
        .zip(&weights)
        .map(|(r, w)| r * r * w)
        .sum::<f64>()
        / (pixel_count.saturating_sub(DIM).max(1) as f64))
        .max(1.0);
    let posterior = inverse_normal::<DIM>(&columns, &weights)
        .map(|matrix| matrix.map(|row| row.map(|v| v * variance)));
    // Reporting must not rely on the neural range or zero-centered spin priors.
    weights[pixel_count + 3..].fill(0.0);
    let sigma_top =
        inverse_normal::<DIM>(&columns, &weights).map(|matrix| (matrix[9][9] * variance).sqrt());
    (posterior, sigma_top.filter(|s| s.is_finite()))
}

#[derive(Serialize)]
pub(crate) struct SpinReport {
    status: &'static str,
    class: Option<&'static str>,
    rpm: Option<f64>,
    sigma_top_rad_s: Option<f64>,
}

pub(crate) fn spin_report(top_rad_s: f64, sigma_top_rad_s: Option<f64>) -> SpinReport {
    let rpm = top_rad_s / RAD_PER_RPM;
    let class = if rpm > 300.0 {
        "topspin"
    } else if rpm < -300.0 {
        "slice"
    } else {
        "flat"
    };
    let sigma = sigma_top_rad_s.unwrap_or(f64::INFINITY);
    SpinReport {
        status: if sigma < 40.0 {
            "rpm_and_class"
        } else if sigma < 100.0 {
            "class_only"
        } else {
            "abstain"
        },
        class: (sigma < 100.0).then_some(class),
        rpm: (sigma < 40.0).then_some(rpm),
        sigma_top_rad_s,
    }
}

#[derive(Serialize)]
struct Sample {
    view: usize,
    time_s: f64,
    position_m: Vector3,
    velocity_m_s: Vector3,
    residual_px: f64,
}

fn sample_output(problem: &Problem, state: FlightState, obs: Measurement) -> Sample {
    let (p, _) = problem.cameras[obs.view].project(state.position_m);
    Sample {
        view: obs.view,
        time_s: obs.pixel.time_s,
        position_m: state.position_m,
        velocity_m_s: state.velocity_m_s,
        residual_px: (p[0] - obs.pixel.pixel[0]).hypot(p[1] - obs.pixel.pixel[1]),
    }
}

#[derive(Serialize)]
pub(crate) struct Fit {
    pub(crate) time_s: f64,
    pub(crate) contact_m: Vector3,
    incoming_velocity_m_s: Vector3,
    outgoing_velocity_m_s: Vector3,
    outgoing_local_m_s: Vector3,
    timing_interval_s: [f64; 2],
    spin: SpinReport,
    // Coordinates match the 11 physical parameters, including the local velocity.
    covariance: Option<Matrix>,
    cost: f64,
    incoming: Vec<Sample>,
    outgoing: Vec<Sample>,
    #[serde(skip)]
    impact: Impact,
    #[serde(skip)]
    surface: Surface,
}

impl Fit {
    pub(crate) fn spin_with_sigma_scale(&self, scale: f64) -> SpinReport {
        let sigma = self
            .spin
            .sigma_top_rad_s
            .map(|sigma| sigma * scale)
            .filter(|sigma| sigma.is_finite());
        spin_report(self.impact.spin_rad_s[0], sigma)
    }

    pub(crate) fn support(&self) -> (f64, f64) {
        (
            self.incoming[0].time_s,
            self.outgoing.last().unwrap().time_s,
        )
    }

    pub(crate) fn at(&self, time_s: f64) -> Vector3 {
        let dt = time_s - self.time_s;
        let state = if dt <= 0.0 {
            self.impact.incoming()
        } else {
            self.impact.outgoing(self.surface)
        };
        aero().integrate(state, dt).position_m
    }
}

pub(crate) fn fit(case: &Case) -> Result<Fit, &'static str> {
    solve(Problem::new(case)?, case)
}

pub(crate) fn fit_surface(case: &Case, surface: Surface) -> Result<Fit, &'static str> {
    let mut problem = Problem::new(case)?;
    problem.surface = surface;
    solve(problem, case)
}

fn solve(problem: Problem, case: &Case) -> Result<Fit, &'static str> {
    let (seed, bounds) = problem.seed_and_bounds(&case.seed);
    let mut attempts = vec![seed];
    if problem.states(Impact::from_ratios(&seed)).is_none() {
        // Bounded lower-speed starts can recover a noisy seed whose backward
        // integration diverges or crosses the court.
        let incoming_time = seed[0] - problem.incoming.last().unwrap().pixel.time_s;
        for (horizontal_factor, vertical_factor) in [(0.8, 1.0), (0.65, 1.25), (0.5, 1.5)] {
            let mut start = seed;
            start[3..5].iter_mut().for_each(|v| *v *= horizontal_factor);
            start[5] = (start[5] * vertical_factor)
                .min(-0.52 * GRAVITY_M_S2 * incoming_time)
                .clamp(-35.0, -0.35);
            start[9..].fill(0.0);
            attempts.push(start);
        }
    }
    let optimum = attempts
        .into_iter()
        .filter(|x| problem.states(Impact::from_ratios(x)).is_some())
        .filter_map(|x| {
            minimize(x.to_vec(), &bounds, |x, out| {
                problem.residual(Impact::from_ratios(x), out, true)
            })
        })
        .min_by(|a, b| a.cost.total_cmp(&b.cost))
        .ok_or("no_finite_fit")?;
    let impact = Impact::from_ratios(&optimum.x);
    let (before, after) = problem.states(impact).ok_or("nonphysical_fit")?;
    let mut incoming: Vec<_> = before
        .into_iter()
        .zip(&problem.incoming)
        .map(|(s, &o)| sample_output(&problem, s, o))
        .collect();
    incoming.reverse();
    let outgoing: Vec<_> = after
        .into_iter()
        .zip(&problem.outgoing)
        .map(|(s, &o)| sample_output(&problem, s, o))
        .collect();
    for arc in [&incoming, &outgoing] {
        if 5 * arc.iter().filter(|p| p.residual_px <= 8.0).count() < 3 * arc.len() {
            return Err("reprojection_support");
        }
    }
    let (covariance, sigma_top) = covariance(&problem, impact);
    Ok(Fit {
        time_s: impact.time_s,
        contact_m: impact.position_m,
        incoming_velocity_m_s: impact.incoming_m_s,
        surface: problem.surface,
        outgoing_velocity_m_s: impact.outgoing(problem.surface).velocity_m_s,
        outgoing_local_m_s: impact.outgoing_local_m_s,
        timing_interval_s: [problem.earliest_bounce, problem.latest_bounce],
        spin: spin_report(impact.spin_rad_s[0], sigma_top),
        covariance,
        cost: optimum.cost,
        incoming,
        outgoing,
        impact,
    })
}

pub(crate) fn run(cases: &Path, output: &Path) -> Result<()> {
    let cases: Vec<Case> = read_json(cases)?;
    let result: Vec<_> = cases.iter().map(|case| match fit(case) {
        Ok(fit) => serde_json::json!({ "id": case.id, "fit": fit }),
        Err(reason) => serde_json::json!({ "id": case.id, "reason": reason, "spin": spin_report(0.0, None) }),
    }).collect();
    write_json(output, &result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::look_at;

    #[test]
    fn spin_prior_is_quadratic_near_zero_and_linear_in_the_tail() {
        assert_eq!(spin_prior_residual(100.0, TOP_SPIN_PRIOR_RAD_S), 0.5);
        assert_eq!(spin_prior_residual(-80.0, SIDE_SPIN_PRIOR_RAD_S), -1.0);
        for spin in [160.0, -160.0] {
            let residual = spin_prior_residual(spin, SIDE_SPIN_PRIOR_RAD_S);
            assert_eq!(residual.signum(), spin.signum());
            assert!((0.5 * residual.powi(2) - 1.5).abs() < 1e-12);
        }
    }

    fn case() -> (Impact, Case) {
        let surface = Surface {
            forward_sigma: 1.8,
            friction: 0.70,
            tangential_restitution: 0.10,
        };
        let mut truth = Impact {
            time_s: 0.506,
            position_m: [13.0, 5.2, BALL_RADIUS_M],
            incoming_m_s: [20.0, 1.3, -6.4],
            outgoing_local_m_s: [0.0; 3],
            spin_rad_s: [130.0, 40.0],
        };
        let [fx, fy] = truth.heading();
        let [vx, vy, vz] = truth.cross_state(surface).velocity_m_s;
        truth.outgoing_local_m_s = [fx * vx + fy * vy, fx * vy - fy * vx, vz];
        let camera = look_at([30.0, 7.0, 2.6], [11.0, 5.4, 1.1], 1200.0);
        let project = |i| {
            let time_s = f64::from(i) / 60.0;
            let dt = time_s - truth.time_s;
            let state = if dt < 0.0 {
                truth.incoming()
            } else {
                truth.outgoing(surface)
            };
            let xyz = aero().integrate(state, dt).position_m;
            Pixel {
                time_s,
                pixel: Camera64::from(&camera).project(xyz).0,
                confidence: 1.0,
            }
        };
        let incoming = (0..31).map(project).collect();
        let outgoing = (31..62).map(project).collect();
        let seed = Seed {
            time_s: 0.512,
            landing_xy_m: [12.4, 5.7],
            incoming_velocity_m_s: [21.5, 0.8, -6.0],
            outgoing_velocity_m_s: None,
            spin_rad_s: [70.0, 10.0],
            depth_m: None,
        };
        (
            truth,
            Case {
                id: "nominal".into(),
                views: vec![View {
                    camera,
                    incoming,
                    outgoing,
                }],
                seed,
                rebound_window_s: None,
                depth_anchor_sigma_m: None,
            },
        )
    }

    #[test]
    fn incoming_range_sigma_defaults_and_validates() {
        let (_, mut case) = case();
        case.seed.depth_m = Some(15.);
        assert_eq!(Problem::new(&case).unwrap().depth_anchor.unwrap().2, 1.5);
        case.depth_anchor_sigma_m = Some(4.);
        assert_eq!(Problem::new(&case).unwrap().depth_anchor.unwrap().2, 4.);
        case.depth_anchor_sigma_m = Some(0.);
        assert_eq!(fit(&case).err(), Some("invalid_depth_sigma"));
        case.seed.depth_m = None;
        assert!(Problem::new(&case).unwrap().depth_anchor.is_none());
    }

    #[test]
    fn recovers_a_subframe_contact_from_a_perturbed_seed() {
        let (truth, case) = case();
        let result = fit(&case).unwrap();
        assert!((result.time_s - truth.time_s).abs() < 0.008);
        assert!((result.contact_m[0] - truth.position_m[0]).abs() < 0.12);
        assert!((result.contact_m[1] - truth.position_m[1]).abs() < 0.07);
        assert_eq!(result.contact_m[2], BALL_RADIUS_M);
        assert!(result.outgoing.last().unwrap().time_s - result.time_s > 0.45);
        assert!(result.covariance.is_some());
        let sigma = result.spin.sigma_top_rad_s.unwrap();
        let unchanged = result.spin_with_sigma_scale(1.0);
        assert_eq!(unchanged.rpm, result.spin.rpm);
        assert_eq!(unchanged.sigma_top_rad_s, Some(sigma));
        let coarse = result.spin_with_sigma_scale(45.0 / sigma);
        assert_eq!(coarse.status, "class_only");
        assert!(coarse.class.is_some());
        assert_eq!(coarse.rpm, None);
        let abstained = result.spin_with_sigma_scale(110.0 / sigma);
        assert_eq!(abstained.status, "abstain");
        assert_eq!(abstained.class, None);
    }

    #[test]
    fn brackets_a_missing_contact_and_keeps_the_rebound_after_a_brief_gap() {
        let (truth, mut case) = case();
        let view = &mut case.views[0];
        view.incoming.truncate(25);
        view.outgoing.drain(..6);
        view.outgoing.drain(2..8);
        let problem = Problem::new(&case).unwrap();
        assert_eq!(problem.earliest_bounce, 24. / 60.);
        assert_eq!(problem.latest_bounce, 37. / 60.);
        assert!(problem.outgoing.len() > 10);
        let result = fit(&case).unwrap();
        assert!((result.time_s - truth.time_s).abs() < 0.01);
        case.views[0].incoming.pop();
        assert_eq!(fit(&case).err(), Some("insufficient_two_arc_support"));
    }

    #[test]
    fn stops_at_gaps_and_abstains_without_two_arcs() {
        let (_, mut case) = case();
        case.views[0].outgoing.drain(7..20);
        let problem = Problem::new(&case).unwrap();
        assert_eq!(problem.outgoing.len(), 7);
        case.views[0].outgoing.clear();
        assert_eq!(fit(&case).err(), Some("insufficient_two_arc_support"));
        assert_eq!(spin_report(100.0, None).status, "abstain");
        assert_eq!(spin_report(100.0, Some(40.0)).rpm, None);
        assert_eq!(spin_report(100.0, Some(100.0)).class, None);
        assert!(spin_report(100.0, Some(39.0)).rpm.is_some());
    }
}
