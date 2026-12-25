//! Optional second pass over a selected Stage 2 airborne spline.
use crate::{
    geometry::Camera,
    read_json,
    two_arc::{Camera64, minimize_with_step},
    two_arc_ode::{aero, inverse_normal, spin_report},
    write_json,
};
use serde::Deserialize;
use serde_json::{Value, json};
use snufspin_shot::physics::{FlightState, Vector3};
use std::path::Path;

const TIME_SD: f64 = 0.025;
const TIME_LIMIT: f64 = 3. * TIME_SD;
const NET: f64 = 11.885;
#[derive(Deserialize)]
struct Pixel {
    time_s: f64,
    pixel: [f64; 2],
}
#[derive(Deserialize)]
struct Contact {
    time: f64,
    player: Option<[f64; 2]>,
    overhead: bool,
    neighbor: Option<Vector3>,
    neighbor_velocity: Option<Vector3>,
}
#[derive(Deserialize)]
struct Case {
    id: String,
    camera: Camera,
    detections: Vec<Pixel>,
    epoch: f64,
    initial: [f64; 8],
    midpoint: Option<[f64; 2]>,
    contacts: Vec<Contact>,
    net: Option<f64>,
    sweep: Option<[f64; 2]>,
    times: Vec<f64>,
    #[serde(default)]
    disable_clearance: bool,
    #[serde(default)]
    fixed_times: bool,
    #[serde(default)]
    audit_speed: bool,
}

fn huber(pair: [f64; 2], delta: f64) -> [f64; 2] {
    let n = pair[0].hypot(pair[1]);
    if n > delta {
        pair.map(|v| v * (delta * (2. * n - delta)).sqrt() / n)
    } else {
        pair
    }
}

// Squared residual gives SciPy's soft-L1 loss without cancellation near zero.
fn soft_l1(r: f64) -> f64 {
    r * (2. / (1. + r.hypot(1.))).sqrt()
}

impl Contact {
    fn target(&self, dt: f64) -> Option<Vector3> {
        let q = self.neighbor?;
        let v = self.neighbor_velocity.unwrap_or_default();
        Some(std::array::from_fn(|i| q[i] + dt * v[i]))
    }
}

impl Case {
    // State, one clock correction per racket contact, then the net correction.
    fn net_time(&self, x: &[f64]) -> Option<f64> {
        self.net.map(|t| t + x[8 + self.contacts.len()])
    }

    fn launch(&self, x: &[f64]) -> FlightState {
        let h = x[3].hypot(x[4]).max(1e-6);
        let mut s = FlightState {
            position_m: [x[0], x[1], x[2]],
            velocity_m_s: [x[3], x[4], x[5]],
            spin_rad_s: [-x[4] * x[6] / h, x[3] * x[6] / h, x[7]],
        };
        // Translation leaves acceleration unchanged. Eliminate launch X exactly.
        if let Some(t) = self.net_time(x) {
            s.position_m[0] = 0.;
            s.position_m[0] = NET - aero().integrate(s, t - self.epoch).position_m[0];
        }
        s
    }

    fn residual(&self, x: &[f64], out: &mut Vec<f64>, priors: bool) {
        let camera = Camera64::from(&self.camera);
        let initial = self.launch(x);
        let at = |t: f64| aero().integrate(initial, t - self.epoch).position_m;
        let mut state = initial;
        let mut time = self.epoch;
        let mut clearance = 0.;
        let crossing = |a: Vector3, b: Vector3| {
            if (a[0] - NET) * (b[0] - NET) <= 0. && b[0] != a[0] {
                let z = a[2] + (NET - a[0]) * (b[2] - a[2]) / (b[0] - a[0]);
                (0.914 - z).max(0.) / 0.10
            } else {
                0.
            }
        };
        for d in &self.detections {
            let prev = state.position_m;
            state = aero().integrate(state, d.time_s - time);
            time = d.time_s;
            let p = state.position_m;
            clearance = f64::max(clearance, crossing(prev, p));
            let (uv, z) = camera.project(p);
            out.extend(if z <= 0.05 {
                [1e5; 2]
            } else {
                huber(std::array::from_fn(|i| (uv[i] - d.pixel[i]) / 2.), 2.5)
            });
        }
        // Timing is measured evidence. Retain its uncertainty when marginalizing spin.
        out.extend(x[8..].iter().map(|dt| dt / TIME_SD));
        for (c, &dt) in self.contacts.iter().zip(&x[8..]) {
            let p = at(c.time + dt);
            if c.time + dt > time {
                clearance = clearance.max(crossing(state.position_m, p));
            }
            if let Some(xy) = c.player {
                out.extend(huber(std::array::from_fn(|i| (p[i] - xy[i]) / 0.9), 1.5));
                let (lo, hi) = if c.overhead { (2.1, 3.2) } else { (0.3, 1.8) };
                out.push(huber([(p[2] - p[2].clamp(lo, hi)) / 0.25, 0.], 1.5)[0]);
            }
            if let Some(q) = c.target(dt) {
                for i in 0..3 {
                    out.push(huber([(p[i] - q[i]) / 0.30, 0.], 2.)[0]);
                }
            }
        }
        if let Some(t) = self.net_time(x) {
            let z = at(t)[2];
            out.push((z - z.clamp(0., 1.07)) / 0.01);
        }
        if priors {
            if self.net.is_none() && !self.disable_clearance {
                out.push(clearance);
            }
            // Keep the weak spline constraints out of the spin information matrix.
            for i in 0..3 {
                out.push(soft_l1((initial.position_m[i] - self.initial[i]) / 4.));
                out.push(soft_l1(
                    (initial.velocity_m_s[i] - self.initial[i + 3]) / 15.,
                ));
            }
            if let Some([t, depth]) = self.midpoint {
                out.push((camera.distance(at(t)) - depth) / 4.);
            }
            // Without endpoints, forcing a poor neural spin estimate can bias range.
            // Retain the stronger prior for short, contact-constrained flights.
            for i in [6, 7] {
                let r = (x[i] - self.initial[i]) / 100.;
                out.push(if self.contacts.is_empty() && self.net.is_none() {
                    soft_l1(r)
                } else {
                    r
                });
            }
            if let Some([mu, sigma]) = self.sweep {
                out.push((x[6] - mu) / sigma);
            }
        }
    }

    // Differentiate the same path length per elapsed second scored by replay.
    fn speed(&self, x: &[f64]) -> f64 {
        let s = self.launch(x);
        let mut length = 0.;
        let mut last: Option<Vector3> = None;
        for &t in &self.times {
            let p = aero().integrate(s, t - self.epoch).position_m;
            if let Some(q) = last {
                length += (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>().sqrt();
            }
            last = Some(p);
        }
        3.6 * length / (self.times.last().unwrap() - self.times[0])
    }

    // Spin reporting excludes all spline, neural, wrist and clearance penalties.
    // The benchmark also compares speed uncertainty with these penalties included.
    fn uncertainty(&self, x: &[f64], priors: bool) -> Option<(f64, f64)> {
        if x[6].abs() >= 349.99 || x[7].abs() >= 349.99 {
            return None;
        }
        let mut raw = vec![];
        self.residual(x, &mut raw, priors);
        let n = self.detections.len() * 2;
        let skip = usize::from(self.net.is_some());
        let end = if self.fixed_times { 8 } else { x.len() };
        let dof = n.saturating_sub(end - skip).max(1);
        let variance = (raw[..n].iter().map(|v| v * v).sum::<f64>() / dof as f64).max(1.);
        let mut gradient = Vec::new();
        let mut columns = vec![];
        for i in skip..end {
            let step = 1e-5 * (1. + x[i].abs());
            let eval = |delta: f64| {
                let mut y = x.to_vec();
                y[i] += delta;
                let mut r = vec![];
                self.residual(&y, &mut r, priors);
                (r, if self.audit_speed { self.speed(&y) } else { 0. })
            };
            let (plus, sp) = eval(step);
            let (minus, sm) = eval(-step);
            gradient.push((sp - sm) / (2. * step));
            columns.push(
                plus.iter()
                    .zip(minus)
                    .map(|(a, b)| (a - b) / (2. * step))
                    .collect(),
            );
        }
        let w = vec![1.; raw.len()];
        let top = 6 - skip;
        fn propagate<const N: usize>(matrix: [[f64; N]; N], g: &[f64], top: usize) -> (f64, f64) {
            let mut speed = 0.;
            for i in 0..N {
                for j in 0..N {
                    speed += g[i] * matrix[i][j] * g[j];
                }
            }
            (matrix[top][top], speed)
        }
        let (spin, speed) = match columns.len() {
            8 => propagate(inverse_normal::<8>(&columns, &w)?, &gradient, top),
            9 => propagate(inverse_normal::<9>(&columns, &w)?, &gradient, top),
            10 => propagate(inverse_normal::<10>(&columns, &w)?, &gradient, top),
            _ => return None,
        };
        let spin_sd = (spin * variance).sqrt();
        let speed_sd = (speed * variance).sqrt();
        (spin_sd.is_finite() && speed_sd.is_finite()).then_some((spin_sd, speed_sd))
    }

    fn fit(&self) -> Result<Value, &'static str> {
        let obs = &self.detections;
        let limit = if self.fixed_times { 0. } else { TIME_LIMIT };
        if (self.audit_speed
            && (self.times.len() < 2 || self.times.windows(2).any(|p| p[1] <= p[0])))
            || obs.len() < 6
            || obs.windows(2).any(|p| p[1].time_s <= p[0].time_s)
            || obs.last().unwrap().time_s - obs[0].time_s < 0.12
            || self.contacts.len() + usize::from(self.net.is_some()) > 2
            || self
                .net
                .is_some_and(|t| t < obs.last().unwrap().time_s - limit.min(0.02))
            || self.sweep.is_some_and(|p| p[1] <= 0.)
        {
            return Err("invalid_support");
        }
        let mut limits = vec![
            (-15., 40.),
            (-15., 26.),
            (0., 10.),
            (-90., 90.),
            (-90., 90.),
            (-45., 45.),
            (-350., 350.),
            (-350., 350.),
        ];
        let mut start: Vec<_> = self
            .initial
            .iter()
            .zip(limits.iter().copied())
            .map(|(v, (l, h))| v.clamp(l, h))
            .collect();
        for _ in &self.contacts {
            limits.push((-limit, limit));
            start.push(0.);
        }
        if let Some(t) = self.net {
            let earliest = (obs.last().unwrap().time_s - t).max(-limit);
            limits.push((earliest, limit));
            start.push(earliest.max(0.));
        }
        // A larger forward step biases the weakly observed depth and spin directions.
        let optimum =
            minimize_with_step(start, &limits, 1e-8, |x, out| self.residual(x, out, true))
                .ok_or("no_fit")?;
        let x = &optimum.x;
        let s = self.launch(x);
        let at = |t: f64| aero().integrate(s, t - self.epoch).position_m;
        let camera = Camera64::from(&self.camera);
        let mut count = 0;
        for d in obs {
            let p = at(d.time_s);
            let (uv, z) = camera.project(p);
            if !(0.0..=12.).contains(&p[2]) || z <= 0.05 {
                return Err("nonphysical");
            }
            if (uv[0] - d.pixel[0]).hypot(uv[1] - d.pixel[1]) <= 8. {
                count += 1;
            }
        }
        if count * 10 < 7 * obs.len() {
            return Err("reprojection_support");
        }
        for (c, &dt) in self.contacts.iter().zip(&x[8..]) {
            let p = at(c.time + dt);
            if !(0.0..=4.0).contains(&p[2])
                || c.player
                    .is_some_and(|xy| (p[0] - xy[0]).hypot(p[1] - xy[1]) > 3.)
                || c.target(dt)
                    .is_some_and(|q| (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>() > 1.)
            {
                return Err("inconsistent_contact");
            }
        }
        let net = self.net_time(x).map(at);
        if net.is_some_and(|p| !(0.0..=1.07).contains(&p[2]) || !(-0.91..=11.88).contains(&p[1])) {
            return Err("inconsistent_net");
        }
        let samples: Vec<_> = self
            .times
            .iter()
            .map(|&t| json!({"time_s":t,"position_m":at(t)}))
            .collect();
        let uncertainty = self.uncertainty(x, false);
        let mut result = json!({
            "id": self.id,
            "samples": samples,
            "spin": spin_report(x[6], uncertainty.map(|u|u.0)),
            "net_m": net,
            "time_offsets_s": &x[8..],
        });
        if self.audit_speed {
            result["speed_sigma_kmh"] = json!(uncertainty.map(|u| u.1));
            result["regularized_speed_sigma_kmh"] = json!(self.uncertainty(x, true).map(|u| u.1));
        }
        Ok(result)
    }
}

pub(crate) fn run(cases: &Path, output: &Path) -> anyhow::Result<()> {
    let rows: Vec<Case> = read_json(cases)?;
    let results: Vec<_> = rows
        .iter()
        .map(|c| {
            c.fit()
                .unwrap_or_else(|reason| json!({"id":c.id,"reason":reason}))
        })
        .collect();
    write_json(output, &results)
}
