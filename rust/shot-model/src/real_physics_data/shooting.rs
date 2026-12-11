//! Solve a fixed-speed launch for a requested first bounce on a level court.

use super::{
    COURT_LENGTH_M, COURT_WIDTH_M, LaunchProfile, MAX_GROUNDSTROKE_M_S, MAX_INCOMING_S,
    MAX_SERVE_M_S, SERVICE_LINE_FROM_NET_M, SINGLES_WIDTH_M, serve_landed_in_box, world_spin,
};
use rand::Rng;
use serde::Serialize;
use snufspin_shot::physics::{
    AIR_AREA_OVER_TWICE_MASS_PER_M, AeroParams, BALL_RADIUS_M, FlightState, Vector3,
};

const NET: f64 = COURT_LENGTH_M / 2.;
const CENTER: f64 = COURT_WIDTH_M / 2.;
const HALF: f64 = SINGLES_WIDTH_M / 2.;
pub(super) const TOLERANCE_M: f64 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Outcome {
    In,
    Long,
    Wide,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Target {
    pub xy_m: [f64; 2],
    pub outcome: Outcome,
}

impl Target {
    pub fn reached(self, serve: bool, start: Vector3, impact: Vector3) -> bool {
        let [x, y, _] = impact;
        let dx = if start[0] < NET { x - NET } else { NET - x };
        let limit = if serve { SERVICE_LINE_FROM_NET_M } else { NET };
        let inside = if serve {
            serve_landed_in_box(start, impact)
        } else {
            (0.0..=limit).contains(&dx) && (y - CENTER).abs() <= HALF
        };
        (x - self.xy_m[0]).hypot(y - self.xy_m[1]) <= TOLERANCE_M
            && match self.outcome {
                Outcome::In => inside,
                Outcome::Long => dx > limit && (y - CENTER).abs() < HALF,
                Outcome::Wide => (0.0..=limit).contains(&dx) && (y - CENTER).abs() > HALF,
            }
    }
}

pub(super) struct Launch {
    pub position: Vector3,
    pub velocity: Vector3,
    pub target: Target,
}

pub(super) fn sample(
    profile: LaunchProfile,
    miss: bool,
    spin: [f64; 2],
    aero: AeroParams,
    rng: &mut impl Rng,
) -> Option<Launch> {
    use LaunchProfile::*;
    // X starts on the near side. Turn the entire solved path to sample the other end.
    let (x, z, kmh, depth) = match profile {
        Ad => unreachable!("AD provides its own launch state"),
        RecreationalGroundstroke => (
            -2.0..=5.5,
            0.32..=1.9,
            if rng.random_bool(0.72) {
                35.0..=75.0
            } else {
                75.0..=95.0
            },
            2.4..=11.6,
        ),
        CompetitiveGroundstroke => (
            -2.8..=4.5,
            0.35..=2.0,
            90.0..=3.6 * MAX_GROUNDSTROKE_M_S,
            4.0..=11.8,
        ),
        RecreationalServe => (-0.65..=0.25, 1.95..=2.65, 55.0..=115.0, 2.4..=6.3),
        CompetitiveFlatServe => (
            -0.65..=0.25,
            2.50..=3.15,
            150.0..=3.6 * MAX_SERVE_M_S,
            4.2..=6.3,
        ),
        CompetitiveSliceServe => (-0.65..=0.25, 2.30..=3.05, 105.0..=175.0, 3.0..=6.3),
        CompetitiveKickServe => (-0.65..=0.25, 2.25..=3.00, 95.0..=160.0, 2.8..=6.3),
        Lob => (-2.0..=5.0, 0.25..=1.65, 48.0..=83.0, 6.0..=11.7),
        Volley => (5.0..=11.0, 0.65..=2.3, 35.0..=100.0, 1.3..=10.8),
        HalfVolley => (5.0..=11.0, 0.12..=0.52, 34.0..=78.0, 1.3..=10.8),
        Smash => (0.0..=10.5, 2.4..=3.2, 75.0..=175.0, 2.0..=11.6),
        DropShot => (1.0..=10.2, 0.45..=1.65, 23.0..=57.0, 0.75..=3.8),
        Feed => (0.0..=9.0, 0.45..=1.65, 30.0..=67.0, 1.0..=7.5),
    };
    let sign = if rng.random_bool(0.5) { 1. } else { -1. };
    let strike_y = if profile.is_serve() {
        CENTER - sign * rng.random_range(0.5..=3.4)
    } else {
        rng.random_range(-0.4..=COURT_WIDTH_M + 0.4)
    };
    let mut position = [rng.random_range(x), strike_y, rng.random_range(z)];
    let speed = rng.random_range(kmh) / 3.6;
    let outcome = if !miss {
        Outcome::In
    } else if !matches!(profile, DropShot | Feed) && rng.random_bool(0.55) {
        Outcome::Long
    } else {
        Outcome::Wide
    };
    let target_depth = if outcome == Outcome::Long {
        let limit = if profile.is_serve() {
            SERVICE_LINE_FROM_NET_M
        } else {
            NET
        };
        limit + rng.random_range(0.10..=1.8)
    } else {
        rng.random_range(depth)
    };
    let lateral = if outcome == Outcome::Wide {
        HALF + rng.random_range(0.10..=1.3)
    } else {
        rng.random_range(0.08..=HALF - 0.08)
    };
    let mut xy_m = [NET + target_depth, CENTER + sign * lateral];
    let high_arc = profile == Lob && rng.random_bool(0.6);
    let mut velocity = shoot(position, xy_m, speed, spin, aero, high_arc)?;
    if rng.random_bool(0.5) {
        position = [
            COURT_LENGTH_M - position[0],
            COURT_WIDTH_M - position[1],
            position[2],
        ];
        velocity = [-velocity[0], -velocity[1], velocity[2]];
        xy_m = [COURT_LENGTH_M - xy_m[0], COURT_WIDTH_M - xy_m[1]];
    }
    Some(Launch {
        position,
        velocity,
        target: Target { xy_m, outcome },
    })
}

fn shoot(
    start: Vector3,
    target: [f64; 2],
    speed: f64,
    spin: [f64; 2],
    aero: AeroParams,
    high_arc: bool,
) -> Option<Vector3> {
    let dx = target[0] - start[0];
    let dy = target[1] - start[1];
    let distance = dx.hypot(dy);
    let drop = start[2] - BALL_RADIUS_M;
    let beta = AIR_AREA_OVER_TWICE_MASS_PER_M
        * (aero.cd0 + 0.15 * BALL_RADIUS_M * spin[0].hypot(spin[1]) / speed);
    let flat_time = (beta * distance).exp_m1() / (beta * speed);
    let mean_v = [distance / flat_time, 0., 0.];
    let gravity = -aero.acceleration(mean_v, world_spin(mean_v, spin))[2];
    let mut pitch = if high_arc {
        0.98
    } else {
        ((0.5 * gravity * flat_time - drop / flat_time) / speed).atan()
    };
    let mut time = flat_time / pitch.cos();
    // Rotate the spin axis with the heading. Gravity and the aerodynamic law
    // are invariant to yaw, so solve only range and height, then rotate away
    // the simulated lateral deflection exactly (including for slice serves).
    let eval = |angle: f64, t: f64| {
        let velocity_m_s = [speed * angle.cos(), 0., speed * angle.sin()];
        aero.integrate(
            FlightState {
                position_m: [0., 0., drop],
                spin_rad_s: world_spin(velocity_m_s, spin),
                velocity_m_s,
            },
            t,
        )
    };
    for iteration in 0..=3 {
        if !(0.12..=MAX_INCOMING_S).contains(&time) || !(-0.95..=1.36).contains(&pitch) {
            return None;
        }
        let state = eval(pitch, time);
        let [x, y, z] = state.position_m;
        let [vx, vy, vz] = state.velocity_m_s;
        let radial = x.hypot(y);
        let error = radial - distance;
        if error.hypot(z) < 0.001 && vz < 0. {
            let yaw = dy.atan2(dx) - y.atan2(x);
            let horizontal = speed * pitch.cos();
            return Some([
                horizontal * yaw.cos(),
                horizontal * yaw.sin(),
                speed * pitch.sin(),
            ]);
        }
        if iteration == 3 {
            break;
        }
        // The time column of the Jacobian is the terminal velocity.
        let eps = 1e-5;
        let [u, v, w] = eval(pitch + eps, time).position_m;
        let dr = (u.hypot(v) - radial) / eps;
        let dz = (w - z) / eps;
        let vr = (x * vx + y * vy) / radial;
        let det = dr * vz - dz * vr;
        if det.abs() < 1e-6 {
            return None;
        }
        pitch += (vr * z - vz * error) / det;
        time += (dz * error - dr * z) / det;
    }
    None
}
