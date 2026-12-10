//! Tennis-ball dynamics in a right-handed court frame with +Z up, in SI units.

pub const BALL_MASS_KG: f64 = 0.057;
pub const BALL_RADIUS_M: f64 = 0.033;
pub const AIR_AREA_OVER_TWICE_MASS_PER_M: f64 = 0.03676;
pub const GRAVITY_M_S2: f64 = 9.80665;
pub const MAX_FLIGHT_STEP_S: f64 = 0.02;

pub type Vector3 = [f64; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightState {
    pub position_m: Vector3,
    pub velocity_m_s: Vector3,
    /// Right-hand-rule angular velocity. For travel along +X, +Y is topspin.
    pub spin_rad_s: Vector3,
}

#[derive(Clone, Copy, Debug)]
pub struct AeroParams {
    /// Zero-spin drag coefficient. The nominal sampling range is 0.52–0.62.
    pub cd0: f64,
    /// Use 0.05 for mild exponential decay or 0.0 to keep spin constant.
    pub spin_decay_per_s: f64,
}

impl Default for AeroParams {
    fn default() -> Self {
        Self {
            cd0: 0.57,
            spin_decay_per_s: 0.0,
        }
    }
}

impl AeroParams {
    /// Acceleration in still air, including gravity, quadratic drag, and Magnus lift.
    pub fn acceleration(self, velocity_m_s: Vector3, spin_rad_s: Vector3) -> Vector3 {
        let gravity = [0.0, 0.0, -GRAVITY_M_S2];
        let speed_squared = squared_norm(velocity_m_s);
        if speed_squared == 0.0 {
            return gravity;
        }

        let spin_cross_velocity = cross(spin_rad_s, velocity_m_s);
        let spin_parameter =
            BALL_RADIUS_M * squared_norm(spin_cross_velocity).sqrt() / speed_squared;
        let drag = -AIR_AREA_OVER_TWICE_MASS_PER_M
            * (self.cd0 + 0.15 * spin_parameter)
            * speed_squared.sqrt();
        // C_L = S/(1 + 2.2*S). Cancel S against the cross-product norm so
        // the lift also has a well-defined value for zero or axial spin.
        let lift = AIR_AREA_OVER_TWICE_MASS_PER_M * BALL_RADIUS_M / (1.0 + 2.2 * spin_parameter);
        std::array::from_fn(|i| gravity[i] + drag * velocity_m_s[i] + lift * spin_cross_velocity[i])
    }

    /// Propagate a single airborne arc over a signed interval using classical RK4.
    /// Use a negative duration to integrate backward from impact. Court contact
    /// and the transition between arcs are handled by the caller.
    pub fn integrate(self, mut state: FlightState, duration_s: f64) -> FlightState {
        assert!(duration_s.is_finite(), "flight duration must be finite");
        if duration_s == 0.0 {
            return state;
        }

        let steps = (duration_s.abs() / MAX_FLIGHT_STEP_S).ceil() as usize;
        let dt = duration_s / steps as f64;
        for _ in 0..steps {
            let k1 = self.rate(state);
            let k2 = self.rate(k1.advance(state, 0.5 * dt));
            let k3 = self.rate(k2.advance(state, 0.5 * dt));
            let k4 = self.rate(k3.advance(state, dt));
            state = FlightState {
                position_m: rk4_sum(
                    state.position_m,
                    [k1.position, k2.position, k3.position, k4.position],
                    dt,
                ),
                velocity_m_s: rk4_sum(
                    state.velocity_m_s,
                    [k1.velocity, k2.velocity, k3.velocity, k4.velocity],
                    dt,
                ),
                spin_rad_s: rk4_sum(state.spin_rad_s, [k1.spin, k2.spin, k3.spin, k4.spin], dt),
            };
        }
        state
    }

    fn rate(self, state: FlightState) -> FlightRate {
        FlightRate {
            position: state.velocity_m_s,
            velocity: self.acceleration(state.velocity_m_s, state.spin_rad_s),
            spin: state.spin_rad_s.map(|spin| -self.spin_decay_per_s * spin),
        }
    }
}

struct FlightRate {
    position: Vector3,
    velocity: Vector3,
    spin: Vector3,
}

impl FlightRate {
    fn advance(&self, state: FlightState, dt: f64) -> FlightState {
        FlightState {
            position_m: add_scaled(state.position_m, self.position, dt),
            velocity_m_s: add_scaled(state.velocity_m_s, self.velocity, dt),
            spin_rad_s: add_scaled(state.spin_rad_s, self.spin, dt),
        }
    }
}

fn add_scaled(value: Vector3, rate: Vector3, dt: f64) -> Vector3 {
    std::array::from_fn(|i| value[i] + dt * rate[i])
}

fn rk4_sum(value: Vector3, [k1, k2, k3, k4]: [Vector3; 4], dt: f64) -> Vector3 {
    std::array::from_fn(|i| value[i] + (dt / 6.0) * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]))
}

fn squared_norm(vector: Vector3) -> f64 {
    vector.into_iter().map(|x| x * x).sum()
}

fn cross(a: Vector3, b: Vector3) -> Vector3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }

    #[test]
    fn nominal_drag_and_axial_spin() {
        let aero = AeroParams::default();
        let flat = aero.acceleration([20.0, 0.0, 0.0], [0.0; 3]);
        near(flat[0], -8.38128, 1e-12);
        near(flat[2], -GRAVITY_M_S2, 1e-12);
        assert_eq!(aero.acceleration([20.0, 0.0, 0.0], [300.0, 0.0, 0.0]), flat);
        assert_eq!(
            aero.acceleration([0.0; 3], [40.0; 3]),
            [0.0, 0.0, -GRAVITY_M_S2]
        );
    }

    #[test]
    fn topspin_dips_and_sidespin_breaks_left_in_either_court_direction() {
        let aero = AeroParams::default();
        let speed = 20.0;
        let spin = 2400.0 * std::f64::consts::TAU / 60.0;
        let s = 0.033 * spin / speed;
        let magnus = 0.03676 * speed * speed / (2.2 + 1.0 / s);
        let drag = 0.03676 * (0.57 + 0.15 * s) * speed * speed;
        for direction in [-1.0, 1.0] {
            let velocity = [direction * speed, 0.0, 0.0];
            let topspin = aero.acceleration(velocity, [0.0, direction * spin, 0.0]);
            let slice = aero.acceleration(velocity, [0.0, -direction * spin, 0.0]);
            let sidespin = aero.acceleration(velocity, [0.0, 0.0, spin]);
            near(topspin[0], -direction * drag, 1e-12);
            near(topspin[2], -GRAVITY_M_S2 - magnus, 1e-12);
            near(slice[2], -GRAVITY_M_S2 + magnus, 1e-12);
            near(sidespin[1], direction * magnus, 1e-12);
        }
    }

    #[test]
    fn lift_is_perpendicular_and_saturates() {
        let aero = AeroParams::default();
        let velocity = [12.0, -16.0, 0.0];
        let left = aero.acceleration(velocity, [0.0, 0.0, 1e9]);
        let right = aero.acceleration(velocity, [0.0, 0.0, -1e9]);
        let lift = std::array::from_fn(|i| 0.5 * (left[i] - right[i]));
        near(velocity[0] * lift[0] + velocity[1] * lift[1], 0.0, 1e-8);
        near(squared_norm(lift).sqrt(), 0.03676 * 400.0 / 2.2, 2e-6);
    }

    #[test]
    fn rk4_matches_vertical_fall_with_quadratic_drag() {
        let aero = AeroParams::default();
        let start = FlightState {
            position_m: [4.0, 3.0, 8.0],
            velocity_m_s: [0.0; 3],
            spin_rad_s: [0.0; 3],
        };
        let t = 0.743;
        let beta = 0.0209532;
        let scaled_time = (beta * GRAVITY_M_S2).sqrt() * t;
        let expected_height = 8.0 - scaled_time.cosh().ln() / beta;
        let expected_speed = (GRAVITY_M_S2 / beta).sqrt() * scaled_time.tanh();
        let end = aero.integrate(start, t);
        near(end.position_m[2], expected_height, 2e-8);
        near(end.velocity_m_s[2], -expected_speed, 2e-8);
        assert_eq!(aero.integrate(start, 0.0), start);
    }

    #[test]
    fn signed_nonintegral_time_steps_preserve_forward_backward_consistency() {
        let aero = AeroParams {
            spin_decay_per_s: 0.05,
            ..AeroParams::default()
        };
        let start = FlightState {
            position_m: [3.0, 5.0, 2.5],
            velocity_m_s: [32.0, 1.5, 3.2],
            spin_rad_s: [12.0, 220.0, -40.0],
        };
        let duration = 0.613;
        let end = aero.integrate(start, duration);
        let recovered = aero.integrate(end, -duration);
        let mut fine = start;
        for _ in 0..613 {
            fine = aero.integrate(fine, 0.001);
        }
        for i in 0..3 {
            near(
                end.spin_rad_s[i],
                start.spin_rad_s[i] * (-0.05 * duration).exp(),
                1e-10,
            );
            near(end.position_m[i], fine.position_m[i], 1e-7);
            near(end.velocity_m_s[i], fine.velocity_m_s[i], 1e-7);
            near(recovered.position_m[i], start.position_m[i], 1e-8);
            near(recovered.velocity_m_s[i], start.velocity_m_s[i], 1e-8);
            near(recovered.spin_rad_s[i], start.spin_rad_s[i], 1e-10);
        }
    }
}
