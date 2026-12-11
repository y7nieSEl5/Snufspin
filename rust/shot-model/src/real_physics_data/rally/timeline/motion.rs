//! Metric downtime motions before projection through the timeline camera.
use super::*;

pub(super) struct Track {
    pub(super) positions: Vec<Vector3>,
    pub(super) clean: bool,
}

#[derive(Clone, Copy)]
enum Target {
    CarriedBall,
    BouncingBall,
    Shoe,
    Shirt,
    RollingBall,
    Stray,
}

impl Target {
    fn track(self, fps: u32, count: u32, rng: &mut impl Rng) -> Track {
        if matches!(self, Self::Stray) {
            return Track {
                positions: stray(fps, count, rng),
                clean: false,
            };
        }

        let speed = rng.random_range(0.5..=2.5);
        let (dy, dx) = rng.random_range(0.0..std::f64::consts::TAU).sin_cos();
        let x = rng.random_range(-2.0..=COURT_LENGTH_M + 2.);
        let y = rng.random_range(-2.0..=COURT_WIDTH_M + 2.);
        let hand = rng.random_range(0.68..=1.22);
        let cadence = rng.random_range(1.3..=2.3) * std::f64::consts::TAU;
        let phase = rng.random_range(0.0..std::f64::consts::TAU);
        let positions = (0..count)
            .map(|i| {
                let t = f64::from(i) / f64::from(fps);
                let stride = (cadence * t + phase).sin();
                let z = match self {
                    Self::CarriedBall => hand + 0.06 * stride,
                    Self::BouncingBall => bounce_height(hand, t),
                    Self::Shoe => 0.05 + 0.13 * stride.max(0.),
                    Self::Shirt => hand + 0.48 + 0.04 * stride,
                    Self::RollingBall => BALL_RADIUS_M,
                    Self::Stray => unreachable!(),
                };
                [x + dx * speed * t, y + dy * speed * t, z]
            })
            .collect();
        // Only the tracked court's own ball can be clean, including while dead.
        Track {
            positions,
            clean: !matches!(self, Self::Shoe | Self::Shirt),
        }
    }
}

fn stray(fps: u32, count: u32, rng: &mut impl Rng) -> Vec<Vector3> {
    // Point the lateral component outwards. With no sidespin, drag and
    // ground friction cannot bring this track onto the calibrated court.
    let side = if rng.random_bool(0.5) { -1. } else { 1. };
    let y = if side < 0. { -3. } else { 14. } + side * rng.random_range(0.2..=6.);
    let forward = if rng.random_bool(0.5) { -1. } else { 1. };
    let state = FlightState {
        position_m: [
            rng.random_range(0.0..=COURT_LENGTH_M),
            y,
            rng.random_range(0.6..=1.9),
        ],
        velocity_m_s: [
            forward * rng.random_range(9.0..=25.),
            side * rng.random_range(0.0..=2.),
            rng.random_range(0.5..=7.),
        ],
        spin_rad_s: [0.; 3],
    };
    let clock = CaptureClock { fps, phase_s: 0. };
    let deadline = clock.time(count as usize);
    let aero = AeroParams::default();
    let arc = trace_arc(aero, Point { time_s: 0., state }, deadline, clock, 1);
    let mut positions = vec![state.position_m];
    positions.extend(arc.exposures().iter().map(|p| p.state.position_m));
    if arc.ends_at_contact {
        let impact = arc.end();
        let rebound = Point {
            time_s: impact.time_s,
            state: BounceParams::default().bounce(impact.state),
        };
        let arc = trace_arc(
            aero,
            rebound,
            deadline,
            clock,
            next_frame(clock, impact.time_s),
        );
        positions.extend(arc.exposures().iter().map(|p| p.state.position_m));
    }
    positions
}

pub(super) fn sample(camera: &Camera, fps: u32, count: u32, rng: &mut impl Rng) -> Option<Track> {
    let target = *[
        Target::CarriedBall,
        Target::BouncingBall,
        Target::Shoe,
        Target::Shirt,
        Target::RollingBall,
        Target::Stray,
        Target::Stray,
    ]
    .choose(rng)?;
    // At high zoom the adjacent court may fall entirely outside the image.
    // Keep the camera fixed and retry the path, then fall back to image motion.
    (0..16).find_map(|_| {
        let track = target.track(fps, count, rng);
        let visible = track
            .positions
            .iter()
            .filter(|p| camera.project(p.map(|x| x as f32)).is_some())
            .take(MIN_RUN as usize)
            .count();
        (visible == MIN_RUN as usize).then_some(track)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walking_tracks_use_world_speed_and_distinguish_clothing_from_balls() {
        let mut rng = ChaCha8Rng::seed_from_u64(63);
        for fps in [30, 60] {
            for (target, clean) in [
                (Target::CarriedBall, true),
                (Target::BouncingBall, true),
                (Target::Shoe, false),
                (Target::Shirt, false),
                (Target::RollingBall, true),
            ] {
                let track = target.track(fps, 90, &mut rng);
                assert_eq!(track.clean, clean);
                for w in track.positions.windows(2) {
                    let speed = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) * f64::from(fps);
                    assert!((0.5..=2.5).contains(&speed));
                    assert!(w[0][2] >= BALL_RADIUS_M);
                }
            }
        }
    }

    #[test]
    fn stray_arcs_stay_outside_the_court_through_rebound() {
        let mut rng = ChaCha8Rng::seed_from_u64(47);
        let (mut left, mut right, mut bounce) = (false, false, false);
        for fps in [30, 60] {
            for _ in 0..64 {
                let track = Target::Stray.track(fps, 90, &mut rng);
                assert!(!track.clean);
                assert!((5..=90).contains(&track.positions.len()));
                let low = track.positions[0][1] < -3.;
                left |= low;
                right |= !low;
                for &[_, y, z] in &track.positions {
                    assert!(if low { y < -3. } else { y > 14. });
                    assert!(z >= BALL_RADIUS_M);
                }
                bounce |= track
                    .positions
                    .windows(3)
                    .any(|w| w[0][2] > w[1][2] && w[1][2] < w[2][2]);
            }
        }
        assert!(left && right && bounce);
    }
}
