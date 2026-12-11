//! Stitch points at a fixed camera and cadence. The gaps between bursts carry
//! no dummy observations, so the model sees the actual elapsed time.
use super::*;

pub(super) fn net_drop(mut arc: Arc, aero: AeroParams, clock: CaptureClock) -> Option<(Arc, Arc)> {
    let pair = arc.net_segment()?;
    let (mut a, mut b) = (pair[0], pair[1]);
    for _ in 0..18 {
        let dt = (b.time_s - a.time_s) * 0.5;
        let mid = Point {
            time_s: a.time_s + dt,
            state: aero.integrate(a.state, dt),
        };
        if (mid.state.position_m[0] - COURT_LENGTH_M / 2.) * a.state.velocity_m_s[0] < 0. {
            a = mid;
        } else {
            b = mid;
        }
    }
    arc.points.retain(|p| p.time_s < a.time_s);
    arc.points.push(a);
    arc.ends_at_contact = false;
    // Approximate energy loss into the mesh, then resume free flight.
    let [vx, vy, vz] = a.state.velocity_m_s;
    a.state.velocity_m_s = [-0.06 * vx, 0.15 * vy, vz.min(0.) * 0.2];
    let drop = trace_arc(aero, a, a.time_s + 2., clock, next_frame(clock, a.time_s));
    drop.ends_at_contact.then_some((arc, drop))
}

struct Distractor {
    anchor: [f32; 2],
    velocity: [f32; 2],
    gravity: f32,
}

impl Distractor {
    fn sample(camera: &Camera, rng: &mut impl Rng) -> Self {
        let [w, h] = camera.image_size_px;
        let anchor = [
            w * rng.random_range(0.18..0.82),
            h * rng.random_range(0.2..0.75),
        ];
        let (velocity, gravity) = match rng.random_range(0..3) {
            0 => ([0., 0.], 0.), // fence latch
            1 => (
                [rng.random_range(-95.0..95.), rng.random_range(-30.0..30.)],
                0.,
            ),
            _ => (
                [
                    rng.random_range(-320.0..320.),
                    rng.random_range(-200.0..30.),
                ],
                320.,
            ),
        };
        Self {
            anchor,
            velocity,
            gravity,
        }
    }

    fn pixel(&self, t: f32, rng: &mut impl Rng) -> [f32; 2] {
        let mut point = std::array::from_fn(|i| {
            self.anchor[i] + self.velocity[i] * t + rng.random_range(-1.6..1.6)
        });
        point[1] += 0.5 * self.gravity * t * t;
        point
    }
}

pub(super) fn replace_run(samples: &mut [Sample], camera: &Camera, fps: u32, rng: &mut impl Rng) {
    if samples.len() < 5 {
        return;
    }
    let start = rng.random_range(0..=samples.len() - 5);
    let time = samples[start].time_s;
    let duration = (rng.random_range(5..=30) as f32 - 0.5) / fps as f32;
    let run = Distractor::sample(camera, rng);
    for sample in &mut samples[start..] {
        let t = sample.time_s - time;
        if t > duration {
            break;
        }
        let pixel = run.pixel(t, rng);
        if camera.contains(pixel) {
            sample.pixel = pixel;
            sample.clean = false;
        }
    }
}

fn downtime(
    samples: &mut Vec<Sample>,
    camera: &Camera,
    fps: u32,
    start: f32,
    rng: &mut impl Rng,
) -> f32 {
    let length = rng.random_range(4 * fps..=12 * fps);
    let mut frame = rng.random_range(1..fps);
    while frame + 5 <= length {
        let count = rng.random_range(5..=30).min(length - frame);
        let run = Distractor::sample(camera, rng);
        let rolling = rng.random_bool(0.25);
        let x = rng.random_range(1.0..21.);
        let y = rng.random_range(1.0..10.);
        for i in 0..count {
            let t = i as f32 / fps as f32;
            let pixel = if rolling {
                // An out-of-play ball bouncing in place or rolling along the court.
                let z = BALL_RADIUS_M as f32 + 0.45 * (1. - t) * (7. * t).sin().abs();
                noisy_pixel(camera, [x + 2. * t, y, z], rng)
            } else {
                let p = run.pixel(t, rng);
                camera.contains(p).then_some(p)
            };
            if let Some(pixel) = pixel {
                samples.push(Sample {
                    time_s: start + (frame + i) as f32 / fps as f32,
                    pixel,
                    phase: "dead",
                    clean: rolling,
                    onset_offset_s: None,
                });
            }
        }
        frame += count + rng.random_range(1..=fps * 2);
    }
    start + length as f32 / fps as f32
}

pub(super) fn generate(
    extended: bool,
    noise: &Noise,
    rng: &mut impl Rng,
) -> Option<(Camera, u32, Vec<Event>, Vec<Sample>)> {
    fn sample_clock(rng: &mut impl Rng) -> CaptureClock {
        let fps = if Rng::random_bool(rng, 0.5) { 30 } else { 60 };
        CaptureClock {
            fps,
            phase_s: rng.random_range(0.000001..1.0 / f64::from(fps)),
        }
    }
    // Keep the original seeded single-rally benchmark reproducible.
    if !extended {
        let hits = rng.random_range(1..=10);
        return (0..100).find_map(|_| {
            let clock = sample_clock(rng);
            let camera = sample_camera(rng.random_bool(0.35), rng);
            let (events, samples) = rally(hits, &camera, clock, false, noise, rng)?;
            Some((camera, clock.fps, events, samples))
        });
    }
    let clock = sample_clock(rng);
    let fps = clock.fps;
    let camera = sample_camera(rng.random_bool(0.35), rng);
    let points = match rng.random_range(0..10) {
        0 => 0,
        1..=3 => 2,
        _ => 1,
    };
    let mut events = Vec::new();
    let mut samples = Vec::new();
    let mut start = 0.;
    if points == 0 || rng.random_bool(0.35) {
        start = downtime(&mut samples, &camera, fps, start, rng);
    }
    for i in 0..points {
        let hits = rng.random_range(1..=10);
        let (mut marks, mut observations) =
            (0..200).find_map(|_| rally(hits, &camera, clock, true, noise, rng))?;
        for event in &mut marks {
            event.time_s += f64::from(start);
        }
        for s in &mut observations {
            s.time_s += start;
        }
        events.extend(marks);
        samples.extend(observations);
        if i + 1 < points || rng.random_bool(0.25) {
            let end = events
                .last()?
                .time_s
                .max(f64::from(samples.last().map_or(0., |s| s.time_s)));
            start = downtime(
                &mut samples,
                &camera,
                fps,
                end as f32 + 1. / fps as f32,
                rng,
            );
        }
    }
    Some((camera, fps, events, samples))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_timelines_cover_downtime_net_and_clean_onsets() {
        let mut rng = ChaCha8Rng::seed_from_u64(833);
        let noise = Noise::load().unwrap();
        let (mut quiet, mut net, mut multiple) = (false, false, false);
        for _ in 0..64 {
            let (_, _, events, samples) = generate(true, &noise, &mut rng).unwrap();
            quiet |= events.is_empty() && samples.iter().all(|s| s.phase == "dead");
            net |= events.iter().any(|e| e.kind == "net");
            multiple |= events.windows(2).any(|w| w[1].time_s - w[0].time_s >= 4.);
            assert!(samples.windows(2).all(|w| w[0].time_s < w[1].time_s));
            for s in samples {
                if let Some(dt) = s.onset_offset_s {
                    assert!(s.clean && s.phase != "dead");
                    assert!(
                        events.iter().any(|e| e.kind == "hit"
                            && (e.time_s - f64::from(s.time_s - dt)).abs() < 1e-4)
                    );
                }
            }
        }
        assert!(quiet && net && multiple);
    }
}
