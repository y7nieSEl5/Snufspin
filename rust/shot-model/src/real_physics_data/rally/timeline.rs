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

const MIN_RUN: u32 = 5;
const MAX_RUN: u32 = 90;

fn spot(camera: &Camera, rng: &mut impl Rng) -> [f32; 2] {
    let [w, h] = camera.image_size_px;
    [
        w * rng.random_range(0.02..=0.98),
        h * rng.random_range(0.05..=0.95),
    ]
}

// Draw the scale once for a track. Zero preserves the exact same floating
// point pixel on every exposure of a stationary latch.
fn jitter_px(rng: &mut impl Rng) -> f32 {
    match rng.random_range(0..3) {
        0 => 0.,
        1 => rng.random_range(0.1..=0.4),
        _ => rng.random_range(1.0..=2.0),
    }
}

fn jitter(pixel: [f32; 2], scale: f32, rng: &mut impl Rng) -> [f32; 2] {
    if scale == 0. {
        pixel
    } else {
        pixel.map(|x| x + rng.random_range(-scale..=scale))
    }
}

struct Distractor {
    anchor: [f32; 2],
    velocity: [f32; 2],
    gravity: f32,
    jitter: f32,
}

impl Distractor {
    fn latch(anchor: [f32; 2], rng: &mut impl Rng) -> Self {
        Self {
            anchor,
            velocity: [0.; 2],
            gravity: 0.,
            jitter: jitter_px(rng),
        }
    }

    fn pixel(&self, t: f32, rng: &mut impl Rng) -> [f32; 2] {
        let mut point = std::array::from_fn(|i| self.anchor[i] + self.velocity[i] * t);
        point[1] += 0.5 * self.gravity * t * t;
        jitter(point, self.jitter, rng)
    }
}

pub(super) struct Background {
    spots: Vec<[f32; 2]>,
}

impl Background {
    fn sample(camera: &Camera, rng: &mut impl Rng) -> Self {
        Self {
            spots: (0..rng.random_range(2..=4))
                .map(|_| spot(camera, rng))
                .collect(),
        }
    }

    fn distractor(&self, camera: &Camera, rng: &mut impl Rng) -> Distractor {
        let (velocity, gravity) = match rng.random_range(0..3) {
            0 => return Distractor::latch(*self.spots.choose(rng).unwrap(), rng),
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
        Distractor {
            anchor: spot(camera, rng),
            velocity,
            gravity,
            jitter: jitter_px(rng),
        }
    }

    pub(super) fn replace_run(
        &self,
        samples: &mut [Sample],
        camera: &Camera,
        fps: u32,
        rng: &mut impl Rng,
    ) {
        if samples.len() < MIN_RUN as usize {
            return;
        }
        let start = rng.random_range(0..=samples.len() - MIN_RUN as usize);
        let time = samples[start].time_s;
        let duration = (rng.random_range(MIN_RUN..=MAX_RUN) as f32 - 0.5) / fps as f32;
        let run = self.distractor(camera, rng);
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

    // Alternate between two distinct members of the same timeline-wide pool.
    // Reserve enough slots for at least A, B, A even in a short pause.
    fn latches(&self, available: u32, rng: &mut impl Rng) -> Vec<(u32, u32, Distractor)> {
        let a = rng.random_range(0..self.spots.len());
        let b = (a + rng.random_range(1..self.spots.len())) % self.spots.len();
        let mut runs = Vec::new();
        let mut first = 0;
        let count = rng.random_range(3..=6).min((available + 5) / (MIN_RUN + 5));
        for i in 0..count {
            if i > 0 {
                first += rng.random_range(1..=5);
            }
            let reserve = (count - i - 1) * (MIN_RUN + 5);
            let n = rng.random_range(MIN_RUN..=MAX_RUN.min(available - first - reserve));
            let index = if i % 2 == 0 { a } else { b };
            runs.push((first, n, Distractor::latch(self.spots[index], rng)));
            first += n;
        }
        runs
    }
}

fn downtime(
    samples: &mut Vec<Sample>,
    camera: &Camera,
    bg: &Background,
    fps: u32,
    start: f32,
    rng: &mut impl Rng,
) -> f32 {
    let length = rng.random_range(4 * fps..=12 * fps);
    let mut frame = rng.random_range(1..fps);
    while frame + MIN_RUN <= length {
        let remaining = length - frame;
        let runs = if remaining >= 3 * MIN_RUN + 10 && rng.random_bool(0.35) {
            bg.latches(remaining, rng)
        } else {
            vec![(
                0,
                rng.random_range(MIN_RUN..=MAX_RUN.min(remaining)),
                bg.distractor(camera, rng),
            )]
        };
        let base = frame;
        let rolling = runs.len() == 1 && rng.random_bool(0.25);
        for (first, count, run) in runs {
            let x = rng.random_range(1.0..21.);
            let y = rng.random_range(1.0..10.);
            for i in 0..count {
                let t = i as f32 / fps as f32;
                let pixel = if rolling {
                    let z = BALL_RADIUS_M as f32 + 0.45 * (1. - t).max(0.) * (7. * t).sin().abs();
                    noisy_pixel(camera, [x + 2. * t, y, z], rng)
                } else {
                    let p = run.pixel(t, rng);
                    camera.contains(p).then_some(p)
                };
                if let Some(pixel) = pixel {
                    samples.push(Sample {
                        time_s: start + (base + first + i) as f32 / fps as f32,
                        pixel,
                        phase: "dead",
                        clean: rolling,
                        onset_offset_s: None,
                    });
                }
            }
            frame = base + first + count;
        }
        frame += rng.random_range(1..=fps * 2);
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
            let camera = sample_camera(rng.random_bool(0.35), DEFAULT_FOCAL_PX, rng);
            let (events, samples) = rally(hits, &camera, clock, None, noise, rng)?;
            Some((camera, clock.fps, events, samples))
        });
    }
    let clock = sample_clock(rng);
    let fps = clock.fps;
    let camera = sample_camera(rng.random_bool(0.35), 850.0..=1850.0, rng);
    let bg = Background::sample(&camera, rng);
    let points = match rng.random_range(0..10) {
        0 => 0,
        1..=3 => 2,
        _ => 1,
    };
    let mut events = Vec::new();
    let mut samples = Vec::new();
    let mut start = 0.;
    if points == 0 || rng.random_bool(0.35) {
        start = downtime(&mut samples, &camera, &bg, fps, start, rng);
    }
    for i in 0..points {
        let hits = rng.random_range(1..=10);
        let (mut marks, mut observations) =
            (0..200).find_map(|_| rally(hits, &camera, clock, Some(&bg), noise, rng))?;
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
                &bg,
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
    fn latches_repeat_scene_spots_with_run_level_jitter_and_short_gaps() {
        let mut rng = ChaCha8Rng::seed_from_u64(931);
        let camera = sample_camera(false, DEFAULT_FOCAL_PX, &mut rng);
        let [w, h] = camera.image_size_px;
        let mut edges = [false; 4];
        let mut scales = [false; 3];
        let mut lengths = [false; 2];
        for available in 25..=720 {
            let bg = Background::sample(&camera, &mut rng);
            assert!((2..=4).contains(&bg.spots.len()));
            for [x, y] in &bg.spots {
                let (u, v) = (x / w, y / h);
                assert!((0.02..=0.98).contains(&u) && (0.05..=0.95).contains(&v));
                edges[0] |= u < 0.05;
                edges[1] |= u > 0.95;
                edges[2] |= v < 0.08;
                edges[3] |= v > 0.92;
            }
            let runs = bg.latches(available, &mut rng);
            assert!(runs.len() >= 3);
            assert_ne!(runs[0].2.anchor, runs[1].2.anchor);
            for (i, (start, len, run)) in runs.iter().enumerate() {
                assert!(bg.spots.contains(&run.anchor));
                assert_eq!(run.anchor, runs[i % 2].2.anchor);
                assert!((5..=90).contains(len) && start + len <= available);
                lengths[0] |= *len == 5;
                lengths[1] |= *len == 90;
                if i > 0 {
                    let (prev, n, _) = runs[i - 1];
                    assert!((1..=5).contains(&(start - prev - n)));
                }
                let scale = match run.jitter {
                    0. => 0,
                    0.1..=0.4 => 1,
                    1.0..=2.0 => 2,
                    _ => panic!("invalid track jitter"),
                };
                scales[scale] = true;
                for j in 0..*len {
                    let pixel = run.pixel(j as f32 / 30., &mut rng);
                    if scale == 0 {
                        assert_eq!(pixel, run.anchor);
                    }
                    for (x, a) in pixel.into_iter().zip(run.anchor) {
                        assert!((x - a).abs() <= run.jitter + 0.0001);
                    }
                }
            }
        }
        assert!(edges.into_iter().chain(scales).chain(lengths).all(|x| x));
    }

    #[test]
    fn extended_timelines_cover_downtime_net_and_clean_onsets() {
        let mut rng = ChaCha8Rng::seed_from_u64(833);
        let noise = Noise::load().unwrap();
        let (mut quiet, mut net, mut multiple) = (false, false, false);
        let (mut wide, mut zoomed) = (false, false);
        for _ in 0..64 {
            let (camera, _, events, samples) = generate(true, &noise, &mut rng).unwrap();
            let [fx, fy] = camera.focal_px;
            assert_eq!(fx, fy);
            assert!((850.0..=1850.0).contains(&fx));
            wide |= fx < 920.;
            zoomed |= fx > 1450.;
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
        assert!(quiet && net && multiple && wide && zoomed);
    }
}
