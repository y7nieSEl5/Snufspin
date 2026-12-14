//! Continuous rallies on one camera clock. Racket impulses change velocity at
//! the previous arc's position; ground contacts use the shared bounce kernel.
mod noise;
mod players;
mod timeline;
use super::*;
use noise::Noise;
use rand::seq::IndexedRandom;

#[derive(clap::Args)]
pub struct Args {
    /// New output JSONL, one rally per line.
    output: PathBuf,
    #[arg(long, default_value_t = 1000)]
    rallies: usize,
    #[arg(long, default_value_t = 731)]
    seed: u64,
    /// Include multi-point timelines, downtime, longer distractors and net errors.
    #[arg(long)]
    timelines: bool,
    /// Attach synthetic player context to each measured and distractor ball token.
    #[arg(long)]
    player_context: bool,
    /// Additional measured miss and wrong-track runs from training recordings.
    #[arg(long)]
    wasb_noise: Option<PathBuf>,
    /// Save pre-corruption in-play states on the nominal frame grid for training.
    #[arg(long)]
    flight_targets: bool,
}

#[derive(Serialize)]
struct Event {
    time_s: f64,
    position_m: Vector3,
    kind: &'static str,
    #[serde(skip)]
    serve: bool,
}

impl Event {
    fn at(point: Point, kind: &'static str) -> Self {
        Self {
            time_s: point.time_s,
            position_m: point.state.position_m,
            kind,
            serve: false,
        }
    }
}

#[derive(Serialize)]
struct Sample {
    time_s: f32,
    pixel: [f32; 2],
    phase: &'static str,
    clean: bool,
    onset_offset_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    players: Option<crate::rally_tagger::players::Players>,
}

fn next_frame(clock: CaptureClock, time: f64) -> usize {
    let mut frame = ((time - clock.phase_s) * f64::from(clock.fps))
        .floor()
        .max(0.) as usize;
    while clock.time(frame) <= time {
        frame += 1;
    }
    frame
}

fn append_samples(
    samples: &mut Vec<Sample>,
    points: &[Point],
    camera: &Camera,
    phase: &'static str,
    rng: &mut impl Rng,
) {
    for p in points {
        if let Some(pixel) = noisy_pixel(camera, p.state.position_m.map(|v| v as f32), rng) {
            samples.push(Sample {
                time_s: p.time_s as f32,
                pixel,
                phase,
                clean: true,
                onset_offset_s: None,
                players: None,
            });
        }
    }
}

fn mirror(p: Vector3) -> Vector3 {
    [COURT_LENGTH_M - p[0], COURT_WIDTH_M - p[1], p[2]]
}

// A clean observation of an out-of-play ball still has a supervised dead phase.
// A distractor never supplies a phase or a contact offset.
fn assign_onsets(events: &[Event], samples: &mut [Sample]) {
    let mut next = 0;
    let mut pending = None;
    for s in samples {
        while let Some(event) = events.get(next).filter(|e| e.time_s <= f64::from(s.time_s)) {
            if event.kind == "hit" {
                pending = Some(event.time_s);
            }
            next += 1;
        }
        s.onset_offset_s = None;
        if s.phase == "dead" {
            pending = None;
        } else if s.clean {
            s.onset_offset_s = pending.take().map(|t| (f64::from(s.time_s) - t) as f32);
        }
    }
}

// Each segment stops before the next impulse. Never interpolate velocities
// across a racket, net or ground contact. Shifts account for cropping and
// concatenating rallies before assigning labels to nominal video frames.
struct Segment {
    aero: AeroParams,
    points: Vec<Point>,
    start: f64,
    stop: f64,
    shift: f64,
}

impl Segment {
    fn states(&self, fps: u32) -> impl Iterator<Item = (usize, [f32; 6])> + '_ {
        let rate = f64::from(fps);
        let index = |t: f64| ((t + self.shift) * rate).ceil().max(0.) as usize;
        let start = index(self.start);
        let end = index(self.stop);
        (start..end).map(move |frame| {
            let t = frame as f64 / rate - self.shift;
            let j = self
                .points
                .partition_point(|p| p.time_s <= t)
                .saturating_sub(1);
            let p = self.points[j];
            let state = self.aero.integrate(p.state, (t - p.time_s).max(0.));
            let [x, y, z] = state.position_m;
            let [vx, vy, vz] = state.velocity_m_s;
            (frame, [x, y, z, vx, vy, vz].map(|v| v as f32))
        })
    }
}

fn rally(
    hits: usize,
    camera: &Camera,
    clock: CaptureClock,
    background: Option<&timeline::Background>,
    noise: &Noise,
    rng: &mut impl Rng,
) -> Option<(Vec<Event>, Vec<Sample>, Vec<Segment>)> {
    let fps = clock.fps;
    let params = Parameters::sample(rng);
    let aero = AeroParams {
        cd0: params.cd0,
        spin_decay_per_s: params.spin_decay_per_s,
    };
    let ground = BounceParams {
        normal_restitution: params.normal_restitution,
        tangential_restitution: params.tangential_restitution,
        friction: params.friction,
    };
    let opener = *[
        LaunchProfile::RecreationalServe,
        LaunchProfile::CompetitiveFlatServe,
        LaunchProfile::CompetitiveKickServe,
        LaunchProfile::CompetitiveSliceServe,
        LaunchProfile::RecreationalGroundstroke,
        LaunchProfile::CompetitiveGroundstroke,
    ]
    .choose(rng)?;
    let toss_duration = if opener.is_serve() {
        rng.random_range(0.55..0.85)
    } else {
        0.
    };
    let dribble = (background.is_some() && opener.is_serve() && rng.random_bool(0.6))
        .then(|| timeline::Dribble::sample(fps, rng));
    let opening_time = toss_duration + dribble.map_or(0., |d| d.duration_s);
    let mut events = Vec::new();
    let mut samples = Vec::new();
    let mut segments = Vec::new();
    let mut racket: Option<Point> = None;
    for shot in 0..hits {
        let volley = shot + 1 < hits && !(shot == 0 && opener.is_serve()) && rng.random_bool(0.16);
        let profile = if shot == 0 {
            opener
        } else if rng.random_bool(0.5) {
            LaunchProfile::RecreationalGroundstroke
        } else {
            LaunchProfile::CompetitiveGroundstroke
        };
        let allow_error = shot + 1 == hits && rng.random_bool(0.35);
        let lob = shot > 0 && rng.random_bool(0.10);
        let net_error = background.is_some() && shot + 1 == hits && rng.random_bool(0.14);
        let (launch, incoming, rebound, intercept, to_far, out) = (0..128).find_map(|_| {
            let spin = profile.spin_rad_s(rng);
            let (pos, vel) = if let Some(p) = racket {
                let pos = p.state.position_m;
                let near = pos[0] < COURT_LENGTH_M / 2.;
                let local = if near { pos } else { mirror(pos) };
                let v = if lob {
                    // High arc with a deep target. Trace and reject with the same RK4 checks.
                    let flight = rng.random_range(1.7..2.5);
                    let target = rng.random_range(17.0..23.5);
                    [
                        1.25 * (target - local[0]) / flight,
                        (rng.random_range(2.0..9.0) - local[1]) / flight,
                        0.55 * GRAVITY_M_S2 * flight - local[2] / flight,
                    ]
                } else {
                    groundstroke_velocity(local, profile, rng)
                };
                (pos, if near { v } else { [-v[0], -v[1], v[2]] })
            } else {
                procedural_launch(profile, spin, aero, rng)
            };
            let mut vel = vel;
            if net_error {
                // Aim low on the last shot, accepting only actual cord/mesh intersections.
                let dt = 1.13 * (COURT_LENGTH_M / 2. - pos[0]) / vel[0];
                vel[2] = (rng.random_range(0.25..0.9) - pos[2]) / dt + 0.5 * GRAVITY_M_S2 * dt;
            }
            let launch = Point {
                time_s: racket.map_or(opening_time, |p| p.time_s),
                state: FlightState {
                    position_m: pos,
                    velocity_m_s: vel,
                    spin_rad_s: world_spin(vel, spin),
                },
            };
            let incoming = trace_arc(
                aero,
                launch,
                launch.time_s + MAX_INCOMING_S,
                clock,
                next_frame(clock, launch.time_s),
            );
            let far = vel[0] > 0.;
            if net_error {
                let (before, drop) = timeline::net_drop(incoming, aero, clock)?;
                return Some((launch, before, drop, None, far, true));
            }
            let bounce = incoming.end();
            let landing = if far {
                bounce.state.position_m
            } else {
                mirror(bounce.state.position_m)
            };
            let out = landing[0] > COURT_LENGTH_M
                || (landing[1] - COURT_WIDTH_M / 2.).abs() > SINGLES_WIDTH_M / 2.
                || (profile.is_serve() && !serve_landed_in_box(pos, bounce.state.position_m));
            if !incoming.ends_at_contact
                || incoming.intersects_net()
                || landing[0] < COURT_LENGTH_M / 2.
                || landing[0] > COURT_LENGTH_M + 4.
                || (out && !allow_error)
            {
                return None;
            }
            let rebound = trace_arc(
                aero,
                Point {
                    time_s: bounce.time_s,
                    state: ground.bounce(bounce.state),
                },
                bounce.time_s + MAX_INCOMING_S,
                clock,
                next_frame(clock, bounce.time_s),
            );
            if !rebound.ends_at_contact || rebound.intersects_net() {
                return None;
            }
            let mut intercept = None;
            if shot + 1 < hits {
                let arc = if volley { &incoming } else { &rebound };
                let reachable: Vec<_> = arc
                    .points
                    .windows(2)
                    .filter(|w| {
                        w.iter().all(|p| {
                            let [x, y, z] = if far {
                                p.state.position_m
                            } else {
                                mirror(p.state.position_m)
                            };
                            (COURT_LENGTH_M / 2. + 1.0..=COURT_LENGTH_M + 3.0).contains(&x)
                                && (-1.0..=COURT_WIDTH_M + 1.0).contains(&y)
                                && (0.55..=2.15).contains(&z)
                        })
                    })
                    .collect();
                let pair = reachable.choose(rng)?;
                let dt = (pair[1].time_s - pair[0].time_s) * rng.random_range(0.02..0.98);
                intercept = Some(Point {
                    time_s: pair[0].time_s + dt,
                    state: aero.integrate(pair[0].state, dt),
                });
            }
            Some((launch, incoming, rebound, intercept, far, out))
        })?;
        if shot == 0 && opener.is_serve() {
            let mut state = launch.state;
            state.velocity_m_s = [
                0.,
                0.,
                (state.position_m[2] - 1.45) / toss_duration - GRAVITY_M_S2 * toss_duration / 2.,
            ];
            state.spin_rad_s = [0.; 3];
            // The pre-serve routine runs at the actual server's position,
            // immediately before the toss, on the very same exposure clock.
            let first_toss = dribble.map_or(0, |d| {
                d.render(&mut samples, camera, clock, state.position_m, rng)
            });
            let toss: Vec<_> = (first_toss..next_frame(clock, opening_time))
                .map(|i| {
                    let time_s = clock.time(i);
                    Point {
                        time_s,
                        state: aero.integrate(state, time_s - opening_time),
                    }
                })
                .collect();
            append_samples(&mut samples, &toss, camera, "dead", rng);
        }
        let mut hit = Event::at(launch, "hit");
        hit.serve = shot == 0 && opener.is_serve();
        events.push(hit);
        let end = intercept.map_or(f64::INFINITY, |p| p.time_s);
        for (arc, phase) in [
            (
                &incoming,
                if to_far {
                    "incoming_to_far"
                } else {
                    "incoming_to_near"
                },
            ),
            (
                &rebound,
                if out {
                    "dead"
                } else if to_far {
                    "rebound_to_far"
                } else {
                    "rebound_to_near"
                },
            ),
        ] {
            // Capture before missing runs, shot-wide dropout and false detections.
            if phase != "dead" && arc.points[0].time_s < end {
                segments.push(Segment {
                    aero,
                    points: arc.points.clone(),
                    start: arc.points[0].time_s,
                    stop: end.min(arc.end().time_s),
                    shift: 0.,
                });
            }
            let points = arc.exposures();
            let count = points.partition_point(|p| p.time_s < end);
            if phase.starts_with("rebound") && intercept.is_some() && rng.random_bool(0.12) {
                continue;
            }
            let mut visible = Vec::new();
            append_samples(&mut visible, &points[..count], camera, phase, rng);
            noise.corrupt(&mut visible, camera, fps, rng);
            if let Some(scene) = background
                && rng.random_bool(0.20)
            {
                scene.replace_run(&mut visible, camera, fps, rng);
            }
            samples.extend(visible);
        }
        if !volley {
            events.push(Event::at(
                incoming.end(),
                if net_error { "net" } else { "bounce" },
            ));
        }
        if intercept.is_none() {
            let second = rebound.end();
            events.push(Event::at(second, "bounce"));
            let tail = trace_arc(
                aero,
                Point {
                    time_s: second.time_s,
                    state: ground.bounce(second.state),
                },
                second.time_s + MAX_INCOMING_S,
                clock,
                next_frame(clock, second.time_s),
            );
            append_samples(&mut samples, tail.exposures(), camera, "dead", rng);
            if tail.ends_at_contact {
                let third = tail.end();
                events.push(Event::at(third, "bounce"));
                let mut roll = Vec::new();
                let start = next_frame(clock, third.time_s);
                for i in start..start + rng.random_range(8..=fps as usize) {
                    let time_s = clock.time(i);
                    let mut state = third.state;
                    for axis in 0..2 {
                        state.position_m[axis] += state.velocity_m_s[axis]
                            * (1. - (-2. * (time_s - third.time_s)).exp())
                            / 2.;
                    }
                    roll.push(Point { time_s, state });
                }
                append_samples(&mut samples, &roll, camera, "dead", rng);
            }
        }
        racket = intercept;
    }
    let contacts: Vec<_> = events.iter().filter(|e| e.kind == "hit").collect();
    for hit in &contacts {
        let gap = rng.random_range(0..=10) as f64 / f64::from(fps);
        let before = rng.random_range(0.0..=gap);
        samples.retain(|s| {
            !(hit.time_s - before..hit.time_s + gap - before).contains(&f64::from(s.time_s))
        });
    }
    assign_onsets(&events, &mut samples);
    // Crop after labeling so a flight already in progress cannot acquire a new onset.
    if hits > 1 && rng.random_bool(0.25) {
        let start = rng.random_range(0.0..contacts.last()?.time_s);
        for seg in &mut segments {
            seg.start = seg.start.max(start);
            seg.shift -= start;
        }
        samples.retain(|s| f64::from(s.time_s) >= start);
        events.retain(|e| e.time_s >= start);
        for s in &mut samples {
            if s.onset_offset_s
                .is_some_and(|dt| f64::from(s.time_s - dt) < start)
            {
                s.onset_offset_s = None;
            }
            s.time_s -= start as f32;
        }
        for e in &mut events {
            e.time_s -= start;
        }
    }
    Some((events, samples, segments))
}

pub fn generate(args: Args) -> Result<()> {
    ensure!(args.rallies > 0, "request at least one rally");
    let mut noise = Noise::load()?;
    if let Some(path) = args.wasb_noise {
        noise.add_wasb_runs(&path)?;
    }
    let mut writer = BufWriter::new(File::create_new(&args.output)?);
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    // Keep the seeded ball tracks byte-for-byte independent of this augmentation.
    let mut pose_rng = ChaCha8Rng::seed_from_u64(args.seed ^ 0x927b_043c_137e_7921);
    for id in 0..args.rallies {
        let (camera, fps, events, mut samples, segments) =
            timeline::generate(args.timelines, &noise, &mut rng)
                .with_context(|| format!("could not generate timeline {id}"))?;
        if args.player_context {
            players::attach(&camera, fps, &events, &mut samples, &mut pose_rng);
        }
        let mut row =
            json!({"rally_id":id,"camera":camera,"fps":fps,"events":events,"samples":samples});
        if args.flight_targets {
            let states: Vec<_> = segments.iter().flat_map(|s| s.states(fps)).collect();
            ensure!(
                states.windows(2).all(|w| w[0].0 < w[1].0),
                "overlapping flights"
            );
            row["flight_states"] = json!(states);
        }
        write_line(&mut writer, &row)?;
    }
    Ok(writer.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flight_clock_respects_crop_shift_and_velocity_jump() {
        let segment = |start: f64, stop: f64, vx: f64| Segment {
            start,
            stop,
            shift: 1.5,
            aero: AeroParams {
                cd0: 0.55,
                spin_decay_per_s: 0.1,
            },
            points: vec![Point {
                time_s: start,
                state: FlightState {
                    position_m: [10., 5., 2.],
                    velocity_m_s: [vx, 0., 0.],
                    spin_rad_s: [0.; 3],
                },
            }],
        };
        let mut a = segment(0., 0.5, 20.);
        a.start = 0.4;
        let b = segment(0.5, 0.6, -20.);
        let states: Vec<_> = a.states(30).chain(b.states(30)).collect();
        assert_eq!(
            states.iter().map(|s| s.0).collect::<Vec<_>>(),
            (57..63).collect::<Vec<_>>()
        );
        assert!(states[2].1[3] > 0.);
        assert_eq!(states[3].1[3], -20.);
    }

    #[test]
    fn missed_shot_does_not_steal_next_onset() {
        let events = [0., 1., 2.].map(|time_s| Event {
            time_s,
            position_m: [0.; 3],
            kind: "hit",
            serve: false,
        });
        let mut samples = [
            (0.1, false),
            (1.1, false),
            (1.2, true),
            (1.3, true),
            (2.25, true),
        ]
        .map(|(time_s, clean)| Sample {
            time_s,
            pixel: [0.; 2],
            phase: "incoming_to_far",
            clean,
            onset_offset_s: None,
            players: None,
        });
        assign_onsets(&events, &mut samples);
        assert!(samples[0].onset_offset_s.is_none() && samples[1].onset_offset_s.is_none());
        assert!((samples[2].onset_offset_s.unwrap() - 0.2).abs() < 1e-6);
        assert!(samples[3].onset_offset_s.is_none());
        assert_eq!(samples[4].onset_offset_s, Some(0.25));
        assert_eq!(events.len(), 3);
    }
}
