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
    /// Generate multi-point activity sequences with explicit state boundaries.
    #[arg(long, conflicts_with_all = ["timelines", "player_context"])]
    activities: bool,
    /// Add low pickups, backspin drops and a same-side travel limit.
    #[arg(long, requires = "activities")]
    varied_shots: bool,
    /// Attach synthetic player context to each measured and distractor ball token.
    #[arg(long)]
    player_context: bool,
    /// Additional measured miss and wrong-track runs from training recordings.
    #[arg(long)]
    wasb_noise: Option<PathBuf>,
}

#[derive(Serialize)]
struct Event {
    time_s: f64,
    position_m: Vector3,
    kind: &'static str,
    #[serde(skip)]
    serve: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    drop_shot: bool,
}

impl Event {
    fn at(point: Point, kind: &'static str) -> Self {
        Self {
            time_s: point.time_s,
            position_m: point.state.position_m,
            kind,
            serve: false,
            drop_shot: false,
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

type Transitions = Vec<(f64, &'static str)>;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Legacy,
    Activities,
    Varied,
}

// A soft backspin shot. Reject candidates by their simulated landing and
// second bounce below, including on shots cut short by a return.
fn drop_velocity(local: Vector3, rng: &mut impl Rng) -> Vector3 {
    let dx = COURT_LENGTH_M / 2. + rng.random_range(1.0..3.2) - local[0];
    let dy = rng.random_range(2.0..9.0) - local[1];
    let flight = rng.random_range(0.55..0.95) + 0.055 * dx;
    let scale = (1.0 + 0.012 * dx) / flight;
    [
        scale * dx,
        scale * dy,
        0.5 * GRAVITY_M_S2 * flight - local[2] / flight,
    ]
}

fn rally(
    hits: usize,
    camera: &Camera,
    clock: CaptureClock,
    background: Option<&timeline::Background>,
    noise: &Noise,
    mode: Mode,
    rng: &mut impl Rng,
) -> Option<(Vec<Event>, Vec<Sample>, Transitions)> {
    let activities = mode != Mode::Legacy;
    let varied = mode == Mode::Varied;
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
    let mut events: Vec<Event> = Vec::new();
    let mut samples = Vec::new();
    let mut states = Vec::new();
    if activities {
        if let Some(d) = dribble {
            states.push((0., "dribble"));
            states.push((d.duration_s, "serve"));
        } else if opener.is_serve() {
            states.push((0., "serve"));
        }
        states.push((opening_time, "rally"));
    }
    let mut racket: Option<Point> = None;
    for shot in 0..hits {
        let volley = shot + 1 < hits && !(shot == 0 && opener.is_serve()) && rng.random_bool(0.16);
        // Sample a continued point after a second bounce, with a reachable
        // contact on the next arc. Never splice an unrelated launch onto it.
        let delayed = activities && shot + 1 < hits && !volley && rng.random_bool(0.18);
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
        let drop_shot = varied
            && shot > 0
            && !volley
            && !delayed
            && !lob
            && !net_error
            && !allow_error
            && rng.random_bool(0.14);
        let allow_low = varied && !volley && (drop_shot || rng.random_bool(0.16));
        let last_receiver = events.iter().rev().find(|e| e.kind == "hit");
        let (launch, incoming, rebound, extra, intercept, to_far, out) =
            (0..128).find_map(|_| {
                let spin = if drop_shot {
                    [
                        rng.random_range(-220.0..-65.0),
                        rng.random_range(-45.0..45.0),
                    ]
                } else {
                    profile.spin_rad_s(rng)
                };
                let (pos, vel) = if let Some(p) = racket {
                    let pos = p.state.position_m;
                    let near = pos[0] < COURT_LENGTH_M / 2.;
                    let local = if near { pos } else { mirror(pos) };
                    let v = if drop_shot {
                        drop_velocity(local, rng)
                    } else if lob {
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
                    return Some((launch, before, drop, None, None, far, true));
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
                    || (drop_shot && landing[0] > COURT_LENGTH_M / 2. + 3.)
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
                if drop_shot
                    && (rebound.end().state.position_m[0] - COURT_LENGTH_M / 2.).abs() > 6.4
                {
                    return None;
                }
                let extra = delayed.then(|| {
                    let second = rebound.end();
                    trace_arc(
                        aero,
                        Point {
                            time_s: second.time_s,
                            state: ground.bounce(second.state),
                        },
                        second.time_s + MAX_INCOMING_S,
                        clock,
                        next_frame(clock, second.time_s),
                    )
                });
                let mut intercept = None;
                if shot + 1 < hits {
                    let arc = if volley {
                        &incoming
                    } else {
                        extra.as_ref().unwrap_or(&rebound)
                    };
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
                                if varied && let Some(last) = last_receiver {
                                    let [a, b, _] = last.position_m;
                                    let [u, v, _] = p.state.position_m;
                                    // Generous reach allowance for racket, stance and lateral movement.
                                    if (u - a).hypot(v - b) > 2.5 + 7.0 * (p.time_s - last.time_s) {
                                        return false;
                                    }
                                }
                                (COURT_LENGTH_M / 2. + 1.0..=COURT_LENGTH_M + 3.0).contains(&x)
                                    && (-1.0..=COURT_WIDTH_M + 1.0).contains(&y)
                                    && (if delayed || allow_low { 0.22 } else { 0.55 }..=2.15)
                                        .contains(&z)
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
                Some((launch, incoming, rebound, extra, intercept, far, out))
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
        hit.drop_shot = drop_shot;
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
        if let Some(arc) = extra {
            let second = rebound.end();
            events.push(Event::at(second, "bounce"));
            states.push((second.time_s, "delayed_return"));
            states.push((end, "rally"));
            let mut visible = Vec::new();
            let n = arc.exposures().partition_point(|p| p.time_s < end);
            append_samples(
                &mut visible,
                &arc.exposures()[..n],
                camera,
                if to_far {
                    "rebound_to_far"
                } else {
                    "rebound_to_near"
                },
                rng,
            );
            noise.corrupt(&mut visible, camera, fps, rng);
            samples.extend(visible);
        }
        if intercept.is_none() {
            if activities {
                let stop = if out { incoming.end() } else { rebound.end() };
                states.push((stop.time_s, "loose"));
            }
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
    if !activities && hits > 1 && rng.random_bool(0.25) {
        let start = rng.random_range(0.0..contacts.last()?.time_s);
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
    Some((events, samples, states))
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
        if args.activities {
            let row = timeline::session(id, &noise, args.varied_shots, &mut rng)
                .with_context(|| format!("could not generate activity session {id}"))?;
            write_line(&mut writer, &row)?;
            continue;
        }
        let (camera, fps, events, mut samples) =
            timeline::generate(args.timelines, &noise, &mut rng)
                .with_context(|| format!("could not generate timeline {id}"))?;
        if args.player_context {
            players::attach(&camera, fps, &events, &mut samples, &mut pose_rng);
        }
        write_line(
            &mut writer,
            &json!({"rally_id":id,"camera":camera,"fps":fps,"events":events,"samples":samples}),
        )?;
    }
    Ok(writer.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missed_shot_does_not_steal_next_onset() {
        let events = [0., 1., 2.].map(|time_s| Event {
            time_s,
            position_m: [0.; 3],
            kind: "hit",
            serve: false,
            drop_shot: false,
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
