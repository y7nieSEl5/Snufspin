//! Continuous rallies on one camera clock. Racket impulses change velocity at
//! the previous arc's position; ground contacts use the shared bounce kernel.
use super::*;
use rand::seq::IndexedRandom;

#[derive(clap::Args)]
pub struct Args {
    /// New output JSONL, one rally per line.
    output: PathBuf,
    #[arg(long, default_value_t = 1000)]
    rallies: usize,
    #[arg(long, default_value_t = 731)]
    seed: u64,
}

#[derive(Serialize)]
struct Event {
    time_s: f64,
    position_m: Vector3,
    kind: &'static str,
}

impl Event {
    fn at(point: Point, kind: &'static str) -> Self {
        Self {
            time_s: point.time_s,
            position_m: point.state.position_m,
            kind,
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
            });
        }
    }
}

fn mirror(p: Vector3) -> Vector3 {
    [COURT_LENGTH_M - p[0], COURT_WIDTH_M - p[1], p[2]]
}

fn rally(hits: usize, rng: &mut impl Rng) -> Option<(Camera, u32, Vec<Event>, Vec<Sample>)> {
    let fps = if rng.random_bool(0.5) { 30 } else { 60 };
    let clock = CaptureClock {
        fps,
        phase_s: rng.random_range(0.000001..1.0 / f64::from(fps)),
    };
    let oblique = rng.random_bool(0.35);
    let camera = sample_camera(oblique, rng);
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
    let mut events = Vec::new();
    let mut samples = Vec::new();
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
        let (launch, incoming, rebound, intercept, to_far) = (0..128).find_map(|_| {
            let spin = profile.spin_rad_s(rng);
            let (pos, vel) = if let Some(p) = racket {
                let pos = p.state.position_m;
                let near = pos[0] < COURT_LENGTH_M / 2.;
                let v = groundstroke_velocity(if near { pos } else { mirror(pos) }, profile, rng);
                (pos, if near { v } else { [-v[0], -v[1], v[2]] })
            } else {
                procedural_launch(profile, spin, aero, rng)
            };
            let launch = Point {
                time_s: racket.map_or(0., |p| p.time_s),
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
            let bounce = incoming.end();
            let far = vel[0] > 0.;
            let landing = if far {
                bounce.state.position_m
            } else {
                mirror(bounce.state.position_m)
            };
            if !incoming.ends_at_contact
                || incoming.intersects_net()
                || !(COURT_LENGTH_M / 2. ..=COURT_LENGTH_M).contains(&landing[0])
                || (landing[1] - COURT_WIDTH_M / 2.).abs() > SINGLES_WIDTH_M / 2.
                || (profile.is_serve() && !serve_landed_in_box(pos, bounce.state.position_m))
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
            Some((launch, incoming, rebound, intercept, far))
        })?;
        events.push(Event::at(launch, "hit"));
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
                if to_far {
                    "rebound_to_far"
                } else {
                    "rebound_to_near"
                },
            ),
        ] {
            let points = arc.exposures();
            let count = points.partition_point(|p| p.time_s < end);
            append_samples(&mut samples, &points[..count], &camera, phase, rng);
        }
        if !volley {
            events.push(Event::at(incoming.end(), "bounce"));
        }
        if intercept.is_none() {
            events.push(Event::at(rebound.end(), "bounce"));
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
    for (i, hit) in contacts.iter().enumerate() {
        let j = samples.partition_point(|s| f64::from(s.time_s) < hit.time_s);
        if let Some(s) = samples.get_mut(j) {
            if contacts
                .get(i + 1)
                .is_none_or(|next| f64::from(s.time_s) < next.time_s)
            {
                s.onset_offset_s = Some((f64::from(s.time_s) - hit.time_s) as f32);
            }
        }
    }
    Some((camera, fps, events, samples))
}

pub fn generate(args: Args) -> Result<()> {
    ensure!(args.rallies > 0, "request at least one rally");
    let mut writer = BufWriter::new(File::create_new(&args.output)?);
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    for id in 0..args.rallies {
        let hits = rng.random_range(1..=10);
        let (camera, fps, events, samples) = (0..100)
            .find_map(|_| rally(hits, &mut rng))
            .with_context(|| format!("could not generate rally {id} with {hits} hits"))?;
        write_line(
            &mut writer,
            &json!({"rally_id":id,"camera":camera,"fps":fps,"events":events,"samples":samples}),
        )?;
    }
    Ok(writer.flush()?)
}
