//! Render synthetic two-arc observations and disjoint geometry labels on sc4.

use anyhow::{Context, Result, ensure};
use clap::Args;
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::json;
use snufspin_shot::physics::{AeroParams, BALL_RADIUS_M, BounceParams, FlightState, Vector3};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

use crate::{
    data::{
        Augment, BounceMark, Detection, ShotInput, ShotRecord, Split, Trajectory, noisy_pixel,
        read_data,
    },
    geometry::{Camera, look_at},
};

const MAX_INCOMING_S: f64 = 8.0;
const MAX_REBOUND_S: f64 = 0.8;
const COURT_LENGTH_M: f64 = 23.77;
const COURT_WIDTH_M: f64 = 10.97;
const NET_POST_OFFSET_M: f64 = 0.914;
const NET_CENTER_HEIGHT_M: f64 = 0.914;
const NET_POST_HEIGHT_M: f64 = 1.07;

#[derive(Args)]
pub struct GenerateArgs {
    /// Frozen AD shot export with original physical-shot IDs and split labels.
    ad_shots: PathBuf,
    /// New directory for observation, reference and summary files.
    output: PathBuf,
    #[arg(long, default_value_t = 50000)]
    flights: usize,
    #[arg(long, default_value_t = 731)]
    seed: u64,
}

#[derive(Clone, Copy)]
struct Point {
    time_s: f64,
    state: FlightState,
}

#[derive(Clone, Copy)]
struct CaptureClock {
    fps: u32,
    phase_s: f64,
}

impl CaptureClock {
    fn time(self, frame: usize) -> f64 {
        self.phase_s + frame as f64 / f64::from(self.fps)
    }
}

struct Arc {
    points: Vec<Point>,
    ends_at_contact: bool,
}

impl Arc {
    fn end(&self) -> Point {
        *self.points.last().unwrap()
    }

    fn exposures(&self) -> &[Point] {
        // Endpoints are exact boundary states, distinct from video exposures.
        &self.points[1..self.points.len() - 1]
    }

    fn trajectory(&self) -> Trajectory {
        Trajectory {
            times_s: self.points.iter().map(|p| p.time_s as f32).collect(),
            positions_m: self
                .points
                .iter()
                .map(|p| p.state.position_m.map(|x| x as f32))
                .collect(),
            velocity_m_s: self
                .points
                .iter()
                .map(|p| p.state.velocity_m_s.map(|x| x as f32))
                .collect(),
        }
    }

    fn intersects_net(&self) -> bool {
        let half_width = COURT_WIDTH_M / 2.0 + NET_POST_OFFSET_M;
        self.points.windows(2).any(|pair| {
            let [x0, y0, z0] = pair[0].state.position_m;
            let [x1, y1, z1] = pair[1].state.position_m;
            let u = (COURT_LENGTH_M / 2.0 - x0) / (x1 - x0);
            if !(0.0..=1.0).contains(&u) {
                return false;
            }
            let lateral = (y0 + u * (y1 - y0) - COURT_WIDTH_M / 2.0).abs();
            // Approximate the sagging net cord between the center strap and posts.
            let relative_y = (lateral / half_width).min(1.0);
            let height = NET_CENTER_HEIGHT_M
                + (NET_POST_HEIGHT_M - NET_CENTER_HEIGHT_M) * relative_y.powi(2);
            lateral <= half_width + BALL_RADIUS_M && z0 + u * (z1 - z0) <= height + BALL_RADIUS_M
        })
    }
}

fn find_contact(aero: AeroParams, start: Point, bracket_s: f64) -> Point {
    let (mut lo, mut hi) = (0.0, bracket_s);
    for _ in 0..21 {
        let mid = 0.5 * (lo + hi);
        let candidate = aero.integrate(start.state, mid);
        if candidate.position_m[2] > BALL_RADIUS_M {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let offset = 0.5 * (lo + hi);
    let mut state = aero.integrate(start.state, offset);
    state.position_m[2] = BALL_RADIUS_M;
    Point {
        time_s: start.time_s + offset,
        state,
    }
}

fn trace_arc(
    aero: AeroParams,
    launch: Point,
    deadline_s: f64,
    clock: CaptureClock,
    mut frame: usize,
) -> Arc {
    let mut current = launch;
    let mut points = vec![current];
    loop {
        let time_s = clock.time(frame).min(deadline_s);
        let dt = time_s - current.time_s;
        let next = aero.integrate(current.state, dt);
        if next.position_m[2] <= BALL_RADIUS_M {
            points.push(find_contact(aero, current, dt));
            return Arc {
                points,
                ends_at_contact: true,
            };
        }
        current = Point {
            time_s,
            state: next,
        };
        points.push(current);
        if time_s == deadline_s {
            return Arc {
                points,
                ends_at_contact: false,
            };
        }
        frame += 1;
    }
}

#[derive(Serialize)]
struct Parameters {
    cd0: f64,
    spin_decay_per_s: f64,
    normal_restitution: f64,
    tangential_restitution: f64,
    friction: f64,
}

impl Parameters {
    fn sample(rng: &mut impl Rng) -> Self {
        Self {
            cd0: rng.random_range(0.52..=0.62),
            spin_decay_per_s: 0.05,
            normal_restitution: rng.random_range(0.68..=0.80),
            tangential_restitution: rng.random_range(0.0..=0.18),
            friction: rng.random_range(0.55..=0.80),
        }
    }
}

fn amateur_launch(rng: &mut impl Rng) -> (Vector3, Vector3) {
    let mut position: Vector3 = [
        rng.random_range(-0.7..=5.5),
        rng.random_range(0.6..=10.4),
        rng.random_range(0.65..=2.25),
    ];
    let dx = rng.random_range(16.5..=23.0) - position[0];
    let dy = rng.random_range(0.8..=10.17) - position[1];
    let distance = dx.hypot(dy);
    let speed = rng.random_range(45.0..=130.0) / 3.6;
    let time = 1.23 * distance / speed;
    // Aim toward the far court with a launch elevation chosen for the target range.
    let pitch = ((4.9 * time - (position[2] - BALL_RADIUS_M) / time) / speed).atan()
        + rng.random_range(-0.025..=0.025);
    let mut velocity = [
        speed * pitch.cos() * dx / distance,
        speed * pitch.cos() * dy / distance,
        speed * pitch.sin(),
    ];
    if rng.random_bool(0.5) {
        position = [
            COURT_LENGTH_M - position[0],
            COURT_WIDTH_M - position[1],
            position[2],
        ];
        velocity = [-velocity[0], -velocity[1], velocity[2]];
    }
    (position, velocity)
}

struct Simulated {
    incoming: Arc,
    outgoing: Arc,
    spin_rad_s: [f64; 2],
    parameters: Parameters,
}

fn simulate(
    source: Option<&ShotRecord>,
    clock: CaptureClock,
    rng: &mut impl Rng,
) -> Option<Simulated> {
    let (position_m, velocity_m_s) = if let Some(source) = source {
        let path = source.flight()?;
        (
            path.positions_m[0].map(f64::from),
            path.velocity_m_s[0].map(f64::from),
        )
    } else {
        amateur_launch(rng)
    };
    let [vx, vy, _] = velocity_m_s;
    let speed = vx.hypot(vy);
    if position_m[2] <= BALL_RADIUS_M || speed < 1e-4 {
        return None;
    }
    let to_rad_s = std::f64::consts::TAU / 60.0;
    let top = rng.random_range(-1500.0..=2200.0) * to_rad_s;
    let side = rng.random_range(-400.0..=400.0) * to_rad_s;
    let launch = Point {
        time_s: 0.0,
        state: FlightState {
            position_m,
            velocity_m_s,
            spin_rad_s: [-vy / speed * top, vx / speed * top, side],
        },
    };
    let parameters = Parameters::sample(rng);
    let aero = AeroParams {
        cd0: parameters.cd0,
        spin_decay_per_s: parameters.spin_decay_per_s,
    };
    let incoming = trace_arc(aero, launch, MAX_INCOMING_S, clock, 0);
    let contact = incoming.end();
    if !incoming.ends_at_contact
        || contact.time_s < 0.12
        || contact.state.velocity_m_s[2] >= 0.0
        || incoming.intersects_net()
    {
        return None;
    }
    let bounce = BounceParams {
        normal_restitution: parameters.normal_restitution,
        tangential_restitution: parameters.tangential_restitution,
        friction: parameters.friction,
    };
    let outgoing = trace_arc(
        aero,
        Point {
            time_s: contact.time_s,
            state: bounce.bounce(contact.state),
        },
        contact.time_s + MAX_REBOUND_S,
        clock,
        incoming.exposures().len(),
    );
    if outgoing.intersects_net() {
        return None;
    }
    Some(Simulated {
        incoming,
        outgoing,
        spin_rad_s: [top, side],
        parameters,
    })
}

fn sample_camera(oblique: bool, rng: &mut impl Rng) -> Camera {
    let y = if oblique {
        if rng.random_bool(0.5) {
            rng.random_range(-8.0..=-3.5)
        } else {
            rng.random_range(14.47..=18.97)
        }
    } else {
        rng.random_range(-0.5..=11.47)
    };
    let camera = look_at(
        [
            rng.random_range(-7.5..=-3.3),
            y,
            rng.random_range(1.2..=4.8),
        ],
        [
            rng.random_range(10.1..=13.7),
            rng.random_range(4.6..=6.37),
            rng.random_range(0.85..=1.75),
        ],
        rng.random_range(920.0..=1450.0),
    );
    if rng.random_bool(0.5) {
        camera.half_turn()
    } else {
        camera
    }
}

#[derive(Default)]
struct Track {
    detections: Vec<Detection>,
    clean: Vec<bool>,
    gaps: usize,
}

fn render_arc(
    exposures: &[Point],
    camera: &Camera,
    augment: &Augment,
    fps: u32,
    rng: &mut impl Rng,
) -> Track {
    let mut pixels: Vec<_> = exposures
        .iter()
        .map(|point| {
            let pixel = noisy_pixel(camera, point.state.position_m.map(|x| x as f32), rng)?;
            Some(Detection {
                time_s: point.time_s as f32,
                pixel,
            })
        })
        .collect();
    let visible = pixels.iter().flatten().count();
    if rng.random_bool(0.5) {
        augment.gaps(&mut pixels, fps as f32, rng);
    }
    let gaps = visible - pixels.iter().flatten().count();
    let wrong = if rng.random_bool(0.3) {
        augment.wrong(&mut pixels, camera, fps as f32, rng)
    } else {
        None
    };
    let (detections, clean) = pixels
        .into_iter()
        .enumerate()
        .filter_map(|(i, d)| Some((d?, !wrong.as_ref().is_some_and(|range| range.contains(&i)))))
        .unzip();
    Track {
        detections,
        clean,
        gaps,
    }
}

impl Track {
    fn supported(&self, min_clean: usize, min_span_s: f32) -> bool {
        let mut times = self
            .detections
            .iter()
            .zip(&self.clean)
            .filter_map(|(d, &clean)| clean.then_some(d.time_s));
        let Some(first) = times.next() else {
            return false;
        };
        let mut count = 1;
        let mut last = first;
        for time in times {
            count += 1;
            last = time;
        }
        count >= min_clean && last - first >= min_span_s
    }
}

#[derive(Clone, Copy)]
struct RenderPlan {
    fps: u32,
    one_arc: bool,
    oblique: bool,
}

struct Rendered {
    input: ShotInput,
    incoming_clean: Vec<bool>,
    outgoing_clean: Vec<bool>,
    gaps: usize,
}

fn render(
    flight: &Simulated,
    plan: RenderPlan,
    augment: &Augment,
    rng: &mut impl Rng,
) -> Option<Rendered> {
    let camera = sample_camera(plan.oblique, rng);
    let contact = flight.incoming.end();
    let mut incoming_frames = flight.incoming.exposures();
    if plan.one_arc {
        let cutoff = contact.time_s * rng.random_range(0.82..=0.98);
        incoming_frames =
            &incoming_frames[..incoming_frames.partition_point(|frame| frame.time_s <= cutoff)];
    } else {
        camera.project(contact.state.position_m.map(|x| x as f32))?;
    }
    let incoming = render_arc(incoming_frames, &camera, augment, plan.fps, rng);
    if !incoming.supported(6, 0.12) {
        return None;
    }
    let last_pre = incoming.detections.last()?.time_s;
    let (bounce, outgoing) = if plan.one_arc {
        (None, Track::default())
    } else {
        let track = render_arc(flight.outgoing.exposures(), &camera, augment, plan.fps, rng);
        if !track.supported(4, 0.07) {
            return None;
        }
        let first_post = track.detections.first()?.time_s;
        if first_post - contact.time_s as f32 > 0.15 || contact.time_s as f32 - last_pre > 0.15 {
            return None;
        }
        let half_interval_s = 0.5 * (first_post - last_pre);
        let mark = BounceMark {
            time_s: last_pre + half_interval_s,
            sigma_s: half_interval_s / 2.0,
            half_interval_s: Some(half_interval_s),
        };
        (Some(mark), track)
    };
    Some(Rendered {
        input: ShotInput {
            duration_s: last_pre,
            camera,
            detections: incoming.detections,
            bounce,
            outgoing_detections: outgoing.detections,
            pre_contact: None,
            score_frames: Vec::new(),
        },
        incoming_clean: incoming.clean,
        outgoing_clean: outgoing.clean,
        gaps: incoming.gaps + outgoing.gaps,
    })
}

#[derive(Serialize)]
struct Observation<'a> {
    id: &'a str,
    fps: u32,
    oblique: bool,
    input: &'a ShotInput,
}

#[derive(Serialize)]
struct Reference<'a> {
    id: &'a str,
    source_shot_id: Option<&'a str>,
    stroke: Option<&'a str>,
    parameters: &'a Parameters,
    spin_rad_s: [f64; 2],
    launch_spin_rad_s: Vector3,
    bounce_time_s: f64,
    impact_m: Vector3,
    before_velocity_m_s: Vector3,
    after_velocity_m_s: Vector3,
    before_spin_rad_s: Vector3,
    after_spin_rad_s: Vector3,
    ends_at_second_bounce: bool,
    incoming: Trajectory,
    outgoing: Trajectory,
    incoming_clean: &'a [bool],
    outgoing_clean: &'a [bool],
    gap_detections: usize,
}

#[derive(Default, Serialize)]
struct Counts {
    flights: usize,
    amateur: usize,
    at_30_fps: usize,
    one_arc: usize,
    oblique: usize,
    with_gaps: usize,
    with_wrong_tracks: usize,
    ends_at_second_bounce: usize,
    ad_seeds: usize,
    represented_ad_seeds: usize,
    rejected_simulations: usize,
}

fn write_line(writer: &mut impl Write, record: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *writer, record)?;
    writer.write_all(b"\n")?;
    Ok(())
}

fn schedule(n: usize, fraction: usize, rng: &mut impl Rng) -> Vec<bool> {
    let mut order: Vec<_> = (0..n).map(|i| i < n / fraction).collect();
    order.shuffle(rng);
    order
}

fn generate_split(
    args: &GenerateArgs,
    split: &str,
    n: usize,
    mut seeds: Vec<&ShotRecord>,
    augment: &Augment,
    rng: &mut impl Rng,
) -> Result<Counts> {
    let mut observed = BufWriter::with_capacity(
        1 << 20,
        File::create(args.output.join(format!("{split}-observations.jsonl")))?,
    );
    let mut reference = BufWriter::with_capacity(
        1 << 20,
        File::create(args.output.join(format!("{split}-reference.jsonl")))?,
    );
    let mut counts = Counts {
        ad_seeds: seeds.len(),
        ..Counts::default()
    };
    let mut represented = HashSet::new();
    seeds.shuffle(rng);
    let mut ad = seeds.into_iter().cycle();
    let fps_30 = schedule(n, 4, rng);
    let one_arc = schedule(n, 4, rng);
    let amateur = schedule(n, 5, rng);
    let oblique = schedule(n, 2, rng);
    for i in 0..n {
        let plan = RenderPlan {
            fps: if fps_30[i] { 30 } else { 60 },
            one_arc: one_arc[i],
            oblique: oblique[i],
        };
        let id = format!("real-physics/{}/{split}/{i:05}", args.seed);
        let mut accepted = None;
        for _ in 0..128 {
            let source = if amateur[i] { None } else { ad.next() };
            let clock = CaptureClock {
                fps: plan.fps,
                phase_s: rng.random_range(0.001..1.0) / f64::from(plan.fps),
            };
            if let Some(flight) = simulate(source, clock, rng)
                && let Some(view) = (0..8).find_map(|_| render(&flight, plan, augment, rng))
            {
                accepted = Some((source, flight, view));
                break;
            }
            counts.rejected_simulations += 1;
        }
        let (source, flight, view) = accepted.with_context(|| format!("could not render {id}"))?;
        view.input
            .validate()
            .with_context(|| format!("generated input {id}"))?;
        let source_shot_id = source.map(|shot| shot.id.as_str());
        let before = flight.incoming.end();
        let after = flight.outgoing.points[0].state;
        write_line(
            &mut observed,
            &Observation {
                id: &id,
                fps: plan.fps,
                oblique: plan.oblique,
                input: &view.input,
            },
        )?;
        write_line(
            &mut reference,
            &Reference {
                id: &id,
                source_shot_id,
                stroke: source.map_or(Some("groundstroke"), |shot| shot.stroke.as_deref()),
                parameters: &flight.parameters,
                spin_rad_s: flight.spin_rad_s,
                launch_spin_rad_s: flight.incoming.points[0].state.spin_rad_s,
                bounce_time_s: before.time_s,
                impact_m: before.state.position_m,
                before_velocity_m_s: before.state.velocity_m_s,
                after_velocity_m_s: after.velocity_m_s,
                before_spin_rad_s: before.state.spin_rad_s,
                after_spin_rad_s: after.spin_rad_s,
                ends_at_second_bounce: flight.outgoing.ends_at_contact,
                incoming: flight.incoming.trajectory(),
                outgoing: flight.outgoing.trajectory(),
                incoming_clean: &view.incoming_clean,
                outgoing_clean: &view.outgoing_clean,
                gap_detections: view.gaps,
            },
        )?;
        represented.extend(source_shot_id);
        counts.flights += 1;
        counts.amateur += usize::from(amateur[i]);
        counts.at_30_fps += usize::from(fps_30[i]);
        counts.one_arc += usize::from(plan.one_arc);
        counts.oblique += usize::from(plan.oblique);
        counts.with_gaps += usize::from(view.gaps > 0);
        counts.with_wrong_tracks += usize::from(
            view.incoming_clean
                .iter()
                .chain(&view.outgoing_clean)
                .any(|&clean| !clean),
        );
        counts.ends_at_second_bounce += usize::from(flight.outgoing.ends_at_contact);
    }
    observed.flush()?;
    reference.flush()?;
    counts.represented_ad_seeds = represented.len();
    Ok(counts)
}

pub fn generate(args: GenerateArgs) -> Result<()> {
    let start = Instant::now();
    ensure!(
        args.flights >= 12,
        "generate at least 12 flights for all three splits"
    );
    let records = read_data(&args.ad_shots)?;
    let seeds = |split| {
        records
            .iter()
            .filter(|shot| shot.split == split && shot.flight().is_some())
            .collect::<Vec<_>>()
    };
    let [train, validation, test] = [Split::Train, Split::Validation, Split::Test].map(seeds);
    ensure!(
        !train.is_empty() && !validation.is_empty() && !test.is_empty(),
        "the AD export needs supervised launch seeds in every split"
    );
    let total = train.len() + validation.len() + test.len();
    let n_validation =
        ((args.flights as f64 * validation.len() as f64 / total as f64).round() as usize).max(1);
    let n_test = ((args.flights as f64 * test.len() as f64 / total as f64).round() as usize).max(1);
    ensure!(
        n_validation + n_test < args.flights,
        "choose more flights for the AD split proportions"
    );
    let n_train = args.flights - n_validation - n_test;
    let augment = Augment::load()?;
    fs::create_dir(&args.output)
        .with_context(|| format!("create new output directory {}", args.output.display()))?;
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let train_counts = generate_split(&args, "train", n_train, train, &augment, &mut rng)?;
    let validation_counts = generate_split(
        &args,
        "validation",
        n_validation,
        validation,
        &augment,
        &mut rng,
    )?;
    let test_counts = generate_split(&args, "test", n_test, test, &augment, &mut rng)?;
    let report = json!({
        "format_version": 1,
        "ad_shots": args.ad_shots,
        "seed": args.seed,
        "flights": args.flights,
        "generation_seconds": start.elapsed().as_secs_f64(),
        "splits": { "train": train_counts, "validation": validation_counts, "test": test_counts },
    });
    let report_json = serde_json::to_string_pretty(&report)?;
    fs::write(args.output.join("report.json"), format!("{report_json}\n"))?;
    println!("{report_json}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn net_crossings_require_clearance_or_passage_outside_the_posts() {
        let crossing = |y, z| Arc {
            points: [10.0, 13.0]
                .into_iter()
                .enumerate()
                .map(|(i, x)| Point {
                    time_s: i as f64 / 6.0,
                    state: FlightState {
                        position_m: [x, y, z],
                        velocity_m_s: [18.0, 0.0, 0.0],
                        spin_rad_s: [0.0; 3],
                    },
                })
                .collect(),
            ends_at_contact: false,
        };
        assert!(crossing(5.485, 0.94).intersects_net());
        assert!(!crossing(5.485, 0.96).intersects_net());
        assert!(crossing(0.0, 0.96).intersects_net());
        assert!(!crossing(-1.1, 0.60).intersects_net());
    }

    #[test]
    fn subframe_bounce_preserves_the_capture_clock_and_shares_contact() {
        let aero = AeroParams::default();
        for fps in [30, 60] {
            let clock = CaptureClock {
                fps,
                phase_s: 0.004,
            };
            let launch = Point {
                time_s: 0.0,
                state: FlightState {
                    position_m: [3.0, 4.0, 1.5],
                    velocity_m_s: [20.0, 1.0, 2.0],
                    spin_rad_s: [0.0, 205.0, 12.0],
                },
            };
            let incoming = trace_arc(aero, launch, MAX_INCOMING_S, clock, 0);
            let contact = incoming.end();
            assert!(incoming.ends_at_contact && contact.state.velocity_m_s[2] < 0.0);
            assert_eq!(contact.state.position_m[2], BALL_RADIUS_M);
            let rebound = Point {
                time_s: contact.time_s,
                state: BounceParams::default().bounce(contact.state),
            };
            let outgoing = trace_arc(
                aero,
                rebound,
                contact.time_s + MAX_REBOUND_S,
                clock,
                incoming.exposures().len(),
            );
            assert_eq!(
                outgoing.points[0].state.position_m,
                contact.state.position_m
            );
            assert!(outgoing.points[0].state.velocity_m_s[2] > 0.0);
            let pre = incoming.exposures().last().unwrap().time_s;
            let post = outgoing.exposures().first().unwrap().time_s;
            assert!(pre < contact.time_s && contact.time_s < post);
            assert!((post - pre - 1.0 / f64::from(fps)).abs() < 1e-12);
            assert!(outgoing.end().time_s <= contact.time_s + MAX_REBOUND_S);
            if outgoing.ends_at_contact {
                assert_eq!(outgoing.end().state.position_m[2], BALL_RADIUS_M);
            } else {
                assert_eq!(outgoing.end().time_s, contact.time_s + MAX_REBOUND_S);
            }
        }
    }
}
