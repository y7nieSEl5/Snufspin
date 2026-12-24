//! Render synthetic two-arc observations and disjoint geometry labels on sc4.

mod shooting;
use shooting::{Outcome, Target};

use anyhow::{Context, Result, ensure};
use clap::Args;
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::json;
use snufspin_shot::physics::{AeroParams, BALL_RADIUS_M, BounceParams, FlightState, Vector3};
use std::{
    collections::{BTreeMap, HashSet},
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
const SERVICE_LINE_FROM_NET_M: f64 = 6.40;
const SINGLES_WIDTH_M: f64 = 8.23;
const MIN_TOPSPIN_RPM: f64 = -2000.0;
const MAX_TOPSPIN_RPM: f64 = 3000.0;
const MAX_SIDESPIN_RPM: f64 = 3000.0;
const MPH_TO_M_S: f64 = 0.44704;
pub(crate) const MAX_GROUNDSTROKE_M_S: f64 = 80.0 * MPH_TO_M_S;
pub(crate) const MAX_SERVE_M_S: f64 = 130.0 * MPH_TO_M_S;
const FORMAT_VERSION: u32 = 5;
const FOCAL_PX: std::ops::RangeInclusive<f32> = 850.0..=2000.0;

#[derive(Args)]
#[command(allow_missing_positional = true)]
pub struct GenerateArgs {
    /// Optional frozen AD export. Omit it to generate every launch from scratch.
    ad_shots: Option<PathBuf>,
    /// New directory for observation, reference and summary files.
    output: PathBuf,
    #[arg(long, default_value_t = 150000)]
    flights: usize,
    #[arg(long, default_value_t = 731)]
    seed: u64,
    /// Use the export only to match split sizes. Generate all launches procedurally.
    #[arg(long)]
    procedural_only: bool,
    /// Match validation and test counts for a controlled replay without an export.
    #[arg(long, num_args = 2, value_names = ["VALIDATION", "TEST"], conflicts_with = "ad_shots")]
    holdout_counts: Option<Vec<usize>>,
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
        // A video exposure and a sub-frame contact can round to the same
        // f32 time. Preserve both boundary states and only distinct interior
        // times. The observation clock and the original f64 path stay intact.
        let start = self.points[0].time_s as f32;
        let end = self.end().time_s as f32;
        let n = self.points.len();
        let mut path = Trajectory {
            times_s: Vec::with_capacity(n),
            positions_m: Vec::with_capacity(n),
            velocity_m_s: Vec::with_capacity(n),
        };
        for (i, point) in self.points.iter().enumerate() {
            let t = point.time_s as f32;
            if i > 0 && i + 1 < n && (t <= start || t >= end) {
                continue;
            }
            path.times_s.push(t);
            path.positions_m
                .push(point.state.position_m.map(|v| v as f32));
            path.velocity_m_s
                .push(point.state.velocity_m_s.map(|v| v as f32));
        }
        path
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

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
enum LaunchProfile {
    Ad,
    RecreationalGroundstroke,
    CompetitiveGroundstroke,
    RecreationalServe,
    CompetitiveFlatServe,
    CompetitiveSliceServe,
    CompetitiveKickServe,
    Lob,
    Volley,
    HalfVolley,
    Smash,
    DropShot,
    Feed,
}

impl LaunchProfile {
    fn is_serve(self) -> bool {
        self.stroke() == "serve"
    }

    fn stroke(self) -> &'static str {
        match self {
            Self::Ad => unreachable!("AD stroke labels come from the source"),
            Self::RecreationalGroundstroke | Self::CompetitiveGroundstroke => "groundstroke",
            Self::Lob => "lob",
            Self::Volley | Self::HalfVolley => "volley",
            Self::Smash => "smash",
            Self::DropShot | Self::Feed => "short",
            Self::RecreationalServe
            | Self::CompetitiveFlatServe
            | Self::CompetitiveSliceServe
            | Self::CompetitiveKickServe => "serve",
        }
    }

    fn spin_rad_s(self, rng: &mut impl Rng) -> [f64; 2] {
        let (top, side) = match self {
            Self::Lob => (-650.0..=2000.0, -700.0..=700.0),
            Self::Volley => (-1500.0..=400.0, -950.0..=950.0),
            Self::HalfVolley => (-850.0..=950.0, -700.0..=700.0),
            Self::Smash => (-450.0..=1450.0, -1350.0..=1350.0),
            Self::DropShot => (MIN_TOPSPIN_RPM..=0.0, -1200.0..=1200.0),
            Self::Feed => (-550.0..=750.0, -500.0..=500.0),
            Self::Ad if rng.random_bool(0.25) => (
                MIN_TOPSPIN_RPM..=MAX_TOPSPIN_RPM,
                -MAX_SIDESPIN_RPM..=MAX_SIDESPIN_RPM,
            ),
            Self::Ad => (-1500.0..=2200.0, -850.0..=850.0),
            Self::RecreationalGroundstroke => (-800.0..=1100.0, -500.0..=500.0),
            Self::CompetitiveGroundstroke => (MIN_TOPSPIN_RPM..=MAX_TOPSPIN_RPM, -1500.0..=1500.0),
            Self::RecreationalServe => (-450.0..=850.0, -800.0..=800.0),
            Self::CompetitiveFlatServe => (-250.0..=1000.0, -700.0..=700.0),
            Self::CompetitiveSliceServe => (100.0..=1200.0, 1100.0..=MAX_SIDESPIN_RPM),
            Self::CompetitiveKickServe => (1500.0..=MAX_TOPSPIN_RPM, 700.0..=MAX_SIDESPIN_RPM),
        };
        let top_rpm = rng.random_range(top);
        let signed_side = if matches!(
            self,
            Self::CompetitiveSliceServe | Self::CompetitiveKickServe
        ) && rng.random_bool(0.5)
        {
            -1.0
        } else {
            1.0
        };
        let side_rpm = signed_side * rng.random_range(side);
        [top_rpm, side_rpm].map(|rpm| rpm * std::f64::consts::TAU / 60.0)
    }
}

fn serve_landed_in_box(launch: Vector3, landing: Vector3) -> bool {
    let from_near_end = launch[0] < COURT_LENGTH_M / 2.0;
    let depth = if from_near_end {
        landing[0]
    } else {
        COURT_LENGTH_M - landing[0]
    } - COURT_LENGTH_M / 2.0;
    let lateral = landing[1] - COURT_WIDTH_M / 2.0;
    let launch_side = launch[1] - COURT_WIDTH_M / 2.0;
    (0.0..=SERVICE_LINE_FROM_NET_M).contains(&depth)
        && lateral.abs() <= SINGLES_WIDTH_M / 2.0
        && lateral * launch_side <= 0.0
}

fn world_spin(velocity: Vector3, [top, side]: [f64; 2]) -> Vector3 {
    let [vx, vy, _] = velocity;
    let speed = vx.hypot(vy);
    [-vy / speed * top, vx / speed * top, side]
}

struct Simulated {
    target: Option<Target>,
    incoming: Arc,
    outgoing: Arc,
    spin_rad_s: [f64; 2],
    parameters: Parameters,
}

fn simulate(
    source: Option<&ShotRecord>,
    profile: LaunchProfile,
    miss: bool,
    clock: CaptureClock,
    rng: &mut impl Rng,
) -> Option<Simulated> {
    let parameters = Parameters::sample(rng);
    let aero = AeroParams {
        cd0: parameters.cd0,
        spin_decay_per_s: parameters.spin_decay_per_s,
    };
    let spin_rad_s = profile.spin_rad_s(rng);
    let (position_m, velocity_m_s, target) = if let Some(source) = source {
        let path = source.flight()?;
        (
            path.positions_m[0].map(f64::from),
            path.velocity_m_s[0].map(f64::from),
            None,
        )
    } else {
        let shot = shooting::sample(profile, miss, spin_rad_s, aero, rng)?;
        (shot.position, shot.velocity, Some(shot.target))
    };
    let [vx, vy, _] = velocity_m_s;
    if position_m[2] <= BALL_RADIUS_M || vx.hypot(vy) < 1e-4 {
        return None;
    }
    let launch = Point {
        time_s: 0.0,
        state: FlightState {
            position_m,
            velocity_m_s,
            spin_rad_s: world_spin(velocity_m_s, spin_rad_s),
        },
    };
    let incoming = trace_arc(aero, launch, MAX_INCOMING_S, clock, 0);
    let contact = incoming.end();
    if !incoming.ends_at_contact
        || contact.time_s < 0.12
        || contact.state.velocity_m_s[2] >= 0.0
        || incoming.intersects_net()
        || target
            .is_some_and(|t| !t.reached(profile.is_serve(), position_m, contact.state.position_m))
        || (profile == LaunchProfile::Smash && velocity_m_s[2] > 2.0)
        || (matches!(profile, LaunchProfile::Volley | LaunchProfile::HalfVolley)
            && contact.time_s > 1.15)
        || (profile == LaunchProfile::Lob
            && !incoming.points.iter().any(|p| p.state.position_m[2] >= 4.0))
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
        target,
        incoming,
        outgoing,
        spin_rad_s,
        parameters,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mount {
    Baseline,
    Oblique,
    Sideline,
}

fn sample_camera(mount: Mount, landing_x: f64, rng: &mut impl Rng) -> Camera {
    if mount == Mount::Sideline {
        let x = COURT_LENGTH_M as f32 / 2. + rng.random_range(-2.5..=2.5);
        let offset = rng.random_range(1.0..=5.0);
        let y = if rng.random_bool(0.5) {
            -offset
        } else {
            COURT_WIDTH_M as f32 + offset
        };
        let z = if rng.random_bool(0.60) {
            rng.random_range(1.2..=2.1)
        } else {
            rng.random_range(2.1..=4.8)
        };
        let camera = look_at(
            [x, y, z],
            [
                rng.random_range(0.8..=5.5),
                rng.random_range(4.1..=6.9),
                rng.random_range(0.2..=1.6),
            ],
            rng.random_range(FOCAL_PX),
        );
        return if landing_x > COURT_LENGTH_M / 2. {
            camera.half_turn()
        } else {
            camera
        };
    }
    let y = if mount == Mount::Oblique {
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
        rng.random_range(FOCAL_PX),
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
    mount: Mount,
    occluded: bool,
}

// Count the inter-frame interval already present at impact. Randomize the
// asymmetry so the true turn cannot be inferred from the gap midpoint.
fn contact_dropouts(fps: u32, rng: &mut impl Rng) -> (usize, usize) {
    let intervals = rng.random_range((80 * fps).div_ceil(1000)..=200 * fps / 1000);
    let missing = intervals as usize - 1;
    let before = rng.random_range(0..=missing);
    (before, missing - before)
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
    let contact = flight.incoming.end();
    let camera = sample_camera(plan.mount, contact.state.position_m[0], rng);
    let mut incoming_frames = flight.incoming.exposures();
    let mut outgoing_frames = flight.outgoing.exposures();
    let mut removed = 0;
    if plan.one_arc {
        let cutoff = contact.time_s * rng.random_range(0.82..=0.98);
        incoming_frames =
            &incoming_frames[..incoming_frames.partition_point(|frame| frame.time_s <= cutoff)];
    } else {
        camera.project(contact.state.position_m.map(|x| x as f32))?;
        if plan.occluded {
            let (pre, post) = contact_dropouts(plan.fps, rng);
            incoming_frames = &incoming_frames[..incoming_frames.len().checked_sub(pre)?];
            outgoing_frames = outgoing_frames.get(post..)?;
            removed = pre + post;
        }
    }
    if incoming_frames.len() < 6 || (!plan.one_arc && outgoing_frames.len() < 4) {
        return None;
    }
    let incoming = render_arc(incoming_frames, &camera, augment, plan.fps, rng);
    if !incoming.supported(6, 0.12) {
        return None;
    }
    let last_pre = incoming.detections.last()?.time_s;
    let (bounce, outgoing) = if plan.one_arc {
        (None, Track::default())
    } else {
        let track = render_arc(outgoing_frames, &camera, augment, plan.fps, rng);
        if !track.supported(4, 0.07) {
            return None;
        }
        let first_post = track.detections.first()?.time_s;
        if first_post - last_pre > 0.200_001 {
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
        gaps: incoming.gaps + outgoing.gaps + removed,
    })
}

#[derive(Serialize)]
struct Observation<'a> {
    id: &'a str,
    fps: u32,
    oblique: bool,
    mount: Mount,
    input: &'a ShotInput,
}

#[derive(Serialize)]
struct Reference<'a> {
    id: &'a str,
    source_shot_id: Option<&'a str>,
    launch_profile: LaunchProfile,
    target: Option<Target>,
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
    contact_occluded: bool,
}

#[derive(Default, Serialize)]
struct Counts {
    flights: usize,
    launch_profiles: BTreeMap<LaunchProfile, usize>,
    mounts: BTreeMap<Mount, usize>,
    long: usize,
    wide: usize,
    at_30_fps: usize,
    one_arc: usize,
    oblique: usize,
    with_gaps: usize,
    contact_occluded: usize,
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

fn launch_schedule(n: usize, procedural_only: bool, rng: &mut impl Rng) -> Vec<LaunchProfile> {
    use LaunchProfile::*;
    let procedural = if procedural_only { n } else { n / 5 };
    // Assign counts before rendering so difficult combinations keep their share.
    let mut counts = vec![(Ad, n - procedural)];
    for (profile, percent) in [
        (CompetitiveGroundstroke, 20),
        (RecreationalServe, 10),
        (CompetitiveFlatServe, 6),
        (CompetitiveSliceServe, 6),
        (CompetitiveKickServe, 6),
        (Lob, 6),
        (Volley, 5),
        (HalfVolley, 3),
        (Smash, 4),
        (DropShot, 4),
        (Feed, 4),
    ] {
        counts.push((profile, procedural * percent / 100));
    }
    counts.push((
        RecreationalGroundstroke,
        n - counts.iter().map(|p| p.1).sum::<usize>(),
    ));
    let mut profiles: Vec<_> = counts
        .into_iter()
        .flat_map(|(profile, count)| std::iter::repeat_n(profile, count))
        .collect();
    profiles.shuffle(rng);
    profiles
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
    if args.procedural_only {
        seeds.clear();
    }
    let mut counts = Counts {
        ad_seeds: seeds.len(),
        ..Counts::default()
    };
    let mut represented = HashSet::new();
    seeds.shuffle(rng);
    let mut ad = seeds.into_iter().cycle();
    let fps_30 = schedule(n, 4, rng);
    let one_arc = schedule(n, 4, rng);
    let profiles = launch_schedule(n, args.procedural_only, rng);
    let mut mounts: Vec<_> = [Mount::Baseline, Mount::Oblique, Mount::Sideline]
        .into_iter()
        .cycle()
        .take(n)
        .collect();
    mounts.shuffle(rng);
    let procedural = profiles.iter().filter(|&&p| p != LaunchProfile::Ad).count();
    let mut misses: Vec<_> = (0..procedural).map(|i| i < procedural * 18 / 100).collect();
    misses.shuffle(rng);
    let mut occlusions =
        schedule(one_arc.iter().filter(|&&single| !single).count(), 4, rng).into_iter();
    for (i, profile) in profiles.into_iter().enumerate() {
        let plan = RenderPlan {
            fps: if fps_30[i] { 30 } else { 60 },
            one_arc: one_arc[i],
            mount: mounts[i],
            occluded: !one_arc[i] && occlusions.next().unwrap(),
        };
        let variant = if args.procedural_only {
            "-procedural"
        } else {
            ""
        };
        let id = format!(
            "real-physics-v{FORMAT_VERSION}{variant}/{}/{split}/{i:05}",
            args.seed
        );
        let mut accepted = None;
        let miss = profile != LaunchProfile::Ad && misses.pop().unwrap();
        for _ in 0..512 {
            let source = if profile == LaunchProfile::Ad {
                ad.next()
            } else {
                None
            };
            let clock = CaptureClock {
                fps: plan.fps,
                phase_s: rng.random_range(0.001..1.0) / f64::from(plan.fps),
            };
            if let Some(flight) = simulate(source, profile, miss, clock, rng)
                && let Some(view) = (0..8).find_map(|_| render(&flight, plan, augment, rng))
            {
                accepted = Some((source, flight, view));
                break;
            }
            counts.rejected_simulations += 1;
        }
        let (source, flight, view) = accepted.with_context(|| {
            format!(
                "could not render {id} {profile:?} {:?} {}fps miss={miss} single={} gap={}",
                plan.mount, plan.fps, plan.one_arc, plan.occluded
            )
        })?;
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
                oblique: plan.mount == Mount::Oblique,
                mount: plan.mount,
                input: &view.input,
            },
        )?;
        write_line(
            &mut reference,
            &Reference {
                id: &id,
                source_shot_id,
                launch_profile: profile,
                target: flight.target,
                stroke: source
                    .map_or_else(|| Some(profile.stroke()), |shot| shot.stroke.as_deref()),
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
                contact_occluded: plan.occluded,
            },
        )?;
        represented.extend(source_shot_id);
        counts.flights += 1;
        *counts.launch_profiles.entry(profile).or_default() += 1;
        counts.at_30_fps += usize::from(fps_30[i]);
        counts.one_arc += usize::from(plan.one_arc);
        counts.oblique += usize::from(plan.mount == Mount::Oblique);
        *counts.mounts.entry(plan.mount).or_default() += 1;
        if let Some(target) = flight.target {
            counts.long += usize::from(target.outcome == Outcome::Long);
            counts.wide += usize::from(target.outcome == Outcome::Wide);
        }
        counts.with_gaps += usize::from(view.gaps > 0);
        counts.contact_occluded += usize::from(plan.occluded);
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

pub fn generate(mut args: GenerateArgs) -> Result<()> {
    let start = Instant::now();
    ensure!(
        args.flights >= 12,
        "generate at least 12 flights for all three splits"
    );
    args.procedural_only |= args.ad_shots.is_none();
    let records = match &args.ad_shots {
        Some(path) => read_data(path)?,
        None => Vec::new(),
    };
    let seeds = |split| {
        records
            .iter()
            .filter(|shot| {
                shot.split == split
                    && shot.flight().is_some_and(|flight| {
                        let ceiling = match shot.stroke.as_deref() {
                            Some("groundstroke") => MAX_GROUNDSTROKE_M_S,
                            Some("serve") => MAX_SERVE_M_S,
                            _ => f64::INFINITY,
                        };
                        flight.velocity_m_s[0]
                            .iter()
                            .map(|v| f64::from(*v).powi(2))
                            .sum::<f64>()
                            <= ceiling.powi(2)
                    })
            })
            .collect::<Vec<_>>()
    };
    let [train, validation, test] = [Split::Train, Split::Validation, Split::Test].map(seeds);
    let (n_validation, n_test) = if args.ad_shots.is_some() {
        ensure!(
            !train.is_empty() && !validation.is_empty() && !test.is_empty(),
            "the AD export needs supervised launch seeds in every split"
        );
        let total = train.len() + validation.len() + test.len();
        let count = |n| ((args.flights as f64 * n as f64 / total as f64).round() as usize).max(1);
        (count(validation.len()), count(test.len()))
    } else if let Some(counts) = &args.holdout_counts {
        (counts[0], counts[1])
    } else {
        let count = (args.flights as f64 * 0.15).round() as usize;
        (count, count)
    };
    ensure!(
        n_validation > 0 && n_test > 0 && n_validation.saturating_add(n_test) < args.flights,
        "each split needs at least one flight"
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
        "format_version": FORMAT_VERSION,
        "ad_shots": args.ad_shots,
        "procedural_only": args.procedural_only,
        "seed": args.seed,
        "flights": args.flights,
        "focal_px": [FOCAL_PX.start(), FOCAL_PX.end()],
        "contact_gap_ms": [80, 200],
        "target_tolerance_m": shooting::TOLERANCE_M,
        "procedural_miss_fraction": 0.18,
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
    fn rounded_exposures_do_not_create_zero_length_interpolation_intervals() {
        let point = |time_s, z| Point {
            time_s,
            state: FlightState {
                position_m: [1., 2., z],
                velocity_m_s: [0.; 3],
                spin_rad_s: [0.; 3],
            },
        };
        let arc = Arc {
            points: vec![
                point(0.5, 0.033),
                point(0.500000001, 0.034),
                point(0.7, 1.),
                point(0.93139404, 0.034),
                point(0.931394064538395, 0.033),
            ],
            ends_at_contact: true,
        };
        let path = arc.trajectory();
        assert_eq!(path.times_s, [0.5, 0.7, 0.93139404]);
        for t in [0.5, 0.93139404] {
            assert!((path.sample(t).0[2] - 0.033).abs() < 1e-6);
        }
        assert_eq!(arc.exposures().len(), 3);
    }

    #[test]
    fn every_procedural_profile_clears_the_net_and_reaches_both_outcomes() {
        let mut rng = ChaCha8Rng::seed_from_u64(731);
        let profiles: HashSet<_> = launch_schedule(100, true, &mut rng)
            .into_iter()
            .map(|profile| profile.stroke())
            .collect();
        assert_eq!(
            profiles,
            HashSet::from(["groundstroke", "serve", "lob", "short", "smash", "volley"])
        );
        let mut profiles = launch_schedule(100, true, &mut rng);
        profiles.sort();
        profiles.dedup();
        assert_eq!(profiles.len(), 12);
        for profile in profiles {
            for miss in [false, true] {
                for fps in [30, 60] {
                    let clock = CaptureClock {
                        fps,
                        phase_s: 0.005,
                    };
                    let flight = (0..512)
                        .find_map(|_| simulate(None, profile, miss, clock, &mut rng))
                        .unwrap_or_else(|| panic!("{profile:?}, miss {miss}, fps {fps}"));
                    let start = flight.incoming.points[0].state.position_m;
                    let impact = flight.incoming.end().state.position_m;
                    let target = flight.target.unwrap();
                    assert!(!flight.incoming.intersects_net());
                    assert_eq!(target.outcome != Outcome::In, miss);
                    assert!((impact[0] - target.xy_m[0]).hypot(impact[1] - target.xy_m[1]) < 0.02);
                    assert!(
                        (start[0] - COURT_LENGTH_M / 2.) * (impact[0] - COURT_LENGTH_M / 2.) < 0.
                    );
                    if profile.is_serve() {
                        assert_eq!(serve_landed_in_box(start, impact), !miss);
                    }
                }
            }
        }
    }

    #[test]
    fn sideline_aims_into_both_halves_from_both_fences() {
        let mut rng = ChaCha8Rng::seed_from_u64(731);
        for end in [4., 20.] {
            let mut seen = HashSet::new();
            for _ in 0..128 {
                let c = sample_camera(Mount::Sideline, end, &mut rng);
                let [x, y, _] = c.position_m;
                assert_eq!(c.opposite_end(), end > COURT_LENGTH_M / 2.);
                assert!((x - COURT_LENGTH_M as f32 / 2.).abs() <= 2.5);
                assert!(!(0.0..=COURT_WIDTH_M as f32).contains(&y));
                seen.insert((x > COURT_LENGTH_M as f32 / 2., y > 0.));
            }
            assert_eq!(seen.len(), 4);
        }
    }

    #[test]
    fn procedural_control_has_no_ad_launches() {
        let mut rng = ChaCha8Rng::seed_from_u64(731);
        for (only, expected) in [(false, 80), (true, 0)] {
            let profiles = launch_schedule(100, only, &mut rng);
            assert_eq!(profiles.len(), 100);
            assert_eq!(
                profiles.iter().filter(|&&p| p == LaunchProfile::Ad).count(),
                expected
            );
        }
    }

    #[test]
    fn dropout_brackets_contact_at_both_cadences() {
        let mut rng = ChaCha8Rng::seed_from_u64(731);
        for fps in [30, 60] {
            let mut sides = [false; 2];
            for _ in 0..200 {
                let (before, after) = contact_dropouts(fps, &mut rng);
                let gap = (before + after + 1) as f64 / fps as f64;
                assert!((0.08..=0.20).contains(&gap));
                sides[0] |= before > after;
                sides[1] |= before < after;
            }
            assert_eq!(sides, [true; 2]);
        }
    }

    #[test]
    fn all_camera_families_cover_wide_and_zoomed_tripods() {
        let mut rng = ChaCha8Rng::seed_from_u64(731);
        for mount in [Mount::Baseline, Mount::Oblique, Mount::Sideline] {
            let mut seen = [false; 2];
            for _ in 0..1000 {
                let cam = sample_camera(mount, 5., &mut rng);
                assert!((1.2..=4.8).contains(&cam.position_m[2]));
                let f = cam.focal_px[0];
                assert!((850.0..=2000.0).contains(&f));
                seen[0] |= f < 900.;
                seen[1] |= f > 1900.;
            }
            assert_eq!(seen, [true; 2]);
        }
    }

    #[test]
    fn spin_sampling_reaches_both_sides_of_the_wider_envelope() {
        let mut rng = ChaCha8Rng::seed_from_u64(731);
        let mut ad_top = [f64::INFINITY, f64::NEG_INFINITY];
        let mut slice_side = ad_top;
        for _ in 0..3000 {
            let [ad_top_spin, _] = LaunchProfile::Ad.spin_rad_s(&mut rng);
            let [kick_top, _] = LaunchProfile::CompetitiveKickServe.spin_rad_s(&mut rng);
            let [_, slice_side_spin] = LaunchProfile::CompetitiveSliceServe.spin_rad_s(&mut rng);
            let to_rpm = 60.0 / std::f64::consts::TAU;
            let top = ad_top_spin * to_rpm;
            let side = slice_side_spin * to_rpm;
            assert!((-2000.0..=3000.0).contains(&top));
            assert!((1500.0..=3000.0).contains(&(kick_top * to_rpm)));
            assert!((1100.0..=3000.0).contains(&side.abs()));
            ad_top = [ad_top[0].min(top), ad_top[1].max(top)];
            slice_side = [slice_side[0].min(side), slice_side[1].max(side)];
        }
        assert!(ad_top[0] < -1950.0 && ad_top[1] > 2950.0);
        assert!(slice_side[0] < -2950.0 && slice_side[1] > 2950.0);
    }

    #[test]
    fn serve_targets_use_the_diagonal_box_at_both_ends() {
        let launch = [-0.3, 3.0, 2.5];
        let valid = [16.0, 7.0, BALL_RADIUS_M];
        assert!(serve_landed_in_box(launch, valid));
        assert!(!serve_landed_in_box(launch, [16.0, 3.0, BALL_RADIUS_M]));
        assert!(!serve_landed_in_box(launch, [18.5, 7.0, BALL_RADIUS_M]));
        assert!(!serve_landed_in_box(launch, [16.0, 10.0, BALL_RADIUS_M]));
        let turn = |[x, y, z]: Vector3| [COURT_LENGTH_M - x, COURT_WIDTH_M - y, z];
        assert!(serve_landed_in_box(turn(launch), turn(valid)));
    }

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
