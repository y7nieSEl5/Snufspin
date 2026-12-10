use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    hash::{DefaultHasher, Hash, Hasher},
    io::{BufRead, BufReader},
    path::Path,
};

use crate::{
    geometry::{
        Camera, Vec3, add, camera_pair, dot, mirror_direction, mirror_point, oblique_camera_pair,
        scale, sub,
    },
    motion::{NODES, STEPS, speed_from_nodes},
};

pub const STROKES: [&str; 7] = [
    "groundstroke",
    "lob",
    "serve",
    "short",
    "smash",
    "toss",
    "volley",
];
pub const CONTEXT_WIDTH: usize = 12;
pub const TIME_WIDTH: usize = 17;
const FPS: f32 = 60_000.0 / 1001.0;
pub const REBOUND_WINDOW_S: f32 = 0.150;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct BounceMark {
    pub time_s: f32,
    pub sigma_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_interval_s: Option<f32>,
}

impl BounceMark {
    pub fn interval(self) -> (f64, f64) {
        let time = f64::from(self.time_s);
        let half = f64::from(self.half_interval_s.unwrap_or(2. * self.sigma_s));
        (time - half, time + half)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Validation,
    Test,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Corruption {
    Clean,
    Gaps,
    Wrong,
    GapsWrong,
    Mixed,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Detection {
    pub time_s: f32,
    pub pixel: [f32; 2],
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct PreContact {
    #[serde(default)]
    pub detections: Vec<Detection>,
    pub preceding_bounce: Option<bool>,
    pub toss: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ScoreFrame {
    pub frame: usize,
    pub time_s: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ShotInput {
    pub duration_s: f32,
    pub camera: Camera,
    pub detections: Vec<Detection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounce: Option<BounceMark>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outgoing_detections: Vec<Detection>,
    pub pre_contact: Option<PreContact>,
    #[serde(default)]
    pub score_frames: Vec<ScoreFrame>,
}

impl ShotInput {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.detections.is_empty(), "shot has no detections");
        self.validate_observations()
    }

    pub fn validate_observations(&self) -> Result<()> {
        self.camera.validate()?;
        ensure!(
            self.duration_s.is_finite() && self.duration_s > 0.0,
            "invalid shot duration"
        );
        let good = |d: &Detection| d.time_s.is_finite() && self.camera.contains(d.pixel);
        ensure!(
            self.detections
                .iter()
                .all(|d| good(d) && (0.0..=self.duration_s).contains(&d.time_s))
                && self
                    .detections
                    .windows(2)
                    .all(|w| w[0].time_s < w[1].time_s),
            "detections must be ordered, within the shot and inside the supplied camera image"
        );
        if let Some(context) = &self.pre_contact {
            ensure!(
                context.detections.iter().all(|d| good(d) && d.time_s < 0.0)
                    && context
                        .detections
                        .windows(2)
                        .all(|w| w[0].time_s < w[1].time_s),
                "pre-contact detections must use ordered negative timestamps and valid pixels"
            );
        }
        if let Some(bounce) = self.bounce {
            let (first, _) = bounce.interval();
            ensure!(
                bounce.time_s.is_finite()
                    && bounce.time_s > 0.
                    && bounce.sigma_s.is_finite()
                    && bounce.sigma_s >= 0.
                    && bounce.half_interval_s.is_none_or(|h| h.is_finite()
                        && h >= 0.
                        && (h == 0. || bounce.sigma_s > 0.)),
                "invalid bounce mark or timing uncertainty"
            );
            ensure!(
                self.outgoing_detections.iter().all(|d| good(d)
                    && f64::from(d.time_s) >= first
                    && self
                        .detections
                        .last()
                        .is_none_or(|last| d.time_s > last.time_s))
                    && self
                        .outgoing_detections
                        .windows(2)
                        .all(|w| w[0].time_s < w[1].time_s),
                "outgoing detections must follow the incoming track and use ordered timestamps and valid pixels"
            );
        } else {
            ensure!(
                self.outgoing_detections.is_empty(),
                "outgoing detections require a bounce mark"
            );
        }
        ensure!(
            self.score_frames
                .iter()
                .all(|s| (0.0..=self.duration_s).contains(&s.time_s))
                && self
                    .score_frames
                    .windows(2)
                    .all(|w| w[0].frame < w[1].frame && w[0].time_s < w[1].time_s),
            "score frames must be ordered and inside the shot"
        );
        Ok(())
    }

    pub fn span(&self) -> Option<(f32, f32)> {
        let times = (
            self.detections.first()?.time_s,
            self.detections.last()?.time_s,
        );
        (times.0 < times.1).then_some(times)
    }

    pub fn rebound_range(&self) -> std::ops::Range<usize> {
        self.rebound_range_for(REBOUND_WINDOW_S)
    }

    /// Numerical refiner only: the pretrained encoder retains its 150 ms input window.
    pub fn rebound_range_for(&self, window_s: f32) -> std::ops::Range<usize> {
        let Some(mark) = self.bounce else { return 0..0 };
        let first = self
            .outgoing_detections
            .partition_point(|d| d.time_s <= mark.time_s);
        let end = self
            .outgoing_detections
            .partition_point(|d| d.time_s <= mark.time_s + window_s);
        first..end
    }

    pub fn context(&self, camera: &Camera) -> [f32; CONTEXT_WIDTH] {
        let mut features = [0.; CONTEXT_WIDTH];
        if let Some(pre) = &self.pre_contact {
            if let Some(last) = pre.detections.last() {
                let last_ray = camera.ray(last.pixel);
                features[..3].copy_from_slice(&last_ray);
                features[7] = 1.0;
                let first = &pre.detections[0];
                let span = last.time_s - first.time_s;
                if span > 0.0 {
                    features[3..6].copy_from_slice(&scale(
                        sub(last_ray, camera.ray(first.pixel)),
                        1.0 / span,
                    ));
                    features[6] = span;
                }
            }
            for (i, hint) in [(8, pre.preceding_bounce), (10, pre.toss)] {
                if let Some(value) = hint {
                    features[i] = if value { 1.0 } else { 0.0 };
                    features[i + 1] = 1.0;
                }
            }
        }
        features
    }
}

pub fn time_features(time_s: f32) -> [f32; TIME_WIDTH] {
    std::array::from_fn(|i| {
        if i == 0 {
            time_s
        } else {
            let angle = std::f32::consts::TAU * 0.25 * 2.0_f32.powi(((i - 1) / 2) as i32) * time_s;
            if i % 2 == 1 { angle.sin() } else { angle.cos() }
        }
    })
}

#[derive(Deserialize, Serialize)]
pub struct Trajectory {
    pub times_s: Vec<f32>,
    pub positions_m: Vec<Vec3>,
    pub velocity_m_s: Vec<Vec3>,
}

impl Trajectory {
    pub fn duration(&self) -> f32 {
        *self.times_s.last().expect("validated trajectory")
    }

    fn validate(&self) -> Result<()> {
        let n = self.times_s.len();
        ensure!(
            n >= 2
                && self.positions_m.len() == n
                && self.velocity_m_s.len() == n
                && self.times_s[0] == 0.0
                && self.times_s.iter().all(|t| t.is_finite())
                && self.times_s.windows(2).all(|w| w[0] < w[1])
                && self
                    .positions_m
                    .iter()
                    .chain(&self.velocity_m_s)
                    .flatten()
                    .all(|x| x.is_finite()),
            "invalid metric trajectory"
        );
        Ok(())
    }

    pub fn sample(&self, time: f32) -> (Vec3, Vec3) {
        let after = self
            .times_s
            .partition_point(|t| *t <= time)
            .clamp(1, self.times_s.len() - 1);
        let before = after - 1;
        let weight = (time - self.times_s[before]) / (self.times_s[after] - self.times_s[before]);
        let lerp = |data: &[Vec3]| add(data[before], scale(sub(data[after], data[before]), weight));
        (lerp(&self.positions_m), lerp(&self.velocity_m_s))
    }

    pub fn nodes(&self) -> (Vec<Vec3>, Vec<Vec3>) {
        (0..NODES)
            .map(|i| self.sample(self.duration() * i as f32 / STEPS as f32))
            .unzip()
    }
}

#[derive(Deserialize)]
pub struct ShotRecord {
    pub id: String,
    pub split: Split,
    pub trajectory: Option<Trajectory>,
    pub flight_supervision: Option<bool>,
    pub spin_rad_s: Option<[f32; 2]>,
    pub stroke: Option<String>,
    pub input: Option<ShotInput>,
}

impl ShotRecord {
    pub fn flight(&self) -> Option<&Trajectory> {
        self.flight_supervision
            .unwrap_or(true)
            .then_some(self.trajectory.as_ref())
            .flatten()
    }

    pub fn stroke_index(&self) -> Option<usize> {
        let category = self.stroke.as_deref()?;
        STROKES.iter().position(|s| *s == category)
    }
}

pub fn read_data(path: &Path) -> Result<Vec<ShotRecord>> {
    let mut seen = HashSet::new();
    BufReader::new(File::open(path)?)
        .lines()
        .enumerate()
        .map(|(index, line)| {
            let record: ShotRecord =
                serde_json::from_str(&line?).with_context(|| format!("data line {}", index + 1))?;
            ensure!(
                seen.insert(record.id.clone()),
                "repeated underlying shot {} across examples/splits",
                record.id
            );
            ensure!(
                record.input.is_some() || record.trajectory.is_some(),
                "shot {} has no camera input or trajectory",
                record.id
            );
            ensure!(
                record.stroke.is_none() || record.stroke_index().is_some(),
                "unknown stroke on shot {}",
                record.id
            );
            ensure!(
                record
                    .spin_rad_s
                    .is_none_or(|s| s.into_iter().all(f32::is_finite)),
                "invalid spin label"
            );
            if let Some(trajectory) = &record.trajectory {
                trajectory.validate()?;
            }
            if let Some(input) = &record.input {
                input.validate()?;
                if let Some(trajectory) = record.flight() {
                    ensure!(
                        (input.duration_s - trajectory.duration()).abs() < 1.0e-4,
                        "input and flight duration differ"
                    );
                }
            }
            Ok(record)
        })
        .collect()
}

#[derive(Deserialize)]
struct GapPattern {
    frames: usize,
    missing: Vec<[usize; 2]>,
}

#[derive(Deserialize)]
struct GapAudit {
    mask_templates: HashMap<String, Vec<GapPattern>>,
}

#[derive(Deserialize)]
struct WrongPattern {
    size_px: [f32; 2],
    duration_ms: f32,
    offsets_px: Vec<[f32; 2]>,
    distractor_motion_px: Vec<[f32; 2]>,
}

#[derive(Deserialize)]
struct WrongAudit {
    wrong_tracks: HashMap<String, WrongPattern>,
}

pub struct Augment {
    gaps: Vec<GapPattern>,
    wrong: Vec<WrongPattern>,
}

impl Augment {
    pub fn load() -> Result<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/trajectory");
        let mut gaps: GapAudit =
            serde_json::from_slice(&fs::read(root.join("ad-phone-inputs.json"))?)?;
        let mut wrong: WrongAudit =
            serde_json::from_slice(&fs::read(root.join("ad-camera-stress-inputs.json"))?)?;
        let mut patterns = gaps
            .mask_templates
            .remove("development")
            .context("missing development gap templates")?;
        patterns.extend(
            gaps.mask_templates
                .remove("mar9_stress")
                .context("missing stress gap templates")?,
        );
        Ok(Self {
            gaps: patterns,
            wrong: ["gaps_hand_latch", "gaps_far_latch"]
                .into_iter()
                .map(|key| {
                    wrong
                        .wrong_tracks
                        .remove(key)
                        .with_context(|| format!("missing {key}"))
                })
                .collect::<Result<_>>()?,
        })
    }

    pub(crate) fn gaps(&self, pixels: &mut [Option<Detection>], fps: f32, rng: &mut impl Rng) {
        if pixels.len() < 3 {
            return;
        }
        let pattern = &self.gaps[rng.random_range(0..self.gaps.len())];
        let n = pixels.len();
        for &[first, last] in &pattern.missing {
            let length = (((last + 1 - first) as f32 * fps / FPS).round() as usize).clamp(1, n - 2);
            let start = if first == 0 {
                0
            } else if last + 1 == pattern.frames {
                n - length
            } else {
                let midpoint = (first + last) as f32 / (2 * (pattern.frames - 1)) as f32;
                ((midpoint * (n - 1) as f32 - (length - 1) as f32 / 2.0).round() as usize)
                    .clamp(1, n - length - 1)
            };
            pixels[start..start + length].fill(None);
        }
    }

    pub(crate) fn wrong(
        &self,
        pixels: &mut [Option<Detection>],
        camera: &Camera,
        fps: f32,
        rng: &mut impl Rng,
    ) -> Option<std::ops::Range<usize>> {
        let pattern = &self.wrong[rng.random_range(0..self.wrong.len())];
        let length = ((pattern.duration_ms * fps / 1000.0).round() as usize).max(2);
        let mut starts: Vec<_> = pixels
            .windows(length)
            .enumerate()
            .filter_map(|(i, frames)| frames.iter().all(Option::is_some).then_some(i))
            .collect();
        use rand::seq::SliceRandom;
        starts.shuffle(rng);
        let ratio: [f32; 2] = std::array::from_fn(|i| camera.image_size_px[i] / pattern.size_px[i]);
        let offset_magnitude = |p: [f32; 2]| (p[0] * ratio[0]).hypot(p[1] * ratio[1]);
        let minimum = 0.70
            * pattern
                .offsets_px
                .iter()
                .copied()
                .map(offset_magnitude)
                .fold(f32::INFINITY, f32::min);
        let maximum = 1.35
            * pattern
                .offsets_px
                .iter()
                .copied()
                .map(offset_magnitude)
                .fold(0.0, f32::max);
        for start in starts {
            let origin = pixels[start].as_ref().unwrap().pixel;
            for sign in [[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]] {
                let mut wrong = Vec::with_capacity(length);
                for i in 0..length {
                    let old = pixels[start + i].as_ref().unwrap().pixel;
                    let motion = &pattern.distractor_motion_px;
                    let k = i as f32 * (motion.len() - 1) as f32 / (length - 1) as f32;
                    let p: [f32; 2] = std::array::from_fn(|axis| {
                        let displacement = motion[k.floor() as usize][axis] * (1.0 - k.fract())
                            + motion[k.ceil() as usize][axis] * k.fract();
                        origin[axis]
                            + sign[axis]
                                * ratio[axis]
                                * (pattern.offsets_px[0][axis] + displacement)
                    });
                    let distance = (p[0] - old[0]).hypot(p[1] - old[1]);
                    if !camera.contains(p) || distance < minimum || distance > maximum {
                        break;
                    }
                    wrong.push(p);
                }
                if wrong.len() == length {
                    for (entry, p) in pixels[start..start + length].iter_mut().zip(wrong) {
                        entry.as_mut().unwrap().pixel = p;
                    }
                    return Some(start..start + length);
                }
            }
        }
        None
    }
}

#[derive(Clone)]
pub struct Example {
    pub render_camera: Option<Camera>,
    pub id: String,
    pub input: ShotInput,
    pub path: Option<(Vec<Vec3>, Vec<Vec3>)>,
    pub spin: Option<[f32; 2]>,
    pub stroke: Option<usize>,
    pub region: usize,
    pub missing_count: usize,
    pub wrong_track: bool,
    pub ray_truth: Option<RayTruth>,
    pub bounce_truth: Option<BounceTruth>,
}

impl Example {
    pub fn observations(input: ShotInput) -> Self {
        Self {
            input,
            render_camera: None,
            id: String::new(),
            path: None,
            spin: None,
            stroke: None,
            region: 0,
            missing_count: 0,
            wrong_track: false,
            ray_truth: None,
            bounce_truth: None,
        }
    }
}

#[derive(Clone)]
pub struct BounceTruth {
    pub time_s: f32,
    pub contact_m: Vec3,
    pub before_m_s: Option<Vec3>,
    pub after_m_s: Option<Vec3>,
    pub outgoing_positions_m: Vec<Vec3>,
    pub outgoing_clean: Vec<bool>,
}

#[derive(Clone)]
pub struct RayTruth {
    /// Synthetic detections carry a label. Imported measured detections have no label.
    pub clean: Option<Vec<bool>>,
    pub frames: Vec<ScoreFrame>,
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
}

impl RayTruth {
    pub fn depth(&self, input: &ShotInput, index: usize) -> Option<f32> {
        self.clean.as_ref()?[index].then(|| {
            let detection = &input.detections[index];
            let frame = self
                .frames
                .binary_search_by(|frame| frame.time_s.total_cmp(&detection.time_s))
                .expect("synthetic detection is on the frame grid");
            dot(
                sub(self.positions[frame], input.camera.position_m),
                input.camera.ray(detection.pixel),
            )
        })
    }
}

pub fn detection_frames(input: &ShotInput) -> Vec<ScoreFrame> {
    input
        .detections
        .iter()
        .enumerate()
        .map(|(frame, d)| ScoreFrame {
            frame,
            time_s: d.time_s,
        })
        .collect()
}

impl Example {
    pub fn speed(&self) -> Option<f32> {
        let (start, end) = self.input.span()?;
        let (p, _) = self.path.as_ref()?;
        Some(speed_from_nodes(p, self.input.duration_s, start, end))
    }
}

pub fn prepare(
    record: &ShotRecord,
    region: usize,
    held_out: bool,
    seed: u64,
    epoch: usize,
    corruption: Corruption,
    perturb: bool,
    augment: &Augment,
) -> Option<Example> {
    prepare_view(
        record, region, held_out, seed, epoch, corruption, perturb, augment, false,
    )
}

pub fn prepare_view(
    record: &ShotRecord,
    region: usize,
    held_out: bool,
    seed: u64,
    epoch: usize,
    corruption: Corruption,
    perturb: bool,
    augment: &Augment,
    oblique: bool,
) -> Option<Example> {
    let mut hash = DefaultHasher::new();
    (seed, epoch, &record.id, region).hash(&mut hash);
    let mut rng = ChaCha8Rng::seed_from_u64(hash.finish());
    let mut render_camera = None;
    let (input, missing_count, wrong_track, clean, frames) = if let Some(input) = &record.input {
        let frames = if input.score_frames.is_empty() {
            detection_frames(input)
        } else {
            input.score_frames.clone()
        };
        (input.clone(), 0, false, None, frames)
    } else {
        let flight = record.trajectory.as_ref().unwrap();
        let duration = flight.duration();
        let perturb = perturb && rng.random_bool(0.5);
        let (reference, estimate) = if oblique {
            oblique_camera_pair(region, held_out, perturb, &mut rng)
        } else {
            camera_pair(region, held_out, perturb, &mut rng)
        };
        render_camera = Some(reference.clone());
        let mut pixels: Vec<_> = (0..=(duration * FPS).floor() as usize)
            .map(|frame| {
                let time_s = frame as f32 / FPS;
                reference
                    .project(flight.sample(time_s).0)
                    .map(|pixel| Detection { time_s, pixel })
            })
            .collect();
        let initial = pixels.iter().flatten().count();
        if initial < 2 {
            return None;
        }
        let (gaps, wrong) = match corruption {
            Corruption::Clean => (false, false),
            Corruption::Gaps => (true, false),
            Corruption::Wrong => (false, true),
            Corruption::GapsWrong => (true, true),
            Corruption::Mixed => (rng.random_bool(0.5), rng.random_bool(0.3)),
        };
        if gaps && pixels.len() >= 3 {
            augment.gaps(&mut pixels, FPS, &mut rng);
        }
        let replaced = if wrong {
            augment.wrong(&mut pixels, &reference, FPS, &mut rng)
        } else {
            None
        };
        let frames = (0..pixels.len())
            .map(|frame| ScoreFrame {
                frame,
                time_s: frame as f32 / FPS,
            })
            .collect();
        let (detections, clean): (Vec<_>, Vec<_>) = pixels
            .into_iter()
            .enumerate()
            .filter_map(|(i, d)| {
                d.map(|d| {
                    (
                        d,
                        !replaced.as_ref().is_some_and(|range| range.contains(&i)),
                    )
                })
            })
            .unzip();
        if detections.len() < 2 {
            return None;
        }
        let missing = initial - detections.len();
        (
            ShotInput {
                bounce: None,
                outgoing_detections: vec![],
                duration_s: duration,
                camera: estimate,
                detections,
                pre_contact: None,
                score_frames: vec![],
            },
            missing,
            replaced.is_some(),
            Some(clean),
            frames,
        )
    };
    Some(Example {
        render_camera,
        id: record.id.clone(),
        input,
        path: record.flight().map(Trajectory::nodes),
        spin: record.spin_rad_s,
        stroke: record.stroke_index(),
        region,
        missing_count,
        wrong_track,
        bounce_truth: None,
        ray_truth: record.flight().map(|flight| {
            let (positions, velocities) = frames.iter().map(|f| flight.sample(f.time_s)).unzip();
            RayTruth {
                clean,
                frames,
                positions,
                velocities,
            }
        }),
    })
}

fn sample_window(duration: f32, rng: &mut impl Rng) -> (f32, f32) {
    let (mut start, end) = if rng.random_bool(0.25) {
        let trim = (duration * 0.18).min(0.22);
        (
            rng.random_range(0.0..trim),
            duration - rng.random_range(0.0..trim),
        )
    } else {
        (0., duration)
    };
    if rng.random_bool(0.5) {
        start += rng.random_range(0.0..(1. / FPS).min((end - start) * 0.1));
    }
    (start, end)
}

pub(crate) fn noisy_pixel(camera: &Camera, position: Vec3, rng: &mut impl Rng) -> Option<[f32; 2]> {
    let pixel = camera.project(position)?;
    let magnitude = rng.random_range(1.0..=4.0);
    let (dy, dx) = rng.random_range(0.0..std::f32::consts::TAU).sin_cos();
    let noisy = [pixel[0] + magnitude * dx, pixel[1] + magnitude * dy];
    camera.contains(noisy).then_some(noisy)
}

/// Render the same physical flight from opposite ends with identical observation times.
pub fn training_pair(
    record: &ShotRecord,
    region: usize,
    seed: u64,
    epoch: usize,
    augment: &Augment,
) -> Option<[Example; 2]> {
    let flight = record.trajectory.as_ref()?;
    let mut hash = DefaultHasher::new();
    (seed, epoch, &record.id, region).hash(&mut hash);
    let mut rng = ChaCha8Rng::seed_from_u64(hash.finish());
    let mirrored = rng.random_bool(0.5);
    let (start, end) = sample_window(flight.duration(), &mut rng);
    let duration = end - start;
    let sample = |t: f32| {
        let (p, v) = flight.sample((start + t).min(end));
        if mirrored {
            (mirror_point(p), mirror_direction(v))
        } else {
            (p, v)
        }
    };
    let frames: Vec<_> = (0..=(duration * FPS).floor() as usize)
        .map(|frame| ScoreFrame {
            frame,
            time_s: frame as f32 / FPS,
        })
        .filter(|f| f.time_s <= duration)
        .collect();
    let (positions, velocities): (Vec<_>, Vec<_>) = frames.iter().map(|f| sample(f.time_s)).unzip();

    let perturb = rng.random_bool(0.5);
    let oblique = rng.random_bool(0.5);
    let mut accepted = None;
    for attempt in 0..3 {
        let (reference, estimate) = if oblique && attempt < 2 {
            oblique_camera_pair(region, false, perturb, &mut rng)
        } else {
            camera_pair(
                if attempt < 2 { region } else { 1 },
                false,
                perturb,
                &mut rng,
            )
        };
        let references = [reference.half_turn(), reference];
        let estimates = [estimate.half_turn(), estimate];
        let mut pixels = [
            Vec::with_capacity(frames.len()),
            Vec::with_capacity(frames.len()),
        ];
        for (frame, &p) in frames.iter().zip(&positions) {
            let pair = references.each_ref().map(|c| noisy_pixel(c, p, &mut rng));
            let shared = pair.iter().all(Option::is_some);
            for (view, pixel) in pixels.iter_mut().zip(pair) {
                view.push(pixel.filter(|_| shared).map(|pixel| Detection {
                    time_s: frame.time_s,
                    pixel,
                }));
            }
        }
        if pixels[0].iter().flatten().count() >= 2 {
            accepted = Some((pixels, references, estimates));
            break;
        }
    }
    let (mut pixels, references, estimates) = accepted?;
    let initial = pixels[0].iter().flatten().count();
    let gaps = rng.random_bool(0.5);
    let wrong = rng.random_bool(0.3);
    if gaps && frames.len() >= 3 {
        augment.gaps(&mut pixels[0], FPS, &mut rng);
        let [first, second] = &mut pixels;
        for (a, b) in first.iter().zip(second) {
            if a.is_none() {
                *b = None;
            }
        }
    }
    let surviving = pixels[0].iter().flatten().count();
    if surviving < 2 {
        return None;
    }
    let path = record.flight().map(|_| {
        (0..NODES)
            .map(|i| sample(duration * i as f32 / STEPS as f32))
            .unzip()
    });
    let spin = record
        .spin_rad_s
        .map(|[top, side]| [top, if mirrored { -side } else { side }]);
    let mut paired =
        pixels
            .into_iter()
            .zip(references)
            .zip(estimates)
            .map(|((mut view, reference), camera)| {
                let replaced = wrong
                    .then(|| augment.wrong(&mut view, &reference, FPS, &mut rng))
                    .flatten();
                let (detections, clean): (Vec<_>, Vec<_>) = view
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, d)| {
                        d.map(|d| {
                            (
                                d,
                                !replaced.as_ref().is_some_and(|range| range.contains(&i)),
                            )
                        })
                    })
                    .unzip();
                Example {
                    render_camera: None,
                    id: record.id.clone(),
                    input: ShotInput {
                        bounce: None,
                        outgoing_detections: vec![],
                        duration_s: duration,
                        camera,
                        detections,
                        pre_contact: None,
                        score_frames: vec![],
                    },
                    path: path.clone(),
                    spin,
                    stroke: record.stroke_index(),
                    region,
                    missing_count: initial - surviving,
                    wrong_track: replaced.is_some(),
                    bounce_truth: None,
                    ray_truth: path.as_ref().map(|_| RayTruth {
                        clean: Some(clean),
                        frames: frames.clone(),
                        positions: positions.clone(),
                        velocities: velocities.clone(),
                    }),
                }
            });
    let mut pair = [paired.next().unwrap(), paired.next().unwrap()];
    if rng.random_bool(0.5) {
        pair.swap(0, 1);
    }
    Some(pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_training_views_share_times_and_reverse_canonical_direction() {
        let record = ShotRecord {
            id: "court-augmentation-fixture".into(),
            split: Split::Train,
            trajectory: Some(Trajectory {
                times_s: vec![0., 0.75, 1.5],
                positions_m: vec![[4., 4., 1.], [12., 5., 2.], [20., 6., 1.]],
                velocity_m_s: vec![[10.6667, 1.3333, 0.]; 3],
            }),
            flight_supervision: Some(true),
            spin_rad_s: Some([48., 14.]),
            stroke: Some("groundstroke".into()),
            input: None,
        };
        let augment = Augment::load().unwrap();
        let mut mirrored_count = 0;
        let mut cropped_count = 0;
        for epoch in 0..24 {
            let [a, b] = training_pair(&record, epoch % 3, 731, epoch, &augment).unwrap();
            a.input.validate().unwrap();
            b.input.validate().unwrap();
            assert_ne!(a.input.camera.opposite_end(), b.input.camera.opposite_end());
            assert_eq!(a.input.duration_s, b.input.duration_s);
            assert_eq!(a.stroke, b.stroke);
            assert_eq!(a.speed(), b.speed());
            assert!(
                a.input.detections.iter().map(|d| d.time_s).eq(b
                    .input
                    .detections
                    .iter()
                    .map(|d| d.time_s))
            );
            let v = a.ray_truth.as_ref().unwrap().velocities[0];
            assert_eq!(a.spin, b.spin);
            assert_eq!(a.spin.unwrap()[1].signum(), v[1].signum());
            mirrored_count += usize::from(v[1] < 0.);
            cropped_count += usize::from(a.input.duration_s < 1.40);
            let canonical_dx = |view: &Example| {
                let (p, _) = view.path.as_ref().unwrap();
                let dx = p[p.len() - 1][0] - p[0][0];
                if view.input.camera.opposite_end() {
                    -dx
                } else {
                    dx
                }
            };
            assert_eq!(canonical_dx(&a), -canonical_dx(&b));
            for example in [&a, &b] {
                let truth = example.ray_truth.as_ref().unwrap();
                assert!(truth.depth(&example.input, 0).is_none_or(|d| d > 0.));
            }
        }
        assert!((0..24).contains(&mirrored_count) && mirrored_count > 0);
        assert!(cropped_count > 0);
    }

    #[test]
    fn clean_pixel_jitter_uses_the_requested_magnitude() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let camera = oblique_camera_pair(0, true, false, &mut rng).0;
        let p = [12., 5., 1.];
        let pixel = camera.project(p).unwrap();
        for _ in 0..20 {
            let noisy = noisy_pixel(&camera, p, &mut rng).unwrap();
            let displacement = (noisy[0] - pixel[0]).hypot(noisy[1] - pixel[1]);
            assert!((0.9999..=4.0001).contains(&displacement));
        }
    }
}
