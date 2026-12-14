use super::*;
use crate::geometry::Vec3;
use serde_json::Value;
use std::{collections::BTreeMap, ops::Range};

pub(super) const AVAILABILITY_WIDTH: usize = 10;

#[derive(Deserialize)]
pub(super) struct ObservationLabel {
    clean: Option<bool>,
    phase: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct Sample {
    #[serde(flatten)]
    observation: Observation,
    #[serde(flatten)]
    label: ObservationLabel,
}

#[derive(Deserialize)]
pub(super) struct Event {
    pub time_s: f32,
    pub kind: Kind,
    // Radius of an unscored interval around an uncertain reference.
    #[serde(default)]
    uncertain_s: Option<f32>,
}

#[derive(Deserialize)]
pub(super) struct Clip {
    #[serde(alias = "rally_id")]
    pub id: Value,
    pub camera: Camera,
    pub samples: Vec<Sample>,
    #[serde(default)]
    pub frame_times_s: Vec<f32>,
    fps: Option<f32>,
    // Simulator labels only. The original clock and encoder inputs are independent.
    #[serde(default)]
    flight_states: Vec<(usize, [f32; 6])>,
    pub events: Option<Vec<Event>>,
    // Missing classes are unsupervised. Ranges use inclusive frame times.
    coverage_s: Option<BTreeMap<Kind, Vec<[f32; 2]>>>,
    pub recording: Option<String>,
}

pub(super) struct Prepared {
    pub inputs: Inputs,
    frame_times: Vec<f32>,
    frame_rows: Vec<f32>,
    targets: Vec<[f32; 3]>,
    masks: Vec<[bool; 3]>,
    labels: Vec<[f32; 7]>,
    flight: Vec<[f32; 7]>,
    width: usize,
}

pub(super) struct Crop {
    pub frame_times: Vec<f32>,
    pub frames: Vec<f32>,
    pub scored_frames: Range<usize>,
    pub frame_origin: usize,
    pub observations: Vec<[f32; WIDTH]>,
    pub observation_times: Vec<f32>,
    pub scored_observations: Range<usize>,
    pub observation_origin: usize,
    pub aux: Vec<[f32; 7]>,
    pub flight: Vec<[f32; 7]>,
    pub targets: Vec<[f32; 3]>,
    pub masks: Vec<[bool; 3]>,
}

impl Crop {
    pub fn size(&self) -> usize {
        self.observation_times.len() + self.frame_times.len() / 3
    }
}

fn clip_clock(clip: &Clip, detections: &[Detection]) -> Result<Vec<f32>> {
    if !clip.frame_times_s.is_empty() {
        ensure!(
            clip.frame_times_s.iter().all(|t| t.is_finite() && *t >= 0.)
                && clip.frame_times_s.windows(2).all(|w| w[0] < w[1]),
            "frame timestamps must be finite, nonnegative, and strictly increasing"
        );
        return Ok(clip.frame_times_s.clone());
    }
    // Existing simulator JSONL provides the capture rate and continuous event
    // times. Its per-point exposure phases can change within a timeline.
    let fps = clip
        .fps
        .context("provide frame_times_s for real observations")?;
    ensure!(
        fps.is_finite() && (1. ..=240.).contains(&fps),
        "invalid synthetic FPS"
    );
    let last = detections.last().map_or(0., |d| d.time_s).max(
        clip.events
            .iter()
            .flatten()
            .map(|e| e.time_s)
            .fold(0., f32::max),
    );
    ensure!(last <= 600., "a synthetic timeline exceeds 600 seconds");
    Ok((0..=(last * fps).ceil() as usize)
        .map(|i| i as f32 / fps)
        .collect())
}

fn frame_features(
    d: &[(f32, Vec3)],
    t: f32,
    origin: f32,
    tolerance: f32,
    width: usize,
    row: &mut Vec<f32>,
) {
    let lo = d.partition_point(|&(time, _)| time < t - tolerance);
    let hi = d.partition_point(|&(time, _)| time <= t + tolerance);
    let prev = lo.checked_sub(1).map(|i| t - d[i].0);
    let next = d.get(hi).map(|&(time, _)| time - t);
    let nearby = |c| d.partition_point(|&(time, _)| time < c);
    let relative = t - origin;
    row.extend([
        relative / WINDOW,
        (relative * std::f32::consts::TAU).sin(),
        (relative * std::f32::consts::TAU).cos(),
        f32::from(hi > lo),
        f32::from(prev.is_some()),
        f32::from(next.is_some()),
        (prev.unwrap_or(WINDOW).min(WINDOW) / 0.04).ln_1p(),
        (next.unwrap_or(WINDOW).min(WINDOW) / 0.04).ln_1p(),
        ((lo - nearby(t - 0.4).min(lo)) as f32).ln_1p(),
        ((nearby(t + 0.4).max(hi) - hi) as f32).ln_1p(),
    ]);
    if width > AVAILABILITY_WIDTH {
        motion::append(row, d, t);
    }
}

impl Clip {
    pub fn prepare(&self, config: &Config, training: bool) -> Result<Prepared> {
        let inputs = features(&self.camera, self.samples.iter().map(|s| &s.observation))?;
        let d = &inputs.detections;
        let frame_times = clip_clock(self, d)?;
        ensure!(
            d.first().is_none_or(|first| first.time_s >= 0.)
                && d.last()
                    .is_none_or(|last| last.time_s <= *frame_times.last().unwrap() + 1e-5),
            "ball observation outside the video clock"
        );
        if !self.frame_times_s.is_empty() {
            for obs in d {
                let i = frame_times.partition_point(|&t| t < obs.time_s - 1e-5);
                ensure!(
                    frame_times
                        .get(i)
                        .is_some_and(|t| (t - obs.time_s).abs() <= 1e-5),
                    "real observation does not match a video frame timestamp"
                );
            }
        }
        let mut labels = vec![[0.; 7]; d.len()];
        if training {
            for (row, sample) in labels.iter_mut().zip(&self.samples) {
                if let Some(clean) = sample.label.clean {
                    row[0] = 1.;
                    row[1] = f32::from(clean);
                    if clean && let Some(phase) = &sample.label.phase {
                        let k = PHASES
                            .iter()
                            .position(|p| *p == phase)
                            .context("invalid phase")?;
                        row[2 + k] = 1.;
                    }
                }
            }
        }
        let n = frame_times.len();
        let mut flight = Vec::new();
        if training && !self.flight_states.is_empty() {
            ensure!(
                self.frame_times_s.is_empty(),
                "3D labels are synthetic only"
            );
            ensure!(
                self.flight_states.windows(2).all(|w| w[0].0 < w[1].0),
                "unordered flight labels"
            );
            flight.resize(n, [0.; 7]);
            for &(j, [x, y, z, vx, vy, vz]) in &self.flight_states {
                ensure!(
                    j < n && [x, y, z, vx, vy, vz].iter().all(|v| v.is_finite()),
                    "invalid flight label"
                );
                // Court axes in metres, velocities in m/s. Center around midcourt.
                flight[j] = [
                    1.,
                    (x - 11.885) / 12.,
                    (y - 5.485) / 5.,
                    (z - 1.) / 2.,
                    vx / 25.,
                    vy / 6.,
                    vz / 6.,
                ];
            }
        }
        let mut targets = vec![[0_f32; 3]; n];
        let mut masks = vec![[false; 3]; n];
        if training {
            let events = self.events.as_ref().context("missing event marks")?;
            ensure!(
                self.coverage_s.is_some() || self.frame_times_s.is_empty(),
                "declare per-class review coverage for a labeled real recording"
            );
            let sigma = if n >= 2 {
                ((frame_times[n - 1] - frame_times[0]) / (n - 1) as f32).clamp(0.016, 0.042)
            } else {
                0.02
            };
            for (i, &t) in frame_times.iter().enumerate() {
                if let Some(coverage) = &self.coverage_s {
                    for (&kind, spans) in coverage {
                        masks[i][kind as usize] = spans.iter().any(|&[a, b]| a <= t && t <= b);
                    }
                } else {
                    masks[i].fill(true);
                }
            }
            for e in events {
                let k = e.kind as usize;
                let radius = e.uncertain_s.unwrap_or(3. * sigma);
                ensure!(
                    e.time_s.is_finite()
                        && e.time_s >= 0.
                        && e.time_s <= frame_times[n - 1] + 1e-5
                        && radius.is_finite()
                        && radius > 0.,
                    "event outside the video clock or invalid uncertainty"
                );
                let lo = frame_times.partition_point(|&t| t < e.time_s - radius);
                let hi = frame_times.partition_point(|&t| t <= e.time_s + radius);
                for i in lo..hi {
                    if e.uncertain_s.is_some() {
                        masks[i][k] = false;
                    } else {
                        let dt = (frame_times[i] - e.time_s) / sigma;
                        targets[i][k] = targets[i][k].max((-0.5 * dt * dt).exp());
                    }
                }
            }
        }
        let rays: Vec<_> = d
            .iter()
            .map(|d| (d.time_s, self.camera.ray(d.pixel)))
            .collect();
        let width = config.query_width();
        let mut frame_rows = Vec::with_capacity(n * width);
        let tolerance = if self.frame_times_s.is_empty() {
            0.49 / self.fps.unwrap()
        } else {
            1e-5
        };
        for &t in &frame_times {
            let stride = WINDOW / 2.;
            let origin = (t / stride).floor() * stride;
            frame_features(&rays, t, origin, tolerance, width, &mut frame_rows);
        }
        Ok(Prepared {
            inputs,
            frame_times,
            frame_rows,
            flight,
            targets,
            masks,
            labels,
            width,
        })
    }
}

impl Prepared {
    pub fn len(&self) -> usize {
        self.frame_times.len()
    }

    pub fn times(&self) -> &[f32] {
        &self.frame_times
    }

    pub fn crops(&self) -> impl Iterator<Item = Crop> + '_ {
        let stride = WINDOW / 2.;
        let mut start = 0;
        let frames = &self.frame_times;
        let detections = &self.inputs.detections;
        std::iter::from_fn(move || {
            let &time = frames.get(start)?;
            let center = (time / stride).floor() * stride;
            let locate = |boundary| frames.partition_point(|&t| t < boundary);
            let observe = |boundary| detections.partition_point(|d| d.time_s < boundary);
            let end = locate(center + stride);
            let context = locate(center - stride / 2.)..locate(center + stride * 1.5);
            let interior = start - context.start..end - context.start;
            let observations = observe(center - stride / 2.)..observe(center + stride * 1.5);
            let scored_observations =
                observe(center) - observations.start..observe(center + stride) - observations.start;
            start = end;
            Some(Crop {
                frame_times: frames[context.clone()].to_vec(),
                frames: self.frame_rows[context.start * self.width..context.end * self.width]
                    .to_vec(),
                scored_frames: interior,
                frame_origin: context.start,
                observations: self.inputs.rows[observations.clone()].to_vec(),
                observation_times: detections[observations.clone()]
                    .iter()
                    .map(|d| d.time_s)
                    .collect(),
                scored_observations,
                observation_origin: observations.start,
                aux: self.labels[observations].to_vec(),
                targets: self.targets[context.clone()].to_vec(),
                flight: if self.flight.is_empty() {
                    Vec::new()
                } else {
                    self.flight[context.clone()].to_vec()
                },
                masks: self.masks[context].to_vec(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_supervision_is_unique_and_absent_at_inference() {
        let camera = crate::geometry::look_at([-7., 5., 2.], [10., 5., 1.], 1200.);
        let clip: Clip = serde_json::from_value(serde_json::json!({
            "id":"gap","camera":camera,"fps":30,
            "samples":[{"time_s":1.,"pixel":[300,300]},{"time_s":10.,"pixel":[340,350]}],
            "events":[{"time_s":6.,"kind":"hit"}],
            "flight_states":[[179,[10.,5.,1.,20.,0.,0.]],[180,[10.,5.,1.,-20.,0.,0.]]]
        }))
        .unwrap();
        let train = clip.prepare(&Config::default(), true).unwrap();
        let infer = clip.prepare(&Config::default(), false).unwrap();
        assert_eq!(train.frame_rows, infer.frame_rows);
        assert!(infer.flight.is_empty());
        let active: Vec<_> = train
            .crops()
            .flat_map(|c| c.flight[c.scored_frames].to_vec())
            .filter(|y| y[0] > 0.)
            .collect();
        assert_eq!(active.len(), 2);
        assert!(active[0][4] > 0. && active[1][4] < 0.);
        assert!(train.flight[0].iter().all(|v| *v == 0.));
    }

    #[test]
    fn contact_in_gap_and_class_specific_uncertainty() {
        let camera = crate::geometry::look_at([-7., 5., 2.], [10., 5., 1.], 1200.);
        let clip: Clip = serde_json::from_value(serde_json::json!({
            "id": "real", "camera": camera,
            "frame_times_s": [0.0, 0.03, 0.06, 0.09, 0.12, 13.0],
            "samples": [{"time_s":0.03,"pixel":[300,300]},{"time_s":0.12,"pixel":[300,301]}],
            "events": [
                {"time_s": 0.09, "kind": "hit"},
                {"time_s": 0.09, "kind": "bounce", "uncertain_s": 0.015}
            ],
            "coverage_s": {"hit":[[0., 13.]],"bounce":[[0., 13.]]}
        }))
        .unwrap();
        let prepared = clip.prepare(&Config::default(), true).unwrap();
        assert_eq!(prepared.targets[3], [1., 0., 0.]);
        assert_eq!(prepared.masks[3], [true, false, false]);
        assert_eq!(prepared.labels, [[0.; 7]; 2]);
        let crops: Vec<_> = prepared.crops().collect();
        assert_eq!(
            crops.iter().map(|c| c.scored_frames.len()).sum::<usize>(),
            6
        );
        assert!(crops[1].observations.is_empty());
    }
}
