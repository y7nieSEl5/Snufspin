//! GridTrackNet WASB runs from the tracking audit. This loader has no dependency
//! on the two-arc augmentation pool or its evaluation camera templates.
use super::*;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Gap {
    duration_s: f32,
}

#[derive(Deserialize)]
struct Hand {
    size_px: [f32; 2],
    offsets_px: [[f32; 2]; 2],
    distractor_motion_px: [[f32; 2]; 2],
    duration_ms: f32,
}

#[derive(Deserialize)]
struct WrongRun {
    // Seconds from the start and pixel offsets as fractions of image extent.
    samples: Vec<(f32, [f32; 2])>,
}

#[derive(Deserialize)]
struct WasbRuns {
    gaps: Vec<Gap>,
    wrong_runs: Vec<WrongRun>,
}

#[derive(Deserialize)]
pub(super) struct Noise {
    gaps: Vec<Gap>,
    hand: Hand,
    #[serde(skip)]
    wasb_runs: Vec<WrongRun>,
}

impl Noise {
    pub(super) fn load() -> Result<Self> {
        Ok(serde_json::from_str(include_str!(
            "../../../../../benchmarks/trajectory/rally-tagger/gridtracknet-noise.json"
        ))?)
    }

    pub(super) fn add_wasb_runs(&mut self, path: &Path) -> Result<()> {
        let runs: WasbRuns = crate::read_json(path)?;
        ensure!(
            runs.gaps
                .iter()
                .all(|g| g.duration_s.is_finite() && g.duration_s > 0.)
                && runs.wrong_runs.iter().all(|r| {
                    r.samples.first().is_some_and(|s| s.0 == 0.)
                        && r.samples.windows(2).all(|w| w[0].0 < w[1].0)
                        && r.samples.iter().all(|(t, x)| {
                            t.is_finite() && x.iter().all(|v| v.is_finite() && v.abs() < 1.)
                        })
                }),
            "invalid measured WASB noise"
        );
        self.gaps.extend(runs.gaps);
        self.wasb_runs = runs.wrong_runs;
        Ok(())
    }

    pub(super) fn corrupt(
        &self,
        samples: &mut Vec<Sample>,
        camera: &Camera,
        fps: u32,
        rng: &mut impl Rng,
    ) {
        if !samples.is_empty() && rng.random_bool(0.46) {
            let gap = self.gaps.choose(rng).unwrap();
            let start = samples[rng.random_range(0..samples.len())].time_s;
            let frames = (gap.duration_s * fps as f32).round().max(1.);
            samples.retain(|s| s.time_s < start || s.time_s - start > (frames - 0.5) / fps as f32);
        }
        if samples.is_empty() || !rng.random_bool(0.45) {
            return;
        }
        let first = rng.random_range(0..samples.len());
        let t = samples[first].time_s;
        if !self.wasb_runs.is_empty() && rng.random_bool(0.5) {
            let run = self.wasb_runs.choose(rng).unwrap();
            let end = run.samples.last().unwrap().0 + 0.5 / fps as f32;
            for row in &mut samples[first..] {
                let dt = row.time_s - t;
                if dt > end {
                    break;
                }
                let i = run.samples.partition_point(|r| r.0 < dt);
                let offset = if i == 0
                    || (i < run.samples.len() && run.samples[i].0 - dt < dt - run.samples[i - 1].0)
                {
                    run.samples[i].1
                } else {
                    run.samples[i - 1].1
                };
                let pixel =
                    std::array::from_fn(|k| row.pixel[k] + offset[k] * camera.image_size_px[k]);
                if camera.contains(pixel) {
                    row.pixel = pixel;
                    row.clean = false;
                }
            }
            return;
        }
        let hand = &self.hand;
        let mut anchor = samples[first].pixel;
        let scale: [f32; 2] =
            std::array::from_fn(|axis| camera.image_size_px[axis] / hand.size_px[axis]);
        // Replay the measured hand motion near the ball or transplant the whole
        // run to a distant location. One placement per run preserves coherence.
        if rng.random_bool(0.5) {
            anchor = camera
                .image_size_px
                .map(|size| size * rng.random_range(0.05..0.95));
        } else {
            for axis in 0..2 {
                anchor[axis] += hand.offsets_px[0][axis] * scale[axis];
            }
        }
        let n = (hand.duration_ms * fps as f32 / 1000.).round().max(2.);
        for s in &mut samples[first..] {
            let frame = ((s.time_s - t) * fps as f32).round();
            if frame >= n {
                break;
            }
            let pixel = std::array::from_fn(|axis| {
                anchor[axis] + hand.distractor_motion_px[1][axis] * scale[axis] * frame / (n - 1.)
            });
            if camera.contains(pixel) {
                s.pixel = pixel;
                s.clean = false;
            }
        }
    }
}
