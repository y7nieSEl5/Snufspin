//! GridTrackNet WASB runs from the tracking audit. This loader has no dependency
//! on the two-arc augmentation pool or its evaluation camera templates.
use super::*;
use serde::Deserialize;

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
pub(super) struct Noise {
    gaps: Vec<Gap>,
    hand: Hand,
}

impl Noise {
    pub(super) fn load() -> Result<Self> {
        Ok(serde_json::from_str(include_str!(
            "../../../../../benchmarks/trajectory/rally-tagger/gridtracknet-noise.json"
        ))?)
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
        let hand = &self.hand;
        let first = rng.random_range(0..samples.len());
        let t = samples[first].time_s;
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
