//! Semi-Markov Viterbi over the subsequence of retained ball observations.
//! State order is dead, incoming far, rebound far, incoming near, rebound near.
use crate::data::Detection;

pub(super) struct Score {
    pub clean: f32,
    pub phase: [f32; 5],
    pub onset: f32,
    pub offset_s: f32,
}

#[derive(Debug)]
pub(super) struct Shot {
    pub time_s: f32,
    pub phase: usize,
    pub detections: Vec<Detection>,
}

#[derive(Clone, Copy)]
struct Path {
    score: f64,
    last: Option<usize>,
}

struct Step {
    previous: Option<usize>,
    index: usize,
    phase: usize,
    hit: bool,
}

impl Path {
    const EMPTY: Self = Self {
        score: f64::NEG_INFINITY,
        last: None,
    };
    const ROOT: Self = Self {
        score: 0.,
        last: None,
    };

    fn offer(&mut self, other: Self) {
        if other.score > self.score {
            *self = other;
        }
    }

    fn plus(self, score: f64) -> Self {
        Self {
            score: self.score + score,
            ..self
        }
    }

    fn keep(&mut self, from: Self, steps: &mut Vec<Step>, index: usize, phase: usize, hit: bool) {
        if from.score > self.score {
            *self = Self {
                score: from.score,
                last: Some(steps.len()),
            };
            steps.push(Step {
                previous: from.last,
                index,
                phase,
                hit,
            });
        }
    }
}

// Until a flight has lasted 120 ms we must remember its first retained
// timestamp. Older starts with the same support count are interchangeable.
// Bucket 2 holds three or more observations awaiting a sufficiently late one.
type Support = [Path; 3];

#[derive(Default)]
struct Incoming {
    young: std::collections::VecDeque<(f32, Support)>,
    old: Support,
}

impl Default for Path {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Incoming {
    fn advance(&mut self, time: f32, mut keep: impl FnMut(&mut Path, Path), mature: &mut Path) {
        while self
            .young
            .front()
            .is_some_and(|(start, _)| time - start >= 0.120 - 1e-6)
        {
            let (_, counts) = self.young.pop_front().unwrap();
            for (best, candidate) in self.old.iter_mut().zip(counts) {
                best.offer(candidate);
            }
        }
        keep(mature, self.old[2]);
        for counts in std::iter::once(&mut self.old).chain(self.young.iter_mut().map(|(_, c)| c)) {
            let [one, two, three] = *counts;
            keep(&mut counts[2], three);
            keep(&mut counts[2], two);
            keep(&mut counts[1], one);
        }
    }
}

impl Score {
    fn emissions(&self) -> [f64; 5] {
        // Subtract log(1 - p_clean) at every position. Skip then costs zero
        // and keeping costs the clean log odds plus log P(phase | clean).
        let peak = self.phase.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let centered = self.phase.map(|x| f64::from(x) - f64::from(peak));
        let z = centered.into_iter().map(f64::exp).sum::<f64>().ln();
        centered.map(|x| f64::from(self.clean) + x - z)
    }

    fn crop_score(&self) -> f64 {
        // Onsets are trained on all tokens, and an onset implies clean. At
        // the opening, compare P(onset) to P(clean) - P(onset) for a flight
        // already underway. In log-odds units this adjusts the no-hit path by
        // log((P(clean) - P(onset)) / (1 - P(onset))).
        let ratio = f64::from(self.onset - self.clean).min(0.).exp();
        let minus_clean = -f64::from(self.clean);
        let log_clean = -minus_clean.max(0.) - (-minus_clean.abs()).exp().ln_1p();
        log_clean + (-ratio).ln_1p()
    }
}

pub(super) fn decode(detections: &[Detection], scores: &[Score]) -> Vec<Shot> {
    assert_eq!(detections.len(), scores.len());
    let mut dp = [Path::EMPTY; 5];
    let mut pending = [Incoming::default(), Incoming::default()];
    let mut steps = Vec::new();
    for (i, (d, row)) in detections.iter().zip(scores).enumerate() {
        let emission = row.emissions();
        let mut next = dp; // Skip, preserving the last retained phase and support.
        let mut dead = Path::ROOT;
        dead.offer(dp[0]);
        for path in &dp[1..] {
            dead.offer(path.plus(-2.));
        }
        next[0].keep(dead.plus(emission[0]), &mut steps, i, 0, false);
        for (queue, (p, opposite)) in pending.iter_mut().zip([(1, 3), (3, 1)]) {
            let mut rebound = Path::ROOT;
            rebound.offer(dp[p]);
            rebound.offer(dp[p + 1]);
            next[p + 1].keep(rebound.plus(emission[p + 1]), &mut steps, i, p + 1, false);
            next[p].keep(dp[p].plus(emission[p]), &mut steps, i, p, false);
            queue.advance(
                d.time_s,
                |dest, from| {
                    dest.keep(from.plus(emission[p]), &mut steps, i, p, false);
                },
                &mut next[p],
            );

            let mut from = Path::ROOT;
            for previous in [0, opposite, opposite + 1] {
                from.offer(dp[previous]);
            }
            let mut start = [Path::EMPTY; 3];
            start[0].keep(
                Path::ROOT.plus(row.crop_score() + emission[p]),
                &mut steps,
                i,
                p,
                false,
            );
            start[0].keep(
                from.plus(f64::from(row.onset) + emission[p]),
                &mut steps,
                i,
                p,
                true,
            );
            queue.young.push_back((d.time_s, start));
        }
        dp = next;
    }
    let mut best = Path::ROOT;
    for candidate in dp {
        best.offer(candidate);
    }
    let mut path = Vec::new();
    let mut cursor = best.last;
    while let Some(index) = cursor {
        let step = &steps[index];
        path.push(step);
        cursor = step.previous;
    }
    let mut shots = Vec::new();
    let mut active = false;
    let mut previous_time = 0.;
    for &Step {
        index, phase, hit, ..
    } in path.into_iter().rev()
    {
        let d = &detections[index];
        if hit {
            let time_s = (d.time_s - scores[index].offset_s).max(previous_time);
            shots.push(Shot {
                time_s,
                phase,
                detections: Vec::new(),
            });
            active = true;
        } else if phase == 0 {
            active = false;
        }
        if active {
            let shot = shots.last_mut().unwrap();
            shot.detections.push(Detection {
                time_s: d.time_s - shot.time_s,
                pixel: d.pixel,
            });
        }
        previous_time = d.time_s;
    }
    shots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_latch_and_preserve_only_a_real_reversal() {
        let detections: Vec<_> = (0..16)
            .map(|i| Detection {
                time_s: i as f32 * 0.05,
                pixel: [100., 200.],
            })
            .collect();
        for reverse in [false, true] {
            let scores: Vec<_> = (0..16)
                .map(|i| {
                    let latch = (6..10).contains(&i);
                    let mut phase = [-8.; 5];
                    phase[if latch {
                        0
                    } else if i >= 10 && reverse {
                        3
                    } else {
                        1
                    }] = 8.;
                    Score {
                        clean: if latch { -6. } else { 6. },
                        phase,
                        onset: if latch || (i == 10 && reverse) {
                            8.
                        } else {
                            -8.
                        },
                        offset_s: 0.1,
                    }
                })
                .collect();
            let shots = decode(&detections, &scores);
            assert_eq!(shots.len(), usize::from(reverse));
            if reverse {
                assert!((shots[0].time_s - 0.4).abs() < 1e-5);
                assert_eq!(shots[0].detections.len(), 6);
            }
        }
    }

    #[test]
    fn skipped_detections_do_not_satisfy_support() {
        let d: Vec<_> = (0..8)
            .map(|i| Detection {
                time_s: i as f32 * 0.04,
                pixel: [1.; 2],
            })
            .collect();
        let scores: Vec<_> = (0..8)
            .map(|i| Score {
                // Make skipping strictly preferable to paying for a fourth
                // detection even with all three clean emissions and a hit.
                clean: if i % 3 == 0 { 5. } else { -30. },
                phase: [0., 9., 0., 0., 0.],
                onset: 7.,
                offset_s: 0.,
            })
            .collect();
        assert!(decode(&d, &scores).is_empty());
    }

    #[test]
    fn uncertain_opening_and_crop_are_distinct() {
        let d: Vec<_> = (0..6)
            .map(|i| Detection {
                time_s: i as f32 * 0.04,
                pixel: [1.; 2],
            })
            .collect();
        for (clean, onset, expected) in [(-0.4, 3., 1), (1.4, -0.35, 1), (5., -6., 0)] {
            for shift in [0., -100., 100.] {
                let scores: Vec<_> = (0..6)
                    .map(|i| Score {
                        clean: if i == 0 { clean } else { 5. },
                        phase: [0., 9., 0., 0., 0.].map(|v| v + shift),
                        onset: if i == 0 { onset } else { -7. },
                        offset_s: 0.04,
                    })
                    .collect();
                let shots = decode(&d, &scores);
                assert_eq!(shots.len(), expected);
                if expected == 1 {
                    assert_eq!(shots[0].time_s, 0.);
                    assert_eq!(shots[0].detections.len(), 6);
                }
            }
        }
    }

    #[test]
    fn elapsed_silence_does_not_mature_a_short_flight() {
        let d = [0., 0.02, 0.04, 0.06, 0.08, 1.].map(|time_s| Detection {
            time_s,
            pixel: [1.; 2],
        });
        let mut scores: Vec<_> = (0..6)
            .map(|i| Score {
                clean: if i == 5 { -50. } else { 5. },
                phase: [0., 9., 0., 0., 0.],
                onset: if i == 0 { 7. } else { -7. },
                offset_s: 0.,
            })
            .collect();
        assert!(decode(&d, &scores).is_empty());
        scores[5].clean = 5.;
        assert_eq!(decode(&d, &scores)[0].detections.len(), 6);
    }
}
