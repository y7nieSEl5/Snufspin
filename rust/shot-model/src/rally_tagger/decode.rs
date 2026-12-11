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
struct Entry {
    score: f64,
    start: usize,
    previous: usize,
    hit: bool,
}

impl Entry {
    const EMPTY: Self = Self {
        score: f64::NEG_INFINITY,
        start: 0,
        previous: 0,
        hit: false,
    };

    fn offer(&mut self, other: Self) {
        if other.score > self.score {
            *self = other;
        }
    }
}

pub(super) fn decode(detections: &[Detection], scores: &[Score]) -> Vec<Shot> {
    let keep: Vec<_> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (s.clean >= 0.).then_some(i))
        .collect();
    if keep.is_empty() {
        return Vec::new();
    }
    let time = |i: usize| detections[keep[i]].time_s;
    // Prefix sums permit scoring a whole incoming segment as soon as both
    // support conditions hold. Each possible start is admitted exactly once.
    let mut sums = vec![[0f64; 5]];
    for &i in &keep {
        let prev = sums.last().unwrap();
        sums.push(std::array::from_fn(|p| {
            prev[p] + f64::from(scores[i].phase[p])
        }));
    }
    let mut dp = vec![[Entry::EMPTY; 5]; keep.len() + 1];
    dp[0][0].score = 0.;
    let mut pending = 0;
    for end in 1..=keep.len() {
        let i = end - 1;
        let row = &scores[keep[i]];
        let mut next = [Entry::EMPTY; 5];
        for (prev, e) in dp[i].iter().enumerate() {
            // Any flight can die. A rebound may follow only its own incoming phase.
            for p in 0..5 {
                if p == 0
                    || p == prev
                    || (p == 2 && prev == 1)
                    || (p == 4 && prev == 3)
                    || (i == 0 && (p == 2 || p == 4))
                {
                    let penalty = if p == 0 && prev != 0 { 2. } else { 0. };
                    next[p].offer(Entry {
                        score: e.score + f64::from(row.phase[p]) - penalty,
                        start: i,
                        previous: prev,
                        hit: false,
                    });
                }
            }
        }
        while pending + 4 <= end && time(i) - time(pending) >= 0.120 - 1e-6 {
            let start = pending;
            pending += 1;
            let onset = f64::from(scores[keep[start]].onset);
            for (phase, from) in [(1, [0, 3, 4]), (3, [0, 1, 2])] {
                let emission = sums[end][phase] - sums[start][phase];
                if start == 0 {
                    // A crop may open mid-flight, without a racket event.
                    next[phase].offer(Entry {
                        score: emission,
                        start,
                        previous: 0,
                        hit: false,
                    });
                }
                for previous in from {
                    let score = dp[start][previous].score + emission + onset;
                    next[phase].offer(Entry {
                        score,
                        start,
                        previous,
                        hit: true,
                    });
                }
            }
        }
        dp[end] = next;
    }
    let mut end = keep.len();
    let mut phase = (0..5)
        .max_by(|&a, &b| dp[end][a].score.total_cmp(&dp[end][b].score))
        .unwrap();
    let mut path = vec![(0, false); end];
    while end > 0 {
        let entry = dp[end][phase];
        path[entry.start..end].fill((phase, false));
        path[entry.start].1 = entry.hit;
        phase = entry.previous;
        end = entry.start;
    }
    let mut shots = Vec::new();
    let mut active = false;
    for (j, (phase, hit)) in path.into_iter().enumerate() {
        let k = keep[j];
        if hit {
            let earliest = if j == 0 { 0. } else { time(j - 1) };
            let time_s = (time(j) - scores[k].offset_s).max(earliest);
            shots.push(Shot {
                time_s,
                phase,
                detections: Vec::new(),
            });
            active = true;
        }
        if phase == 0 {
            active = false;
        }
        if active {
            let shot = shots.last_mut().unwrap();
            shot.detections.push(Detection {
                time_s: time(j) - shot.time_s,
                pixel: detections[k].pixel,
            });
        }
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
                clean: if i % 3 == 0 { 5. } else { -5. },
                phase: [0., 9., 0., 0., 0.],
                onset: 7.,
                offset_s: 0.,
            })
            .collect();
        assert!(decode(&d, &scores).is_empty());
    }
}
