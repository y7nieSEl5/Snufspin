use super::*;

#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub frame: usize,
    pub kind: Kind,
    pub probability: f32,
}

pub(super) fn peaks(
    times: &[f32],
    values: &[[f32; EVENT_COUNT]],
    thresholds: [f32; EVENT_COUNT],
) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    for kind in Kind::ALL {
        let k = kind as usize;
        let mut maxima: Vec<_> = values
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                let p = row[k];
                (p >= thresholds[k]
                    && (i == 0 || p > values[i - 1][k])
                    && (i + 1 == values.len() || p >= values[i + 1][k]))
                    .then_some(Candidate {
                        frame: i,
                        kind,
                        probability: p,
                    })
            })
            .collect();
        maxima.sort_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then(a.frame.cmp(&b.frame))
        });
        let mut accepted: Vec<Candidate> = Vec::new();
        for c in maxima {
            if accepted
                .iter()
                .all(|a| (times[a.frame] - times[c.frame]).abs() + 1e-6 >= Kind::NMS_S[k])
            {
                accepted.push(c);
            }
        }
        candidates.extend(accepted);
    }
    candidates.sort_by_key(|c| (c.frame, c.kind));
    candidates
}

#[derive(Clone, Copy)]
struct Step {
    source: usize,
    event: Option<Candidate>,
}

pub(super) struct Sequence {
    pub events: Vec<Candidate>,
    pub active: Vec<bool>,
}

fn odds(probability: f32) -> f32 {
    let p = probability.clamp(1e-5, 1. - 1e-5);
    (p / (1. - p)).ln()
}

pub(super) fn joint<const STATES: usize>(
    times: &[f32],
    scores: &[[f32; EVENT_COUNT]],
    activity: &[[f32; STATES]],
    thresholds: [f32; EVENT_COUNT],
    turn_evidence: impl Fn(usize) -> f32,
) -> Sequence {
    // Dead, inbound flight, and post-bounce flight. Implicit starts and ends
    // permit a rally at the clip boundary, interrupted drills, and missed marks.
    assert!(matches!(STATES, 3 | 5));
    let mut dp = [0_f32; STATES];
    let mut trace = Vec::with_capacity(times.len());
    let mut candidates = peaks(times, scores, thresholds.map(|p| (p * 0.7).max(0.02)))
        .into_iter()
        .peekable();
    for (i, &evidence) in activity.iter().enumerate() {
        let mut next = dp;
        let mut steps: [Step; STATES] = std::array::from_fn(|state| Step {
            source: state,
            event: None,
        });
        for (dest, to) in next.iter_mut().enumerate() {
            for (source, &path) in dp.iter().enumerate() {
                let penalty = match (source, dest) {
                    (a, b) if a == b => 0.,
                    (_, 0) => 1.3,
                    (0, 1 | 3) => 1.5,
                    (1, 2) | (3, 4) => 1.1,
                    _ => 2.2,
                };
                let score = path - penalty;
                if score > *to {
                    *to = score;
                    steps[dest] = Step {
                        source,
                        event: None,
                    };
                }
            }
        }
        for c in std::iter::from_fn(|| candidates.next_if(|c| c.frame == i)) {
            let boost = odds(c.probability) - odds(thresholds[c.kind as usize]);
            let turn = if c.kind == Kind::Hit {
                turn_evidence(i)
            } else {
                0.
            };
            let transitions: &[(usize, usize, f32)] = match c.kind {
                // Incoming/rebound to far (1,2) or near (3,4). A contact
                // reverses direction. Implicit restarts allow same-side drills.
                Kind::Hit if STATES == 5 => &[
                    (0, 1, 0.),
                    (0, 3, 0.),
                    (1, 3, 0.85 - turn),
                    (3, 1, 0.85 - turn),
                    (2, 3, -turn),
                    (4, 1, -turn),
                ],
                Kind::Bounce if STATES == 5 => {
                    &[(0, 0, 1.6), (1, 2, 0.), (3, 4, 0.), (2, 0, 0.), (4, 0, 0.)]
                }
                Kind::Net if STATES == 5 => &[
                    (1, 0, 0.),
                    (3, 0, 0.),
                    (2, 0, 0.35),
                    (4, 0, 0.35),
                    (0, 0, 2.),
                ],
                Kind::Hit => &[(0, 1, 0.), (1, 1, 0.85 - turn), (2, 1, -turn)],
                Kind::Bounce => &[(0, 0, 1.6), (1, 2, 0.), (2, 0, 0.)],
                Kind::Net => &[(1, 0, 0.), (2, 0, 0.35), (0, 0, 2.)],
            };
            for &(source, dest, penalty) in transitions {
                let score = dp[source] + boost - penalty;
                if score > next[dest] {
                    next[dest] = score;
                    steps[dest] = Step {
                        source,
                        event: Some(c),
                    };
                }
            }
        }
        let gap = if i > 0 {
            (times[i] - times[i - 1]).min(0.2)
        } else {
            0.
        };
        for (state, path) in next.iter_mut().enumerate() {
            *path += evidence[state] - f32::from(state != 0) * 0.10 * gap;
        }
        trace.push(steps);
        dp = next;
    }
    let mut state = (0..STATES)
        .max_by(|&a, &b| dp[a].total_cmp(&dp[b]))
        .unwrap();
    let mut events = Vec::new();
    let mut active = vec![false; times.len()];
    for (i, steps) in trace.into_iter().enumerate().rev() {
        active[i] = state != 0;
        let Step { source, event } = steps[state];
        events.extend(event);
        state = source;
    }
    events.reverse();
    Sequence { events, active }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directional_volley_needs_a_reversal_at_moderate_confidence() {
        let times: Vec<_> = (0..12).map(|i| i as f32 * 0.05).collect();
        let mut scores = vec![[0.; 3]; times.len()];
        scores[6][0] = 0.68;
        let mut evidence = vec![[0., 1., 0., 0., 0.]; times.len()];
        let decode = |e: &[[f32; 5]]| joint(&times, &scores, e, [0.5; 3], |_| 0.);
        assert!(decode(&evidence).events.is_empty());
        evidence[6..].fill([0., 0., 0., 1., 0.]);
        assert_eq!(decode(&evidence).events[0].frame, 6);
    }

    #[test]
    fn flight_penalizes_a_weak_extra_hit_and_allows_a_volley() {
        let times: Vec<_> = (0..18).map(|i| i as f32 * 0.05).collect();
        let mut scores = vec![[0.; 3]; times.len()];
        let mut evidence = vec![[0., 0.4, -0.4]; times.len()];
        evidence[0] = [0.5, 0., 0.];
        scores[1][0] = 0.94;
        scores[7][0] = 0.52;
        scores[13][0] = 0.90;
        let result = joint(&times, &scores, &evidence, [0.5; 3], |_| 0.);
        assert_eq!(
            result.events.iter().map(|c| c.frame).collect::<Vec<_>>(),
            [1, 13]
        );
    }
}
