//! Synthetic player tracks sampled through the same pinhole camera as the ball.
//! Only racket contacts guide the hitter. Ambient motion and missed swings do
//! not look at the ball observations or at point outcomes.

use super::{COURT_LENGTH_M, COURT_WIDTH_M, Event, Sample};
use crate::geometry::{Camera, Vec3, add, norm, scale, sub};
use crate::rally_tagger::players::{Players, Side};
use rand::Rng;
use std::{cmp::Ordering, ops::Range};

const LENGTH: f32 = COURT_LENGTH_M as f32;
const WIDTH: f32 = COURT_WIDTH_M as f32;

#[derive(Clone, Copy)]
struct Swing {
    time_s: f32,
    wrist_m: Vec3,
    travel_m: Vec3,
    width_s: f32,
}

impl Swing {
    fn offset(self, t: f32, rest: Vec3) -> Vec3 {
        let dt = t - self.time_s;
        let envelope = (-0.5 * (dt / 0.19).powi(2)).exp();
        let sweep = (dt / self.width_s).tanh();
        add(
            rest,
            scale(
                sub(add(self.wrist_m, scale(self.travel_m, sweep)), rest),
                envelope,
            ),
        )
    }
}

struct Contact {
    time_s: f32,
    aim: Vec3,
    lead_s: f32,
}

struct Player {
    home: Vec3,
    height: f32,
    direction: f32,
    hand: usize,
    pace: f32,
    run_speed: f32,
    walks: Vec<(f32, Vec3)>,
    contacts: Vec<Contact>,
    swings: Vec<Swing>,
}

impl Player {
    fn sample(far: bool, slot: usize, count: usize, end_s: f32, rng: &mut impl Rng) -> Self {
        let direction = if far { -1. } else { 1. };
        let baseline = if far { LENGTH } else { 0. };
        let y = if count == 1 {
            WIDTH / 2.
        } else {
            WIDTH * (0.28 + 0.44 * slot as f32)
        };
        let forward = if count == 2 && slot == 1 && rng.random_bool(0.65) {
            rng.random_range(5.0..9.0)
        } else {
            rng.random_range(-1.6..2.0)
        };
        let home = [
            baseline + direction * forward,
            y + rng.random_range(-0.9..0.9),
            0.,
        ];
        let height = rng.random_range(1.55..1.95);
        let mut walks = vec![(0., home)];
        let mut t = rng.random_range(1.0..4.0);
        while t <= end_s {
            let goal = if rng.random_bool(0.15) {
                // Some players approach the net during a point or a pause.
                [
                    LENGTH / 2. - direction * rng.random_range(1.2..4.0),
                    rng.random_range(2.0..WIDTH - 2.),
                    0.,
                ]
            } else if rng.random_bool(0.4) {
                walks.last().unwrap().1
            } else {
                [
                    home[0] + direction * rng.random_range(-1.1..1.5),
                    (home[1] + rng.random_range(-2.0..2.0)).clamp(-0.7, WIDTH + 0.7),
                    0.,
                ]
            };
            walks.push((t, goal));
            t += rng.random_range(1.6..5.0);
        }

        // These swings can occur during any phase. Vary their speed and height
        // so a fast wrist alone cannot be the definition of a hit.
        let mut swings = Vec::new();
        let mut swing_time = rng.random_range(0.3..12.0);
        while swing_time <= end_s {
            swings.push(Swing {
                time_s: swing_time,
                wrist_m: [
                    direction * rng.random_range(0.08..0.6),
                    rng.random_range(-0.55..0.55),
                    height * rng.random_range(0.53..1.12),
                ],
                travel_m: [
                    direction * rng.random_range(0.15..0.55),
                    rng.random_range(-0.45..0.45),
                    rng.random_range(-0.2..0.3),
                ],
                width_s: rng.random_range(0.033..0.105),
            });
            swing_time += rng.random_range(5.0..16.0);
        }

        Self {
            home,
            height,
            direction,
            hand: usize::from(rng.random_bool(0.8)),
            pace: rng.random_range(0.5..1.8),
            run_speed: rng.random_range(3.8..6.0),
            walks,
            contacts: Vec::new(),
            swings,
        }
    }

    fn contact(&mut self, event: &Event, rng: &mut impl Rng) {
        let ball = event.position_m.map(|x| x as f32);
        let time_s = event.time_s as f32;
        let serve = event.serve;
        let mut aim = [
            ball[0] - self.direction * rng.random_range(0.25..0.70),
            ball[1] + rng.random_range(-0.85..0.85),
            0.,
        ];
        aim[0] = if self.direction > 0. {
            aim[0].clamp(-4., LENGTH / 2. - 0.5)
        } else {
            aim[0].clamp(LENGTH / 2. + 0.5, LENGTH + 4.)
        };
        if serve {
            aim[0] = if self.direction > 0. {
                aim[0].min(-0.12)
            } else {
                aim[0].max(LENGTH + 0.12)
            };
        }
        aim[1] = aim[1].clamp(-1.8, WIDTH + 1.8);

        self.contacts.push(Contact {
            time_s,
            aim,
            lead_s: if serve {
                rng.random_range(2.0..3.2)
            } else {
                rng.random_range(1.1..2.65)
            },
        });
        // A subset of contacts have a weak or unobserved wrist cue.
        if rng.random_bool(0.13) {
            return;
        }
        let shoulder = [aim[0], aim[1], self.height * 0.80];
        let reach = rng.random_range(0.5..1.1);
        let delta = sub(ball, shoulder);
        let arm = scale(
            delta,
            (norm(delta) - reach).clamp(0.08, 0.80) / norm(delta).max(0.1),
        );
        let mut wrist = add(sub(shoulder, aim), arm);
        for value in &mut wrist {
            *value += rng.random_range(-0.12..0.12);
        }
        let power = if serve {
            1.2
        } else {
            rng.random_range(0.5..1.15)
        };
        self.swings.push(Swing {
            time_s: time_s + rng.random_range(-0.085..0.085),
            wrist_m: wrist,
            travel_m: [
                self.direction * rng.random_range(0.21..0.48) * power,
                rng.random_range(-0.4..0.4) * power,
                rng.random_range(-0.2..0.32) * power,
            ],
            width_s: rng.random_range(0.033..0.09),
        });
    }

    fn goal(&self, t: f32) -> (Vec3, f32) {
        let next = self.contacts.partition_point(|c| c.time_s + 0.14 < t);
        if let Some(c) = self.contacts.get(next).filter(|c| t >= c.time_s - c.lead_s) {
            return (c.aim, self.run_speed);
        }
        let i = self.walks.partition_point(|(start, _)| *start <= t);
        (self.walks[i - 1].1, self.pace)
    }

    fn wrist(&self, t: f32, hand: usize) -> Vec3 {
        let rest = [
            0.17 * self.direction,
            if hand == 0 { -0.24 } else { 0.24 },
            self.height * 0.63,
        ];
        if hand == self.hand {
            let i = self.swings.partition_point(|s| s.time_s < t - 0.38);
            if let Some(s) = self.swings[i..]
                .iter()
                .take_while(|s| s.time_s <= t + 0.38)
                .min_by(|a, b| (a.time_s - t).abs().total_cmp(&(b.time_s - t).abs()))
            {
                return s.offset(t, rest);
            }
        }
        add(rest, [0., 0., 0.035 * (7. * t + hand as f32).sin()])
    }
}

fn step(position: Vec3, goal: Vec3, speed: f32, dt: f32) -> Vec3 {
    let d = sub(goal, position);
    let distance = norm(d);
    if distance <= speed * dt {
        goal
    } else {
        add(position, scale(d, speed * dt / distance))
    }
}

fn gaps(end_s: f32, rng: &mut impl Rng) -> Vec<Range<f32>> {
    let mut spans = Vec::new();
    let mut start = rng.random_range(0.2..6.0);
    while start < end_s {
        let end = start + rng.random_range(0.07..0.70);
        spans.push(start..end);
        start = end + rng.random_range(1.6..8.0);
    }
    spans
}

#[derive(Clone, Copy)]
struct Pose {
    bounds: [[f32; 2]; 2],
    height_px: f32,
    clipped: bool,
    wrists: [Option<[f32; 2]>; 2],
    foot: Vec3,
    foot_speed: Option<f32>,
    wrist_peak: Option<f32>,
}

fn detect_box(camera: &Camera, foot: Vec3, height: f32) -> Option<([[f32; 2]; 2], f32, bool)> {
    let right = camera.world_to_camera[0];
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for bias in [-0.28, 0.28] {
        for z in [0., height] {
            let p = [foot[0] + bias * right[0], foot[1] + bias * right[1], z];
            let uv = camera.project_unclipped(p)?;
            for i in 0..2 {
                lo[i] = lo[i].min(uv[i]);
                hi[i] = hi[i].max(uv[i]);
            }
        }
    }
    let box_height = hi[1] - lo[1];
    let box_width = hi[0] - lo[0];
    let mut clipped = false;
    for i in 0..2 {
        clipped |= lo[i] < 0. || hi[i] > camera.image_size_px[i];
        lo[i] = lo[i].max(0.);
        hi[i] = hi[i].min(camera.image_size_px[i]);
    }
    let visible_width = hi[0] - lo[0];
    let visible_height = hi[1] - lo[1];
    if visible_width < 3.
        || visible_height < 12.
        || visible_width * visible_height < 0.14 * box_width * box_height
    {
        return None;
    }
    Some(([lo, hi], box_height, clipped))
}

fn track(
    player: &Player,
    camera: &Camera,
    fps: u32,
    end_s: f32,
    rng: &mut impl Rng,
) -> Vec<Option<Pose>> {
    let dt = 1. / fps as f32;
    let pose_gaps = gaps(end_s, rng);
    let wrist_gaps = [gaps(end_s, rng), gaps(end_s, rng)];
    let hidden = |t, gaps: &[Range<f32>]| gaps.iter().any(|span| span.contains(&t));
    let n = (end_s / dt).ceil() as usize + 1;
    let mut poses = Vec::with_capacity(n);
    let mut foot = player.goal(0.).0;
    for i in 0..n {
        let t = i as f32 * dt;
        let (goal, speed) = player.goal(t);
        foot = step(foot, goal, speed, dt);
        poses.push(
            detect_box(camera, foot, player.height)
                .filter(|_| !hidden(t, &pose_gaps))
                .map(|(bounds, height_px, clipped)| Pose {
                    bounds,
                    height_px,
                    clipped,
                    foot,
                    foot_speed: None,
                    wrist_peak: None,
                    wrists: std::array::from_fn(|hand| {
                        if hidden(t, &wrist_gaps[hand]) {
                            return None;
                        }
                        let p = camera.project(add(foot, player.wrist(t, hand)))?;
                        let jitter = (height_px * 0.012).clamp(0.35, 3.0);
                        let noisy = p.map(|x| x + rng.random_range(-jitter..jitter));
                        camera.contains(noisy).then_some(noisy)
                    }),
                }),
        );
    }

    // Match the player sidecar's 35–100 ms difference and ±80 ms peak window.
    // A missing joint or body detection breaks the corresponding track.
    let gap = (0.035 / dt).ceil() as usize;
    let radius = (0.08 / dt).floor() as usize;
    for first in 0..n.saturating_sub(gap) {
        let stop = first + gap;
        if let [Some(a), Some(b)] = [poses[first], poses[stop]] {
            let span = &poses[first..=stop];
            let speed = span
                .iter()
                .all(|p| p.is_some_and(|p| !p.clipped))
                .then(|| norm(sub(b.foot, a.foot)) / (gap as f32 * dt));
            if let Some(mid) = &mut poses[(first + stop) / 2] {
                mid.foot_speed = speed;
            }
            for hand in 0..2 {
                if let [Some(u), Some(v)] = [a.wrists[hand], b.wrists[hand]]
                    && poses[first..=stop]
                        .iter()
                        .all(|p| p.is_some_and(|p| p.wrists[hand].is_some()))
                {
                    let speed = (u[0] - v[0]).hypot(u[1] - v[1])
                        / (0.5 * (a.height_px + b.height_px) * gap as f32 * dt);

                    // Also limit the window to the contiguous run for this wrist.
                    let lo = stop.saturating_sub(radius);
                    let hi = (first + radius).min(n - 1);
                    for index in (lo..first).rev() {
                        let Some(p) = &mut poses[index] else { break };
                        if p.wrists[hand].is_none() {
                            break;
                        }
                        p.wrist_peak = Some(p.wrist_peak.unwrap_or(0.).max(speed));
                    }
                    for p in poses[first..=stop].iter_mut().flatten() {
                        p.wrist_peak = Some(p.wrist_peak.unwrap_or(0.).max(speed));
                    }
                    for index in stop + 1..=hi {
                        let Some(p) = &mut poses[index] else { break };
                        if p.wrists[hand].is_none() {
                            break;
                        }
                        p.wrist_peak = Some(p.wrist_peak.unwrap_or(0.).max(speed));
                    }
                }
            }
        }
    }
    poses
}

fn pool(tracks: &[Vec<Option<Pose>>], frame: usize, ball: [f32; 2]) -> Side {
    let mut best = Side::default();
    let mut rank = [-1.; 6];
    let mut peak: Option<f32> = None;
    let mut clipped = false;
    for p in tracks.iter().filter_map(|track| track[frame]) {
        let [lo, hi] = p.bounds;
        let distance =
            std::array::from_fn::<_, 2, _>(|i| (lo[i] - ball[i]).max(ball[i] - hi[i]).max(0.));
        let box_proximity = (-2. * distance[0].hypot(distance[1]) / p.height_px).exp();
        let wrist_proximity = p
            .wrists
            .into_iter()
            .flatten()
            .map(|w| (-2. * (ball[0] - w[0]).hypot(ball[1] - w[1]) / p.height_px).exp())
            .max_by(f32::total_cmp);
        let x = (!p.clipped).then_some(p.foot[0] / LENGTH);
        let y = (!p.clipped).then_some(p.foot[1] / WIDTH);
        let candidate = [
            wrist_proximity,
            Some(box_proximity),
            p.wrist_peak,
            p.foot_speed,
            x,
            y,
        ]
        .map(|x| x.unwrap_or(-1.));
        let order = candidate
            .iter()
            .zip(rank)
            .map(|(a, b)| a.total_cmp(&b))
            .find(|&o| o != Ordering::Equal);
        if order == Some(Ordering::Greater) {
            rank = candidate;
            best = Side {
                any_visible: true,
                any_clipped: false,
                wrist_proximity,
                box_proximity: Some(box_proximity),
                wrist_peak_heights_s: p.wrist_peak,
                foot_speed_m_s: p.foot_speed,
                x_normalized: x,
                y_normalized: y,
                max_wrist_peak_heights_s: None,
            };
        }
        clipped |= p.clipped;
        peak = peak.into_iter().chain(p.wrist_peak).max_by(f32::total_cmp);
    }
    best.any_clipped = clipped;
    best.max_wrist_peak_heights_s = peak;
    best
}

pub(super) fn attach(
    camera: &Camera,
    fps: u32,
    events: &[Event],
    samples: &mut [Sample],
    rng: &mut impl Rng,
) {
    let Some(last) = samples.last() else { return };
    let end_s = last.time_s;
    // Include full-timeline loss and independent loss of either side.
    if rng.random_bool(0.10) {
        for sample in samples {
            sample.players = Some(Players::default());
        }
        return;
    }
    let counts = match rng.random_range(0..10) {
        0..=4 => [1, 1],
        5..=7 => [2, 2],
        8 => [1, 2],
        _ => [2, 1],
    };
    let tracks = counts
        .into_iter()
        .enumerate()
        .map(|(side, count)| {
            if rng.random_bool(0.22) {
                return Vec::new();
            }
            let far = side == 1;
            let mut players: Vec<_> = (0..count)
                .map(|i| Player::sample(far, i, count, end_s, rng))
                .collect();
            for event in events
                .iter()
                .filter(|e| e.kind == "hit" && (e.position_m[0] > f64::from(LENGTH) / 2.) == far)
            {
                let pos = event.position_m.map(|x| x as f32);
                let player = players
                    .iter_mut()
                    .min_by(|a, b| {
                        let distance = |p: &Player| {
                            let recent = p
                                .contacts
                                .last()
                                .filter(|c| event.time_s - f64::from(c.time_s) < 2.6);
                            norm(sub(pos, recent.map_or(p.home, |c| c.aim)))
                        };
                        distance(a).total_cmp(&distance(b))
                    })
                    .unwrap();
                player.contact(event, rng);
            }
            players
                .iter_mut()
                .map(|p| {
                    p.swings.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
                    track(p, camera, fps, end_s, rng)
                })
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    for s in samples {
        let frame = (s.time_s * fps as f32).round() as usize;
        s.players = Some(Players {
            near: pool(&tracks[0], frame, s.pixel),
            far: pool(&tracks[1], frame, s.pixel),
        });
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::look_at;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn changing_a_point_outcome_does_not_change_projected_players() {
        let camera = look_at([-7., 6., 2.], [10., 5., 1.], 950.);
        let mut events = [
            Event {
                time_s: 3.,
                position_m: [2., 4., 1.2],
                kind: "hit",
                serve: false,
                drop_shot: false,
            },
            Event {
                time_s: 3.5,
                position_m: [12., 5., 0.],
                kind: "bounce",
                serve: false,
                drop_shot: false,
            },
        ];
        let simulate = |events: &[Event]| {
            let mut samples: Vec<_> = (0..210)
                .map(|i| Sample {
                    time_s: i as f32 / 30.,
                    pixel: [965., 540.],
                    phase: "dead",
                    clean: false,
                    onset_offset_s: None,
                    players: None,
                })
                .collect();
            let mut rng = ChaCha8Rng::seed_from_u64(45);
            attach(&camera, 30, events, &mut samples, &mut rng);
            assert!(samples.iter().any(|s| {
                let players = s.players.as_ref().unwrap();
                players.near.any_visible || players.far.any_visible
            }));
            serde_json::to_vec(&samples).unwrap()
        };
        let bounce = simulate(&events);
        events[1].kind = "net";
        events[1].position_m = [12., 6., 0.8];
        assert_eq!(bounce, simulate(&events));
    }
}
