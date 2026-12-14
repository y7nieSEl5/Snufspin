//! Activity truth is separate from observation phase. For example a toss is
//! part of the serve even though no outgoing shot has begun.
use super::*;

fn transport(pass: bool, clock: CaptureClock, rng: &mut impl Rng) -> Vec<Point> {
    let start = [rng.random_range(-1.5..=2.), rng.random_range(1.0..=10.), 1.];
    let reverse = rng.random_bool(0.5);
    let speed = if pass {
        rng.random_range(9.0..=16.)
    } else {
        rng.random_range(0.6..=2.1)
    };
    let state = FlightState {
        position_m: if reverse { mirror(start) } else { start },
        velocity_m_s: [
            if reverse { -speed } else { speed },
            rng.random_range(-0.8..0.8),
            if pass { rng.random_range(4.0..=8.) } else { 0. },
        ],
        spin_rad_s: [0.; 3],
    };
    if !pass {
        // A carried ball can produce a coherent track during retrieval.
        return (0..rng.random_range(clock.fps..=5 * clock.fps))
            .map(|i| {
                let time_s = clock.time(i as usize);
                let mut p = state;
                for j in 0..2 {
                    p.position_m[j] += time_s * p.velocity_m_s[j];
                }
                p.position_m[2] += 0.07 * (time_s * 11.).sin();
                Point { time_s, state: p }
            })
            .collect();
    }
    let aero = AeroParams::default();
    let mut launch = Point { time_s: 0., state };
    let mut path = Vec::new();
    for _ in 0..3 {
        let arc = trace_arc(
            aero,
            launch,
            launch.time_s + 3.,
            clock,
            next_frame(clock, launch.time_s),
        );
        if arc.intersects_net() {
            if let Some((before, drop)) = net_drop(arc, aero, clock) {
                path.extend_from_slice(before.exposures());
                path.extend_from_slice(drop.exposures());
            }
            break;
        }
        path.extend_from_slice(arc.exposures());
        if !arc.ends_at_contact {
            break;
        }
        let p = arc.end();
        launch = Point {
            time_s: p.time_s,
            state: BounceParams::default().bounce(p.state),
        };
    }
    path
}

pub(in crate::real_physics_data::rally) fn session(
    id: usize,
    noise: &Noise,
    varied: bool,
    rng: &mut impl Rng,
) -> Option<serde_json::Value> {
    let mode = if varied {
        Mode::Varied
    } else {
        Mode::Activities
    };
    let fps = if rng.random_bool(0.5) { 30 } else { 60 };
    let clock = CaptureClock {
        fps,
        phase_s: rng.random_range(0.00001..1. / f64::from(fps)),
    };
    let camera = sample_camera(rng.random_bool(0.1), 850.0..=1850.0, rng);
    let bg = Background::sample(&camera, rng);
    let points = if rng.random_bool(0.10) {
        0
    } else {
        rng.random_range(1..=4)
    };
    let mut states = Transitions::new();
    let mut events = Vec::new();
    let mut samples = Vec::new();
    let mut start = 0_f32;
    let step = 1. / fps as f32;
    for i in 0..=points {
        if points == 0 || (i > 0 && i < points) || rng.random_bool(0.65) {
            for _ in 0..rng.random_range(1..=3) {
                if rng.random_bool(0.5) {
                    states.push((start.into(), "idle"));
                    start = downtime(&mut samples, &camera, &bg, fps, start, rng);
                } else {
                    let pass = rng.random_bool(0.4);
                    let path = transport(pass, clock, rng);
                    if let Some(last) = path.last() {
                        states.push((start.into(), if pass { "pass" } else { "carry" }));
                        let mut visible = Vec::new();
                        append_samples(&mut visible, &path, &camera, "dead", rng);
                        noise.corrupt(&mut visible, &camera, fps, rng);
                        for mut s in visible {
                            s.time_s += start;
                            samples.push(s);
                        }
                        start += last.time_s as f32 + step;
                    }
                }
            }
        }
        if i == points {
            break;
        }
        let hits = rng.random_range(1..=12);
        let (marks, obs, transitions) =
            (0..200).find_map(|_| rally(hits, &camera, clock, Some(&bg), noise, mode, rng))?;
        states.extend(
            transitions
                .into_iter()
                .map(|(t, state)| (t + f64::from(start), state)),
        );
        for mut e in marks {
            e.time_s += f64::from(start);
            events.push(e);
        }
        for mut s in obs {
            s.time_s += start;
            samples.push(s);
        }
        start = (events.last()?.time_s as f32).max(samples.last().map_or(0., |s| s.time_s)) + step;
    }
    // Explicit duration keeps trailing no-detection time. No pose or ground
    // truth features are needed by the downstream activity classifier.
    Some(
        json!({"id":id,"camera":camera,"fps":fps,"states":states,"duration_s":start,
                "events":events,"samples":samples}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drops_land_short() {
        let mut rng = ChaCha8Rng::seed_from_u64(601);
        let noise = Noise::load().unwrap();
        let mut count = 0;
        for id in 0..32 {
            let row = session(id, &noise, true, &mut rng).unwrap();
            let marks = row["events"].as_array().unwrap();
            for (i, e) in marks.iter().enumerate() {
                if e["drop_shot"] != true {
                    continue;
                }
                assert_eq!(e["kind"], "hit");
                let bounce = &marks[i + 1];
                assert_eq!(bounce["kind"], "bounce");
                let x = bounce["position_m"][0].as_f64().unwrap() - COURT_LENGTH_M / 2.;
                assert!(
                    x.abs() <= 3.
                        && x * (e["position_m"][0].as_f64().unwrap() - COURT_LENGTH_M / 2.) < 0.
                );
                count += 1;
            }
        }
        assert!(count > 0);
    }

    #[test]
    fn activity_boundaries_and_second_bounces() {
        let mut rng = ChaCha8Rng::seed_from_u64(601);
        let noise = Noise::load().unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for id in 0..40 {
            let row = session(id, &noise, false, &mut rng).unwrap();
            let states: Vec<(f64, String)> = serde_json::from_value(row["states"].clone()).unwrap();
            assert_eq!(states[0].0, 0.);
            assert!(states.windows(2).all(|w| w[0].0 < w[1].0));
            assert!(states.last().unwrap().0 < row["duration_s"].as_f64().unwrap());
            let obs = row["samples"].as_array().unwrap();
            assert!(
                obs.windows(2)
                    .all(|w| w[0]["time_s"].as_f64() < w[1]["time_s"].as_f64())
            );
            let marks = row["events"].as_array().unwrap();
            for (j, (t, name)) in states.iter().enumerate() {
                seen.insert(name.clone());
                if name == "delayed_return" {
                    let k = marks
                        .iter()
                        .position(|e| e["time_s"].as_f64() == Some(*t))
                        .unwrap();
                    assert_eq!(marks[k - 1]["kind"], "bounce");
                    assert_eq!(marks[k]["kind"], "bounce");
                    assert_eq!(marks[k + 1]["kind"], "hit");
                    assert_eq!(marks[k + 1]["time_s"].as_f64(), Some(states[j + 1].0));
                }
            }
        }
        assert_eq!(seen.len(), 8);
    }
}
