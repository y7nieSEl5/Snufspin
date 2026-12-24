//! Two adjacent bounce-centred shots on one clock. Loaded inside two_arc_ode.
use super::*;
use serde_json::{Value, json};
use std::io::{self, BufRead};

#[derive(Deserialize)]
struct Pair {
    shots: [Case; 2],
    hit_s: f64,
    // Zero freezes the event. Otherwise constrain it to the unobserved interval.
    radius_s: f64,
    rescue: bool,
    times: [Vec<f64>; 2],
    #[serde(default)]
    anchors: [Vec<Anchor>; 2],
}

#[derive(Deserialize)]
struct Anchor {
    time_s: f64,
    depth_m: f64,
    sigma_m: f64,
}

// Substitute for the midpoint residual only when an explicit anchor set
// is supplied. All arms use identical independently fitted starting points.
fn residual(p: &Problem, a: Impact, anchors: &[Anchor], out: &mut Vec<f64>) {
    p.residual(a, out, true);
    if !anchors.is_empty() {
        out.pop();
        for q in anchors {
            let depth = p.cameras[0].distance(sample(a, q.time_s).position_m);
            out.push((depth - q.depth_m) / q.sigma_m);
        }
    }
}

fn sample(a: Impact, t: f64) -> FlightState {
    let dt = t - a.time_s;
    aero().integrate(if dt < 0. { a.incoming() } else { a.outgoing() }, dt)
}

fn describe(a: Impact, times: &[f64]) -> Value {
    let path: Vec<_> = times.iter().map(|&t| sample(a, t).position_m).collect();
    json!({"params":a.physical(),"path":path})
}

fn start(p: &Problem, c: &Case, fit: Option<&Fit>) -> (Params, [(f64, f64); DIM]) {
    let Some(f) = fit else {
        return p.seed_and_bounds(&c.seed);
    };
    p.seed_and_bounds(&Seed {
        time_s: f.time_s,
        landing_xy_m: [f.contact_m[0], f.contact_m[1]],
        incoming_velocity_m_s: f.incoming_velocity_m_s,
        outgoing_velocity_m_s: Some(f.outgoing_velocity_m_s),
        spin_rad_s: f.impact.spin_rad_s,
        depth_m: c.seed.depth_m,
    })
}

fn supported(p: &Problem, a: Impact) -> bool {
    let Some((pre, post)) = p.states(a) else {
        return false;
    };
    [(&p.incoming, pre), (&p.outgoing, post)]
        .into_iter()
        .all(|(obs, states)| {
            let good = obs
                .iter()
                .zip(states)
                .filter(|&(&o, s)| sample_output(p, s, o).residual_px <= 8.)
                .count();
            5 * good >= 3 * obs.len()
        })
}

fn solve(pair: &Pair, fits: &[Result<Fit, &'static str>; 2]) -> Result<Value, &'static str> {
    let [left, right] = &pair.shots;
    let weak = pair.rescue && matches!(fits[0], Err("insufficient_two_arc_support"));
    if !weak {
        fits[0].as_ref().map_err(|e| *e)?;
    }
    fits[1].as_ref().map_err(|e| *e)?;
    let a = Problem::with_minimum(left, if weak { 2 } else { 4 })?;
    let b = Problem::new(right)?;
    if left.views.len() != 1
        || right.views.len() != 1
        || json!(left.views[0].camera) != json!(right.views[0].camera)
    {
        return Err("camera_mismatch");
    }
    let (x, bx) = start(&a, left, fits[0].as_ref().ok());
    let (y, by) = start(&b, right, fits[1].as_ref().ok());
    optimize_pair(pair, &a, &b, [(x, bx), (y, by)], weak, None)
}

type Start = (Params, [(f64, f64); DIM]);

fn optimize_pair(
    pair: &Pair,
    a: &Problem,
    b: &Problem,
    starts: [Start; 2],
    weak: bool,
    player: Option<[f64; 2]>,
) -> Result<Value, &'static str> {
    let [left, right] = &pair.shots;
    let [(x, bx), (y, by)] = starts;
    let mut init = [x, y].concat();
    let mut bounds = [bx, by].concat();
    let t = pair.hit_s;
    let lo = (t - pair.radius_s).max(left.views[0].outgoing.last().unwrap().time_s);
    let hi = (t + pair.radius_s).min(right.views[0].incoming[0].time_s);
    if lo > hi || hi - a.earliest_bounce > 1.5 || b.latest_bounce - lo > 2.5 {
        return Err("invalid_hit_window");
    }
    if pair.radius_s > 0. {
        init.push(t.clamp(lo, hi));
        bounds.push((lo, hi));
    }
    let unpack = |v: &[f64]| {
        (
            Impact::from_ratios(&v[..DIM]),
            Impact::from_ratios(&v[DIM..2 * DIM]),
            v.get(2 * DIM).copied().unwrap_or(t),
        )
    };
    let result = minimize(init, &bounds, |v, out| {
        let (l, r, h) = unpack(v);
        residual(a, l, &pair.anchors[0], out);
        // residual() resizes its buffer on invalid states, so isolate each block.
        let mut other = vec![];
        residual(b, r, &pair.anchors[1], &mut other);
        out.extend(other);
        let u = sample(l, h).position_m;
        let w = sample(r, h).position_m;
        for k in 0..3 {
            out.push((u[k] - w[k]) / 0.06);
        }
        if let Some(xy) = player {
            for k in 0..2 {
                out.push(((u[k] + w[k]) * 0.5 - xy[k]) / 1.2);
            }
        }
        if pair.radius_s > 0. {
            out.push((h - t) / (pair.radius_s / 2.));
        }
    })
    .ok_or("no_solution")?;
    let (l, r, h) = unpack(&result.x);
    if !supported(a, l) || !supported(b, r) {
        return Err("reprojection_support");
    }
    let u = sample(l, h).position_m;
    let w = sample(r, h).position_m;
    let gap = (0..3).map(|k| (u[k] - w[k]).powi(2)).sum::<f64>().sqrt();
    if !gap.is_finite()
        || gap > 0.24
        || ![u, w].iter().all(|p| (BALL_RADIUS_M..=4.).contains(&p[2]))
    {
        return Err("contact_guard");
    }
    if let Some(xy) = player {
        let reach = ((u[0] + w[0]) * 0.5 - xy[0]).hypot((u[1] + w[1]) * 0.5 - xy[1]);
        if reach > 2.5 {
            return Err("player_reach");
        }
    }
    Ok(
        json!({"cost":result.cost,"contact_m":u,"hit_s":h,"gap_m":gap,"rescued":weak,
        "shots":[describe(l,&pair.times[0]),describe(r,&pair.times[1])]}),
    )
}

// Same sparse seed, support and bounds as the rescue arm, without a neighbour.
fn sparse_control(pair: &Pair) -> Result<Value, &'static str> {
    let left = &pair.shots[0];
    let p = Problem::with_minimum(left, 2)?;
    let (x, bounds) = p.seed_and_bounds(&left.seed);
    let solution = minimize(x.to_vec(), &bounds, |v, out| {
        p.residual(Impact::from_ratios(v), out, true)
    })
    .ok_or("no_solution")?;
    let a = Impact::from_ratios(&solution.x);
    if !supported(&p, a) {
        return Err("reprojection_support");
    }
    Ok(describe(a, &pair.times[0]))
}

fn anchored(c: &Case, times: &[f64], sets: Vec<Vec<Anchor>>) -> Result<Value, &'static str> {
    let p = Problem::new(c)?;
    let base = fit(c)?;
    let (x, bounds) = start(&p, c, Some(&base));
    let mut rows = vec![];
    for anchors in sets {
        let best = minimize(x.to_vec(), &bounds, |v, out| {
            residual(&p, Impact::from_ratios(v), &anchors, out)
        });
        let value = best
            .map(|r| Impact::from_ratios(&r.x))
            .filter(|&a| supported(&p, a))
            .map(|a| describe(a, times));
        rows.push(value);
    }
    Ok(json!({"fits":rows}))
}

pub(crate) fn run() -> Result<()> {
    for line in io::stdin().lock().lines() {
        let v: Value = serde_json::from_str(&line?)?;
        if let Some(params) = v.get("simulate") {
            let x: Params = serde_json::from_value(params.clone())?;
            let times: Vec<f64> = serde_json::from_value(v["times"].clone())?;
            println!("{}", describe(Impact::from_physical(&x), &times));
            continue;
        }
        if let Some(sets) = v.get("anchor_sets") {
            let case: Case = serde_json::from_value(v["case"].clone())?;
            let times: Vec<f64> = serde_json::from_value(v["times"].clone())?;
            println!(
                "{}",
                anchored(&case, &times, serde_json::from_value(sets.clone())?)
                    .unwrap_or_else(|e| json!({"error":e}))
            );
            continue;
        }
        if let Some(case) = v.get("single") {
            let c: Case = serde_json::from_value(case.clone())?;
            let times: Vec<f64> = serde_json::from_value(v["times"].clone())?;
            println!(
                "{}",
                single(&c, &times).unwrap_or_else(|e| json!({"error":e}))
            );
            continue;
        }
        if let Some(player) = v.get("player") {
            let xy: [f64; 2] = serde_json::from_value(player.clone())?;
            let pair: Pair = serde_json::from_value(v)?;
            println!(
                "{}",
                split(&pair, xy).unwrap_or_else(|e| json!({"error":e}))
            );
            continue;
        }
        let pair: Pair = serde_json::from_value(v)?;
        let fits = pair.shots.each_ref().map(fit);
        let independent: Vec<_> = fits
            .iter()
            .zip(&pair.times)
            .map(|(f, t)| match f {
                Ok(f) => describe(f.impact, t),
                Err(e) => json!({"error":e}),
            })
            .collect();
        let control = pair
            .rescue
            .then(|| sparse_control(&pair).unwrap_or_else(|e| json!({"error":e})));
        let joint = solve(&pair, &fits).unwrap_or_else(|e| json!({"error":e}));
        println!(
            "{}",
            json!({"independent":independent,"joint":joint,"control":control})
        );
    }
    Ok(())
}

// Segmentation trials must fit the same full window. Keep the original
// support rules around impact but do not silently truncate later evidence.
fn complete(c: &Case) -> Result<Problem, &'static str> {
    if c.views.len() != 1 {
        return Err("expected_single_view");
    }
    let mut p = Problem::with_minimum(c, 2)?;
    let v = &c.views[0];
    if p.incoming.len() != v.incoming.len()
        || v.outgoing.iter().any(|q| q.confidence < MIN_CONFIDENCE)
    {
        return Err("filtered_measurement");
    }
    if v.outgoing.last().unwrap().time_s - v.incoming[0].time_s > 3.5 {
        return Err("long_window");
    }
    p.outgoing = v
        .outgoing
        .iter()
        .map(|&pixel| Measurement { view: 0, pixel })
        .collect();
    Ok(p)
}

// A single long arc can have a poor geometric seed when a hit is missing.
// Try a higher vertical speed and lower horizontal speeds to keep the
// backward integration finite. Rank starts on training residuals alone.
fn initialize(p: &Problem, c: &Case) -> Result<(Start, f64), &'static str> {
    let (seed, bounds) = p.seed_and_bounds(&c.seed);
    let before = seed[0] - p.incoming.last().unwrap().pixel.time_s;
    let after = p.outgoing.last().unwrap().pixel.time_s - seed[0];
    let mut attempts = vec![seed];
    if p.states(Impact::from_ratios(&seed)).is_none() {
        for factor in [0.8, 0.45, 0.2] {
            let mut x = seed;
            x[3] *= factor;
            x[4] *= factor;
            x[5] = -(6.5 * before.max(after / 0.74)).clamp(1., 35.);
            x[6..].copy_from_slice(&[0.72, 0., 0.74, 0., 0.]);
            attempts.push(x);
        }
    }
    let best = attempts
        .into_iter()
        .filter(|x| p.states(Impact::from_ratios(x)).is_some())
        .filter_map(|x| {
            minimize(x.to_vec(), &bounds, |v, out| {
                p.residual(Impact::from_ratios(v), out, true)
            })
        })
        .filter(|r| p.states(Impact::from_ratios(&r.x)).is_some())
        .min_by(|x, y| x.cost.total_cmp(&y.cost))
        .ok_or("no_physical_start")?;
    Ok(((best.x.try_into().unwrap(), bounds), best.cost))
}

fn single(c: &Case, times: &[f64]) -> Result<Value, &'static str> {
    let p = complete(c)?;
    let ((x, _), cost) = initialize(&p, c)?;
    let a = Impact::from_ratios(&x);
    // Keep poor fits as competitors. Only a supported fit can authorize a merge.
    Ok(json!({"shot":describe(a,times),"cost":cost,"supported":supported(&p,a)}))
}

fn split(pair: &Pair, xy: [f64; 2]) -> Result<Value, &'static str> {
    let [l, r] = &pair.shots;
    let a = complete(l)?;
    let b = complete(r)?;
    if json!(l.views[0].camera) != json!(r.views[0].camera) {
        return Err("camera_mismatch");
    }
    let starts = [initialize(&a, l)?.0, initialize(&b, r)?.0];
    optimize_pair(pair, &a, &b, starts, false, Some(xy))
}
