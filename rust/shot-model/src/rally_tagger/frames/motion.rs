use crate::geometry::{Vec3, dot, norm, sub};

const SCALES: [f32; 3] = [0.1, 0.2, 0.4];
const SIDE_WIDTH: usize = 8;
const SCALE_WIDTH: usize = 2 * SIDE_WIDTH + 4;
pub(super) const WIDTH: usize = SCALES.len() * SCALE_WIDTH;

struct Fit {
    position: Vec3,
    velocity: Vec3,
    rms: f32,
}

fn fit(data: &[(f32, Vec3)], time: f32, scale: f32) -> Option<Fit> {
    if data.len() < 2 || data.last()?.0 - data.first()?.0 < 0.012 {
        return None;
    }
    // Median pairwise slopes give the reweighted regression a robust starting
    // point even when an outlier occurs at the first or last observation.
    let median = |values: &mut [f32]| {
        let mid = values.len() / 2;
        values.select_nth_unstable_by(mid, f32::total_cmp);
        if values.len() % 2 == 0 {
            0.5 * (values[mid]
                + values[..mid]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max))
        } else {
            values[mid]
        }
    };
    // Limit the number of pairs at high FPS, retaining evenly spaced samples.
    let step = data.len().div_ceil(12);
    let seed: Vec<_> = data.iter().step_by(step).collect();
    let mut velocity = std::array::from_fn(|k| {
        let mut slopes = Vec::new();
        for (i, &&(a, x)) in seed.iter().enumerate() {
            for &&(b, y) in &seed[i + 1..] {
                slopes.push((y[k] - x[k]) / (b - a));
            }
        }
        median(&mut slopes)
    });
    let mut position = std::array::from_fn(|k| {
        let mut intercepts: Vec<_> = data
            .iter()
            .map(|(t, x)| x[k] - (t - time) * velocity[k])
            .collect();
        median(&mut intercepts)
    });
    let residual = |t: f32, ray: Vec3, a: Vec3, b: Vec3| {
        norm(std::array::from_fn(|k| ray[k] - a[k] - (t - time) * b[k]))
    };
    for _ in 0..2 {
        let errors: Vec<_> = data
            .iter()
            .map(|&(t, x)| residual(t, x, position, velocity))
            .collect();
        let cutoff = (1.5 * median(&mut errors.clone())).clamp(0.001, 0.006);
        let mut m = [0.; 3];
        let mut sy = [0.; 3];
        let mut sxy = [0.; 3];
        for (&(t, x), error) in data.iter().zip(errors) {
            let u = (t - time) / scale;
            let w = (1. - 0.5 * u.abs()) * (cutoff / error.max(cutoff));
            m[0] += w;
            m[1] += w * u;
            m[2] += w * u * u;
            for k in 0..3 {
                sy[k] += w * x[k];
                sxy[k] += w * u * x[k];
            }
        }
        let det = m[0] * m[2] - m[1] * m[1];
        if det <= 1e-9 {
            return None;
        }
        position = std::array::from_fn(|k| (m[2] * sy[k] - m[1] * sxy[k]) / det);
        velocity = std::array::from_fn(|k| (m[0] * sxy[k] - m[1] * sy[k]) / (det * scale));
    }
    let rms = (data
        .iter()
        .map(|&(t, x)| residual(t, x, position, velocity).powi(2))
        .sum::<f32>()
        / data.len() as f32)
        .sqrt();
    Some(Fit {
        position,
        velocity,
        rms,
    })
}

pub(super) fn append(row: &mut Vec<f32>, rays: &[(f32, Vec3)], time: f32) {
    let before = rays.partition_point(|&(t, _)| t < time - 1e-5);
    let after = rays.partition_point(|&(t, _)| t <= time + 1e-5);
    for scale in SCALES {
        let incoming = &rays[rays.partition_point(|&(t, _)| t < time - scale).min(before)..before];
        let outgoing = &rays[after..rays.partition_point(|&(t, _)| t <= time + scale).max(after)];
        let mut fits = [None, None];
        for (i, (side, closest)) in [(incoming, incoming.last()), (outgoing, outgoing.first())]
            .into_iter()
            .enumerate()
        {
            let fit = fit(side, time, scale);
            let span = side
                .last()
                .zip(side.first())
                .map_or(0., |(a, b)| (a.0 - b.0) / scale);
            row.extend([
                (side.len() as f32).ln_1p(),
                closest.map_or(1., |&(t, _)| (t - time).abs() / scale),
                span,
                f32::from(fit.is_some()),
            ]);
            row.extend(
                fit.as_ref()
                    .map_or([0.; 3], |f| f.velocity.map(|x| x.clamp(-10., 10.))),
            );
            row.push(fit.as_ref().map_or(0., |f| (100. * f.rms).ln_1p()));
            fits[i] = fit;
        }
        if let [Some(a), Some(b)] = fits {
            let va = norm(a.velocity);
            let vb = norm(b.velocity);
            let direction = if va * vb > 1e-6 {
                (dot(a.velocity, b.velocity) / (va * vb)).clamp(-1., 1.)
            } else {
                0.
            };
            row.extend([
                1.,
                direction,
                vb.ln_1p() - va.ln_1p(),
                (100. * norm(sub(a.position, b.position))).ln_1p(),
            ]);
        } else {
            row.extend([0.; 4]);
        }
    }
}

// Corroborate an impact weakly. Missing support and high residuals contribute
// zero, since a behind-baseline image can hide large velocity changes.
pub(super) fn turn_evidence(rays: &[(f32, Vec3)], time: f32) -> f32 {
    let window = 0.2;
    let a = rays.partition_point(|&(t, _)| t < time - window);
    let b = rays.partition_point(|&(t, _)| t < time - 1e-5);
    let c = rays.partition_point(|&(t, _)| t <= time + 1e-5);
    let d = rays.partition_point(|&(t, _)| t <= time + window);
    if b - a < 3 || d - c < 3 {
        return 0.;
    }
    let (Some(incoming), Some(outgoing)) = (
        fit(&rays[a..b], time, window),
        fit(&rays[c..d], time, window),
    ) else {
        return 0.;
    };
    let speeds = norm(incoming.velocity) * norm(outgoing.velocity);
    if speeds < 0.005
        || incoming.rms.max(outgoing.rms) > 0.012
        || norm(sub(incoming.position, outgoing.position)) > 0.04
    {
        return 0.;
    }
    let cosine = (dot(incoming.velocity, outgoing.velocity) / speeds).clamp(-1., 1.);
    0.45 * (0.45 - cosine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolated_wrong_detection_preserves_motion() {
        let data: Vec<_> = (1..=10)
            .map(|i| {
                let t = -0.016 * i as f32;
                (t, [if i == 3 { 0.8 } else { t * 0.4 }, 0., 1.])
            })
            .rev()
            .collect();
        let f = fit(&data, 0., 0.2).unwrap();
        assert!((f.velocity[0] - 0.4).abs() < 0.06);
        assert!(f.position[0].abs() < 0.01 && f.rms > 0.15);
        assert!(fit(&data[..1], 0., 0.1).is_none());
    }
}
