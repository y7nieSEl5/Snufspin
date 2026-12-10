use crate::{
    data::Detection,
    geometry::{Camera, Vec3, add, dot, scale, sub},
};

pub const WIDTH: usize = 22;
pub const COUPLED_WIDTH: usize = WIDTH + 4;
const MIN_CURVATURE_INTERVAL_S: f32 = 0.045;
const MAX_CURVATURE_INTERVAL_S: f32 = 0.20;

pub fn camera_position(camera: &Camera) -> Vec3 {
    let [x, y, z] = camera.position_m;
    [x / 30., y / 12., z / 4.]
}

fn curvature_neighbors(detections: &[Detection], i: usize) -> Option<(usize, usize)> {
    let time = detections[i].time_s;
    let left = detections[..i]
        .partition_point(|d| d.time_s <= time - MIN_CURVATURE_INTERVAL_S)
        .checked_sub(1)?;
    let right =
        i + 1 + detections[i + 1..].partition_point(|d| d.time_s < time + MIN_CURVATURE_INTERVAL_S);
    (time - detections[left].time_s <= MAX_CURVATURE_INTERVAL_S
        && detections.get(right)?.time_s - time <= MAX_CURVATURE_INTERVAL_S)
        .then_some((left, right))
}

pub fn token(detections: &[Detection], rays: &[Vec3], camera: &Camera, i: usize) -> [f32; WIDTH] {
    let mut features = [0.; WIDTH];
    let ray = rays[i];
    let time = detections[i].time_s;
    if i > 0 {
        let dt = time - detections[i - 1].time_s;
        features[..3].copy_from_slice(
            &scale(sub(ray, rays[i - 1]), 1. / dt.max(1.0e-6)).map(|x| x.clamp(-4., 4.)),
        );
        features[3] = (60. * dt).min(12.);
    }
    if let Some((left, right)) = curvature_neighbors(detections, i) {
        let dt_left = time - detections[left].time_s;
        let dt_right = detections[right].time_s - time;
        let before = scale(sub(ray, rays[left]), 1. / dt_left);
        let after = scale(sub(rays[right], ray), 1. / dt_right);
        let acceleration = scale(sub(after, before), 2. / (dt_left + dt_right));
        // Remove the ray and angular-motion components. The latter includes the
        // perspective term from changing range, which is parallel to ray velocity.
        let tangent = sub(acceleration, scale(ray, dot(acceleration, ray)));
        let velocity = scale(
            add(scale(before, dt_right), scale(after, dt_left)),
            1. / (dt_left + dt_right),
        );
        let velocity = sub(velocity, scale(ray, dot(velocity, ray)));
        let speed_squared = dot(velocity, velocity);
        if speed_squared > 1.0e-6 {
            let curvature = sub(
                tangent,
                scale(velocity, dot(tangent, velocity) / speed_squared),
            );
            features[4..7].copy_from_slice(&curvature.map(|x| (x / 8.).clamp(-4., 4.)));
            features[7] = 1.;
        }
    }
    if let Some(distance) = camera.ground_distance(ray) {
        features[8] = distance.min(120.) / 30.;
        features[9] = 1.;
    }
    features[10..13].copy_from_slice(&camera_position(camera));
    features[13..].copy_from_slice(camera.world_to_camera.as_flattened());
    features
}

/// Append the forward finite difference and its interval to the backward-ray features.
pub fn coupled_token(
    detections: &[Detection],
    rays: &[Vec3],
    camera: &Camera,
    i: usize,
) -> [f32; COUPLED_WIDTH] {
    let mut features = [0.0; COUPLED_WIDTH];
    features[..WIDTH].copy_from_slice(&token(detections, rays, camera, i));
    if let Some(next) = detections.get(i + 1) {
        let dt = next.time_s - detections[i].time_s;
        let velocity = scale(sub(rays[i + 1], rays[i]), dt.max(1e-6).recip());
        features[WIDTH..WIDTH + 3].copy_from_slice(&velocity.map(|v| v.clamp(-4., 4.)));
        features[WIDTH + 3] = (60. * dt).min(12.);
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{camera_pair, norm};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn ray_derivatives_use_actual_intervals_and_guard_the_horizon() {
        let camera = camera_pair(0, true, false, &mut ChaCha8Rng::seed_from_u64(1)).0;
        let detections = [0.00, 0.08, 0.19, 0.87].map(|time_s| Detection {
            time_s,
            pixel: [0.; 2],
        });
        let rays = detections.each_ref().map(|d| {
            let t = d.time_s * 0.4;
            [t.cos(), t.sin(), 0.]
        });
        let a = token(&detections, &rays, &camera, 1);
        let b = token(&detections, &rays, &camera, 2);
        let dc = scale(sub(rays[1], rays[0]), 1. / 0.08);
        assert!(norm(sub(a[..3].try_into().unwrap(), dc)) < 1e-6);
        let both = coupled_token(&detections, &rays, &camera, 1);
        let forward = scale(sub(rays[2], rays[1]), 1. / 0.11);
        assert!(norm(sub(both[WIDTH..WIDTH + 3].try_into().unwrap(), forward)) < 1e-6);
        assert_eq!(
            &coupled_token(&detections, &rays, &camera, 3)[WIDTH..],
            &[0.; 4]
        );
        assert_eq!(a[7], 1.);
        let curvature: Vec3 = a[4..7].try_into().unwrap();
        assert!(dot(curvature, rays[1]).abs() < 1e-6);
        assert!(norm(curvature) < 1e-6);
        assert_eq!(b[7], 0.);
        assert_eq!(&a[8..10], &[0., 0.]);
        assert_eq!(
            camera.ground_distance([0., 0., -1.]),
            Some(camera.position_m[2])
        );
        assert_eq!(camera.ground_distance([0., 0., 1.]), None);
    }
}
