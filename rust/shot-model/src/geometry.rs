use anyhow::{Result, ensure};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub type Vec3 = [f32; 3];
pub const WIDTH: f32 = 1920.0;
pub const HEIGHT: f32 = 1088.0;
const COURT_LENGTH: f32 = 23.77;
const COURT_WIDTH: f32 = 10.97;

pub fn turn_point(p: Vec3) -> Vec3 {
    [COURT_LENGTH - p[0], COURT_WIDTH - p[1], p[2]]
}

pub fn turn_direction(v: Vec3) -> Vec3 {
    [-v[0], -v[1], v[2]]
}

pub fn mirror_point(p: Vec3) -> Vec3 {
    [p[0], COURT_WIDTH - p[1], p[2]]
}

pub fn mirror_direction(v: Vec3) -> Vec3 {
    [v[0], -v[1], v[2]]
}

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}

pub fn scale(a: Vec3, k: f32) -> Vec3 {
    a.map(|v| v * k)
}

pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

fn unit(a: Vec3) -> Vec3 {
    scale(a, 1.0 / norm(a))
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Camera {
    pub position_m: Vec3,
    pub world_to_camera: [Vec3; 3],
    pub focal_px: [f32; 2],
    pub principal_px: [f32; 2],
    pub image_size_px: [f32; 2],
}

impl Camera {
    pub fn ground_distance(&self, ray: Vec3) -> Option<f32> {
        if ray[2] >= -1.0e-5 {
            return None;
        }
        let distance = -self.position_m[2] / ray[2];
        (distance.is_finite() && distance > 0.).then_some(distance)
    }

    pub fn opposite_end(&self) -> bool {
        // Canonical rays look toward decreasing X. A sideline tripod can
        // cross the net plane without changing which baseline it faces.
        let [x, y, _] = self.world_to_camera[2];
        x > 0. || (x == 0. && y > 0.)
    }

    pub fn half_turn(&self) -> Self {
        Self {
            position_m: turn_point(self.position_m),
            world_to_camera: self.world_to_camera.map(turn_direction),
            ..self.clone()
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.position_m
                .iter()
                .chain(&self.principal_px)
                .all(|x| x.is_finite())
                && self
                    .focal_px
                    .iter()
                    .chain(&self.image_size_px)
                    .all(|x| x.is_finite() && *x > 0.0),
            "camera requires finite geometry, positive focal lengths and a positive image size"
        );
        let [r, d, f] = self.world_to_camera;
        ensure!(
            r.into_iter().chain(d).chain(f).all(f32::is_finite)
                && [r, d, f]
                    .into_iter()
                    .all(|axis| (norm(axis) - 1.0).abs() < 0.002)
                && (dot(cross(r, d), f) - 1.0).abs() < 0.002,
            "camera orientation must be a proper orthonormal rotation"
        );
        Ok(())
    }

    pub fn ray(&self, pixel: [f32; 2]) -> Vec3 {
        let q = [
            (pixel[0] - self.principal_px[0]) / self.focal_px[0],
            (pixel[1] - self.principal_px[1]) / self.focal_px[1],
            1.0,
        ];
        unit(std::array::from_fn(|axis| {
            q.iter()
                .enumerate()
                .map(|(i, x)| x * self.world_to_camera[i][axis])
                .sum()
        }))
    }

    pub fn project(&self, position: Vec3) -> Option<[f32; 2]> {
        let xyz = sub(position, self.position_m);
        let q = self.world_to_camera.map(|row| dot(row, xyz));
        if q[2] <= 0.01 {
            return None;
        }
        let p = std::array::from_fn(|i| q[i] / q[2] * self.focal_px[i] + self.principal_px[i]);
        self.contains(p).then_some(p)
    }

    pub fn contains(&self, p: [f32; 2]) -> bool {
        (0..2).all(|i| p[i] >= 0.0 && p[i] < self.image_size_px[i])
    }
}

pub(crate) fn look_at(position: Vec3, aim: Vec3, focal: f32) -> Camera {
    let forward = unit(sub(aim, position));
    let right = unit(cross(forward, [0.0, 0.0, 1.0]));
    Camera {
        position_m: position,
        world_to_camera: [right, cross(forward, right), forward],
        focal_px: [focal; 2],
        principal_px: [WIDTH / 2.0, HEIGHT / 2.0],
        image_size_px: [WIDTH, HEIGHT],
    }
}

/// Three regions viewed from behind the positive X baseline, looking into the court.
pub fn camera_pair(
    region: usize,
    held_out: bool,
    perturb: bool,
    rng: &mut impl Rng,
) -> (Camera, Camera) {
    let y = [1.1, 5.485, 9.87][region];
    let (position, aim, focal) = if held_out {
        ([31.35, y + 0.35, 2.72], [11.1, 5.15, 0.72], 1660.0)
    } else {
        (
            [
                rng.random_range(27.7..30.8),
                y + rng.random_range(-1.15..1.15),
                rng.random_range(1.65..2.65),
            ],
            [
                rng.random_range(10.0..13.4),
                rng.random_range(4.65..6.32),
                rng.random_range(0.40..1.45),
            ],
            rng.random_range(1480.0..1810.0),
        )
    };
    calibrated_pair(position, aim, focal, perturb, rng)
}

/// Oblique placements beyond either sideline at the positive X end.
pub fn oblique_camera_pair(
    region: usize,
    held_out: bool,
    perturb: bool,
    rng: &mut impl Rng,
) -> (Camera, Camera) {
    let (position, aim, focal) = if held_out {
        (
            [[30.4, -4.6, 1.55], [31.8, 15.5, 2.35], [29.0, 18.0, 3.05]][region],
            [11.7, 5.0, 1.0],
            [1720., 1510., 1860.][region],
        )
    } else {
        let offset = rng.random_range(1.25..9.5);
        let left = region == 0 || (region == 1 && rng.random_bool(0.5));
        (
            [
                COURT_LENGTH + rng.random_range(3.5..10.3),
                if left { -offset } else { COURT_WIDTH + offset },
                rng.random_range(1.35..3.8),
            ],
            [
                rng.random_range(10.0..14.0),
                rng.random_range(4.0..7.0),
                rng.random_range(0.55..1.6),
            ],
            rng.random_range(1350.0..2100.0),
        )
    };
    calibrated_pair(position, aim, focal, perturb, rng)
}

fn calibrated_pair(
    position: Vec3,
    aim: Vec3,
    focal: f32,
    perturb: bool,
    rng: &mut impl Rng,
) -> (Camera, Camera) {
    let reference = look_at(position, aim, focal);
    let estimate = if perturb {
        look_at(
            add(
                position,
                std::array::from_fn(|_| rng.random_range(-0.12..0.12)),
            ),
            add(aim, std::array::from_fn(|_| rng.random_range(-0.10..0.10))),
            focal * rng.random_range(0.975..1.025),
        )
    } else {
        reference.clone()
    };
    (reference, estimate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn net_plane_does_not_flip_half_court_views() {
        for x in [
            COURT_LENGTH / 2. - 0.01,
            COURT_LENGTH / 2.,
            COURT_LENGTH / 2. + 0.01,
        ] {
            for y in [-3.4, 14.] {
                for target in [4., 20., x] {
                    let c = look_at([x, y, 1.7], [target, 5.5, 1.], 1750.);
                    assert_eq!(c.opposite_end(), target > x || (target == x && y < 0.));
                    assert_ne!(c.opposite_end(), c.half_turn().opposite_end());
                }
            }
        }
    }

    #[test]
    fn opposite_court_labels_preserve_pixels_and_rotate_rays() {
        let camera = look_at([29.5, 1.2, 2.3], [11.0, 5.0, 0.9], 1700.0);
        let point = [10.0, 5.0, 2.0];
        let pixel = camera.project(point).unwrap();
        let turned = camera.half_turn();
        let turned_pixel = turned.project(turn_point(point)).unwrap();
        assert!((pixel[0] - turned_pixel[0]).abs() < 0.0002);
        assert!((pixel[1] - turned_pixel[1]).abs() < 0.0002);
        assert!(norm(sub(turned.ray(pixel), turn_direction(camera.ray(pixel)))) < 1e-6);
        assert!(turned.opposite_end() && !camera.opposite_end());
    }
}
