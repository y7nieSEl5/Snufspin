//! Fixed-width player context from snufspin.player_context. Slot IDs and
//! unpooled keypoints never reach the network.
use super::{BALL_WIDTH, WIDTH};
use crate::{data::Detection, geometry::Camera};
use serde::{Deserialize, Serialize};

pub(super) const SIDE_WIDTH: usize = 9;

#[derive(Default, Deserialize, Serialize)]
pub(crate) struct Side {
    pub(crate) any_visible: bool,
    pub(crate) any_clipped: bool,
    pub(crate) wrist_proximity: Option<f32>,
    pub(crate) box_proximity: Option<f32>,
    pub(crate) wrist_peak_heights_s: Option<f32>,
    pub(crate) foot_speed_m_s: Option<f32>,
    pub(crate) x_normalized: Option<f32>,
    pub(crate) y_normalized: Option<f32>,
    pub(crate) max_wrist_peak_heights_s: Option<f32>,
}

impl Side {
    fn values(&self) -> [f32; SIDE_WIDTH] {
        if !self.any_visible {
            return [0.; SIDE_WIDTH];
        }
        // Unknown is distinct from zero speed, a distant wrist, or the
        // baseline. The court envelope keeps both normalized axes above -1.
        [
            1.,
            f32::from(self.any_clipped),
            self.wrist_proximity.unwrap_or(-1.),
            self.box_proximity.unwrap_or(-1.),
            self.wrist_peak_heights_s.unwrap_or(-1.),
            self.foot_speed_m_s.unwrap_or(-1.),
            self.x_normalized.unwrap_or(-1.),
            self.y_normalized.unwrap_or(-1.),
            self.max_wrist_peak_heights_s.unwrap_or(-1.),
        ]
    }
}

#[derive(Default, Deserialize, Serialize)]
pub(crate) struct Players {
    pub(crate) near: Side,
    pub(crate) far: Side,
}

#[derive(Deserialize)]
pub(super) struct Observation {
    #[serde(flatten)]
    pub(super) detection: Detection,
    players: Option<Players>,
    ray_elevation_rad: Option<f32>,
    ball_near_border: Option<bool>,
}

impl Observation {
    pub(super) fn has_players(&self) -> bool {
        self.players.is_some()
    }

    pub(super) fn append(&self, row: &mut [f32; WIDTH], camera: &Camera, ray_z: f32) {
        if let Some(players) = &self.players {
            for (i, side) in [&players.near, &players.far].into_iter().enumerate() {
                let start = BALL_WIDTH + i * SIDE_WIDTH;
                row[start..start + SIDE_WIDTH].copy_from_slice(&side.values());
            }
        }
        // Geometry stays observable through complete pose dropout, including
        // for old ball-only input rows that carry neither of these fields.
        row[WIDTH - 2] = self
            .ray_elevation_rad
            .unwrap_or_else(|| ray_z.clamp(-1., 1.).asin());
        row[WIDTH - 1] = f32::from(self.ball_near_border.unwrap_or_else(|| {
            self.detection
                .pixel
                .into_iter()
                .zip(camera.image_size_px)
                .any(|(x, extent)| x.min(extent - x) <= 0.05 * extent)
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::look_at;
    use crate::rally_tagger::{Sample, features};
    use serde_json::json;

    #[test]
    fn pooled_input_preserves_one_player_and_the_other_players_peak() {
        let camera = look_at([-6., 5., 2.], [12., 5., 0.], 1200.);
        let data = json!({
            "time_s": 0.1, "pixel": [800., 600.],
            "clean": true, "phase": "incoming_to_far", "onset_offset_s": null,
            "players": {
                "near": {
                    "any_visible": true, "any_clipped": true,
                    "wrist_proximity": 0.8, "box_proximity": 0.95,
                    "wrist_peak_heights_s": 2., "foot_speed_m_s": 0.,
                    "x_normalized": -0.1, "y_normalized": 0.5,
                    "max_wrist_peak_heights_s": 7.
                },
                "far": {
                    "any_visible": true, "any_clipped": false,
                    "wrist_proximity": null, "box_proximity": 0.1,
                    "foot_speed_m_s": 1.5
                }
            },
            "ray_elevation_rad": -0.25, "ball_near_border": true
        });
        let inference: Observation = serde_json::from_value(data.clone()).unwrap();
        let training: Sample = serde_json::from_value(data).unwrap();
        let input = |sample| features(&camera, std::iter::once(sample)).unwrap().rows[0];
        let row = input(&inference);
        assert_eq!(row, input(&training.observation));
        assert_eq!(row.len(), 55);
        assert_eq!(&row[35..44], &[1., 1., 0.8, 0.95, 2., 0., -0.1, 0.5, 7.]);
        assert_eq!(&row[44..53], &[1., 0., -1., 0.1, -1., 1.5, -1., -1., -1.]);
        assert_eq!(&row[53..], &[-0.25, 1.]);
    }

    #[test]
    fn missing_pose_keeps_signed_elevation_and_border() {
        let camera = look_at([-6., 5., 2.], [12., 5., 2.], 1200.);
        let samples: Vec<Observation> = serde_json::from_value(json!([
            {"time_s": 0., "pixel": [960., 10.]},
            {"time_s": 0.1, "pixel": [960., 750.], "players": {
                "near": {"any_visible": false, "any_clipped": false},
                "far": {"any_visible": false, "any_clipped": false}
            }}
        ]))
        .unwrap();
        let inputs = features(&camera, samples.iter()).unwrap();
        assert_eq!(inputs.rows.len(), 2);
        for row in &inputs.rows {
            assert_eq!(&row[35..53], &[0.; 18]);
        }
        assert!(inputs.rows[0][53] > 0. && inputs.rows[1][53] < 0.);
        assert_eq!(inputs.rows[0][54], 1.);
        assert_eq!(inputs.rows[1][54], 0.);
    }
}
