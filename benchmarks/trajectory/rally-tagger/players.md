# Player tracking on the reviewed CalTennis clips

The [player commands](../../../README.md#track-and-review-players) use the same three 3,596-frame excerpts as the [full review](README.md). The pilot used published CalTennis cameras resized to the decoded grid with the half-pixel convention from [pilot.py](pilot.py), YOLO11m pose at 1920 with batches of 12, and CUDA FP16 on A100. A second crop of the distant court helps when the net crosses small players. The detector received video and camera geometry only. The tracker was developed with visual inspection of these clips. Treat these as diagnostic examples. No pose or tagger weights were trained here.

## Coverage

The following counts come from the original tracking run. Each count is the number of frames with at least one visible slot on that half. Frame counts include pauses. The two-slot Mar 9 row reuses the detections with the doubles capacity.

| Clip | Slots per half | Camera end | Near | Far | Measured ball tokens |
| --- | ---: | --- | ---: | ---: | ---: |
| Mar 4 | 2 | near | 3,596 | 3,470 | 1,307 |
| Oct 2 | 1 | far | 3,407 | 3,595 | 1,832 |
| Mar 9 | 1 | near | 2,568 | 3,505 | 2,071 |
| Mar 9 diagnostic | 2 | near | 2,568 | 3,587 | 2,071 |

On Mar 4 all four slots were visible together in 2,134 frames. On Mar 9 two far players were tracked simultaneously in 3,190 frames, including all 26 marked contact frames. Review frames 1,080 and 2,350 for the two players with rackets. A single far slot can switch between them or omit the person returning the ball. Keep both for this clip. The near player was missing in 1,028 frames and clipped in 856 more. At 16 of the 26 marked hits the near slot was missing or clipped, counting contacts by either side.

There are no reviewed player coordinates or identity labels here. These counts measure output availability. They cannot establish metric position accuracy, rates of identity swaps or hit-tagging improvement.

## Interpreting positions

The tracker projects the midpoint of both ankles when both score at least 0.5 and have usable pixels. A full camera lets it intersect the ray at an assumed ankle height of 9 cm, then take the XY of the point vertically below it on the court. A plane-only mapping uses the ground directly. The correction reduces the geometric bias of treating ankles as shoes at low viewing angles. Jumps, raised feet, lens errors and low camera angles still amplify depth error. For a bottom-cut box and two hips with confidence of at least 0.5, the tracker intersects the hip midpoint ray at 0.95 m and reports the court point below it as `hips`. Other weak or cropped ankles use the box bottom. Hips and box estimates are excluded from zone and speed summaries. A box within 1% of the short image dimension of an edge (minimum 2 px) is flagged as clipped.

The envelope extends 5 m behind the baselines and 1.5 m beyond the doubles sidelines. This allows players to return deep and wide shots. A bystander inside that area may still be selected. Assignment uses motion, relative box height, confidence and an internal torso color sample. A missed detection produces an empty observation. No positions or joints are filled across a gap.

Only unclipped ankle observations contribute to the three court zones or foot speed. Zone time is the elapsed presentation time between consecutive usable observations, classified by their midpoint. The net zone ends at the service line. Foot speed compares median positions over the first and last 100 ms of a window of up to 300 ms on either side, requiring at least 250 ms of continuous observations. Gaps over 150 ms split runs. Median speed uses the valid frame estimates. All summaries cover the full clip, so live-play stats require restricting them to rally intervals.

## Full-body scale and the rally token

Wrist and box proximity use exp(-2d/h) with d in source pixels. Unclipped players use box height h. For clipped players with ankle or hip depth, project a 1.75 m vertical segment through the calibrated camera at the player's XY. For an unreliable foot estimate, prefer three times the distance between the shoulder and hip midpoints when all four joint confidences reach 0.5. A plane-only mapping also uses that torso estimate. If the torso is unavailable, use the projected height when possible. The visible box height is a lower bound and the last fallback. A projected height based on the box bottom still has uncertain depth.

Wrist speed uses the average of the two endpoint scales, in body heights per second. It uses same-wrist differences at 35–100 ms spacing within ±80 ms of the token, split at weak joints or missing observations. Clipped poses and box-based foot estimates still have no normalized position or foot speed in the token.

Mar 9's 856 clipped near frames were all side clips. Their median estimated scale was 1.076 times the box height. The median wrist peak over the 432 clipped near tokens with a valid peak changed from 0.709 to 0.684 heights/s. Oct 2 had 457 bottom clips with median scale ratio 1.149. The upper tail includes partial torsos with very little of the body visible. Of 61 Oct 2 frames with ratios above two, ten had ball measurements and none of those ten had a confident wrist for that player.

Context JSON schema 2 preserves the per-slot arrays for inspection. Each sample also contains `players.near` and `players.far`. Pooling considers only visible slots, selecting the highest available wrist proximity. Box proximity breaks ties and selects the player if no wrist is usable. Remaining ties use the other selected fields in column order. Slot order and IDs never decide a tie. The selected player's attributes stay together. The maximum swing cue and visibility flags cover the entire side.

| Zero-based Rust columns | Meaning |
| --- | --- |
| 0–34 | Same ray, timing and ground-plane features as the ball-only model |
| 35–43 | Near side |
| 44–52 | Far side |
| 53–54 | Signed ray elevation in radians, 5% image-border flag |

Each side contributes `any_visible`, `any_clipped`, `wrist_proximity`, `box_proximity`, `wrist_peak_heights_s`, `foot_speed_m_s`, `x_normalized`, `y_normalized`, `max_wrist_peak_heights_s`, in that order. Position uses the calibrated axes divided by 23.77 and 10.97 m, allowing runoff. A missing side encodes as nine zeros. A null measurement on a visible side encodes as −1, outside the permitted ranges. Missing pose never removes a ball token.

For an undistorted pinhole clip, `player-context` with a ball track produces one JSONL-compatible row for `infer-rallies`. Use `--rally-id mar4` to set the clip ID, which otherwise defaults to the video hash. Cameras with distortion or only a court homography export `camera: null` and require compatible pinhole inputs for Rust. Source pixels remain unchanged.

Rust checkpoint schemas 1 and 2 read the original 35 columns. Use `train-rallies DATASET CHECKPOINT --player-context` to train schema 3 with all 55 columns. This requires the named `players` summaries on every labeled training and validation sample. The existing procedural generator still emits ball-only rows. At inference, schema 3 also accepts missing pose with both sides zeroed and computes missing elevation and border directly from camera and pixel. The training and reload check used six synthetic training rows and two synthetic validation rows with artificial player features for one epoch. It tests data flow only. Neither the frozen v2 nor v3 model was retrained.

## Contact evidence

For each marked contact, [player_audit.py](player_audit.py) takes the largest wrist proximity over both sides and measured detections within ±100 ms. Ten of 63 hits had no measured ball in that window. With two slots on Mar 9 the other 53 hits had median peak 0.569. The four net contacts had median 0.299, with a maximum of 0.521 at Oct 2 frame 3,172. A cutoff above that maximum would also reject 19 of the 53 measured hits. With one Mar 9 slot the corresponding count is 21. These are retrospective comparisons of marked events. No proposed filter was applied to predicted hits.

To reproduce, place each clip's players.json and context.json under its clip name (mar4, oct2 or mar9). Save the extra Mar 9 doubles run as players-two-slots.json and context-two-slots.json. Generate that context with the matching two-slot sidecar. From the repository root run

```sh
python benchmarks/trajectory/rally-tagger/player_audit.py outputs/players
python benchmarks/trajectory/rally-tagger/player_audit.py outputs/players --two-slots mar9
```

## Six-clip tracking review

The three pilot videos were replayed from the original detections. Auto selected 2+2 for Mar 4, 1+1 for Oct 2, and 1+2 for Mar 9. Oct 2 uses hip projection on 287 frames of the camera-side player. Compared with the original box-bottom estimates on those frames, the median absolute change in court depth was 0.30 m. All 287 were already detected before the fix. This measures the size of the correction without a surveyed ground reference.

Three additional 24-second excerpts use dates and camera angles from [the split manifest](caltennis-split.jsonl). Pose ran on an A100. The clips were used for qualitative review only, and the test split was left untouched.

| Clip | Manifest split | Start in source | Angle | Auto slots |
| --- | --- | ---: | --- | --- |
| Feb 27 | reserve | 900 s | Northwest corner | 1+1 |
| Mar 6 | reserve | 740 s | Northeast corner | 2+2 |
| Mar 18 | validation | 475 s | Southeast corner | 2+2 |

Use the read-only player view to step through each clip. Keep an eye on whether slot colors stay with the same people as players cross or disappear. Check for boxes assigned to other people within the expanded court envelope and minimap moves without corresponding motion in the video.

The viewer flags depth changes of 0.75 m or more within 100 ms and box-center changes of at least 0.6 player box heights within 250 ms. It shows up to eight separated timestamps per clip, prioritizing large changes. These are screening thresholds for review. They do not measure metric position accuracy or identity-swap rates. Start with Mar 18 at 7.875 s. F1’s hip barely moves in the image, but the detected box loses the lower legs and the switch from ankles to box bottom moves the court dot by 10.3 m in depth. This is a separate failure from clipping at the image bottom. Mar 6 at 10.360 s shows a 5.6 m depth jump in N1 from an ankle estimate that changes for one frame. The clip review does not yet establish how often bystanders take a slot or how often IDs swap.
