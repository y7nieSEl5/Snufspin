# Player tracking on the reviewed CalTennis clips

The [player commands](../../../README.md#track-and-review-players) use the same three 3,596-frame excerpts as the [full review](README.md). The pilot used published CalTennis cameras resized to the decoded grid with the half-pixel convention from [pilot.py](pilot.py), YOLO11m pose at 1920 with batches of 12, and CUDA FP16 on A100. A second crop of the distant court helps when the net crosses small players. The detector received video and camera geometry only. The tracker was developed with visual inspection of these clips. Treat these as diagnostic examples. No pose or tagger weights were trained here.

## Coverage

Each count is the number of frames with at least one visible slot on that half. Frame counts include pauses. The two-slot Mar 9 row reuses the detections with the doubles capacity.

| Clip | Slots per half | Camera end | Near | Far | Measured ball tokens |
| --- | ---: | --- | ---: | ---: | ---: |
| Mar 4 | 2 | near | 3,596 | 3,470 | 1,307 |
| Oct 2 | 1 | far | 3,407 | 3,595 | 1,832 |
| Mar 9 | 1 | near | 2,568 | 3,505 | 2,071 |
| Mar 9 diagnostic | 2 | near | 2,568 | 3,587 | 2,071 |

On Mar 4 all four slots were visible together in 2,134 frames. On Mar 9 two far players were tracked simultaneously in 3,190 frames, including all 26 marked contact frames. Review frames 1,080 and 2,350 for the two players with rackets. A single far slot can switch between them or omit the person returning the ball. Keep both for this clip. The near player was missing in 1,028 frames and clipped in 856 more. At 16 of the 26 marked hits the near slot was missing or clipped, counting contacts by either side.

There are no reviewed player coordinates or identity labels here. These counts measure output availability. They cannot establish metric position accuracy, rates of identity swaps or hit-tagging improvement.

## Interpreting positions

The tracker projects the midpoint of both ankles when both score at least 0.5 and have usable pixels. A full camera lets it intersect the ray at an assumed ankle height of 9 cm, then take the XY of the point vertically below it on the court. A plane-only mapping uses the ground directly. The correction reduces the geometric bias of treating ankles as shoes at low viewing angles. Jumps, raised feet, lens errors and low camera angles still amplify depth error. Weak or cropped ankles use the box bottom. A box within 1% of the short image dimension of an edge (minimum 2 px) is flagged as clipped.

The envelope extends 5 m behind the baselines and 1.5 m beyond the doubles sidelines. This allows players to return deep and wide shots. A bystander inside that area may still be selected. Assignment uses motion, relative box height, confidence and an internal torso color sample. A missed detection produces an empty observation. No positions or joints are filled across a gap.

Only unclipped ankle observations contribute to the three court zones or foot speed. Zone time is the elapsed presentation time between consecutive usable observations, classified by their midpoint. The net zone ends at the service line. Foot speed compares median positions over the first and last 100 ms of a window of up to 300 ms on either side, requiring at least 250 ms of continuous observations. Gaps over 150 ms split runs. Median speed uses the valid frame estimates. All summaries cover the full clip, so live-play stats require restricting them to rally intervals.

## Contact evidence

Each measured ball point keeps its original frame, timestamp and pixel. Wrist and box proximity use exp(-2d/h), where h is the detected box height and d is pixel distance to the closest confident wrist or the box. Wrist peak speed is in box heights per second. It uses same-wrist differences at 35–100 ms spacing within ±80 ms of the token, split at weak joints or missing observations. Normalized position uses the native calibrated axes, including values outside the painted rectangle. Missing values must be masked downstream. The current 35-feature Rust checkpoint does not consume this export.

For each marked contact, [player_audit.py](player_audit.py) takes the largest wrist proximity over both sides and measured detections within ±100 ms. Ten of 63 hits had no measured ball in that window. With two slots on Mar 9 the other 53 hits had median peak 0.569. The four net contacts had median 0.299, with a maximum of 0.521 at Oct 2 frame 3,172. A cutoff above that maximum would also reject 19 of the 53 measured hits. With one Mar 9 slot the corresponding count is 21. These are retrospective comparisons of marked events. No proposed filter was applied to predicted hits.

To reproduce, place each clip's players.json and context.json under its clip name (mar4, oct2 or mar9). Save the extra Mar 9 doubles run as players-two-slots.json and context-two-slots.json. Generate that context with the matching two-slot sidecar. From the repository root run

```sh
python benchmarks/trajectory/rally-tagger/player_audit.py outputs/players
python benchmarks/trajectory/rally-tagger/player_audit.py outputs/players --two-slots mar9
```
