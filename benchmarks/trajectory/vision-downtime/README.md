# RGB downtime benchmark

This comparison uses the same three complete, roughly 60-second CalTennis excerpts as the frozen review. The only labels in [review.json](review.json) are inclusive downtime frame ranges. They come from the review at `70a179f` (SHA-256 `7a20ca30acfb0c7d2d1cdcd824f22000ee3a009b916338a155879c17c5dc7e04`). The branch starts at `4044862`, before the rally tagger. Run both external projects on the uncut videos independently. No audio, ball tracks, hit labels, camera parameters, retraining or clip-specific thresholds enter inference.

## Protocol

- **RallyClip** uses the v0.8.0 release artifact with its own pose extraction, court detection, sampling and interval postprocessing. Score the exported live intervals directly.
- **E2E-Spot** predicts discrete events. Evaluate the two published RGB tennis checkpoints separately. Follow upstream's 224-pixel height, aspect ratio, JPEG extraction, center crop and 50% overlapping 100-frame inference windows. Sample every second frame of these 59.93–59.94 fps clips to match the roughly 30 fps tennis training cadence. Preserve the source presentation timestamps.
- Treat any non-background argmax as evidence of activity, irrespective of event type. For the primary E2E-Spot estimate, keep the union of ±1.5 s around those frames. Also report ±1 s and ±2 s, and separately show the upstream high-recall threshold (any foreground class ≥0.01). These are explicit conversions to time intervals, not native segmentation outputs. No selection on the reviewed clips.
- Report the fraction of annotated live seconds kept and downtime seconds removed separately, pooled across the three clips. A contiguous labeled span passes when more than half its duration agrees. Time is measured on the original presentation clock with exclusive end times. Keep both the per-clip and the per-interval results, including the long Mar 4 and Mar 9 pauses.
