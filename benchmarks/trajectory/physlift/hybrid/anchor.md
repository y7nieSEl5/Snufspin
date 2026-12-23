# Competing tracklets with a continuous anchor

The revised model passed the tripod gate with **96 matches from 99 calls on 105 hits**. It matched one more hit and made five fewer extra calls than the selected path alone. The two models used separate thresholds chosen on T1–T3. At the common .55 threshold the anchored model also improved both recall and precision.

| P2/P3 model | Threshold | Matches | Extra | Missed | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|
| Historical v5b-real | .55 | 94 | 20 | 11 | 85.84% | 87.15% |
| Previous competing | .79 | 86 | 14 | 19 | 83.90% | 84.34% |
| Selected | .88 | 95 | 8 | 10 | 91.35% | 89.49% |
| Anchored competing | .86 | 96 | 3 | 9 | **94.12%** | **94.01%** |
| Selected | .55 | 96 | 17 | 9 | 88.07% | 89.49% |
| Anchored competing | .55 | 98 | 12 | 7 | 91.16% | 94.01% |

The calibrated model recovered one additional hit on P2, where all 48 calls matched. On P3 it recovered one hit and lost another, matching 48 of 51 calls. Preserving access to the selected path cannot guarantee identical decisions. Both clips come from one repeatedly reviewed session. The joint change does not isolate the effects of the detector pool, source augmentation or anchor.

## What changed

* [Detection](dense.py) uses the [2×2 step-2 configuration](../ball_pool/tile_trial.md). It takes up to six local maxima per tile at heatmap probability ≥.15, preserving peak coordinates and assigning component mass where available. The threshold applies before mass substitution. Merging uses 7 px suppression. [Track assembly](tracks.py) rejects stale tile caches and never reads the separate weak-peak stream.
* All 29 clips contributed 75,993 full, 129,171 tiled and 3,428 zoom observations after deduplication. Removing 59,615 weak peaks and lowering the tiled floor together increased the pool from 173,331 to 208,592 observations. The new linker output contained 55,973 tracklets.
* [Training](compete.py) samples the source channel independently per synthetic or stereo track on each draw. Full, tiled, zoom and masked have equal probability. Masking uses zero, the full-frame encoding. Distractors receive the same augmentation as positives so the randomization itself does not encode identity. Real sources stay unchanged.
* [AnchoredPathNet](path_net.py) processes one continuous row through a frozen copy of the selected model. The row bypasses fragment dropout and the cross-tracklet softmax. A learned per-event weight blends its logits with the competing decoder's logits. Both the blend and fragment predictions receive event supervision. The original association loss still applies to the fragments. The anchor sees the full clip at inference. Synthetic anchors include the noisy simulated measurements before clutter overlay, including incorrect detections. Stereo anchors use single-view measurements.

## Checks and replay

The [original protocol](parity.md) still applies to seeds 801 and 802, 800 adaptation steps, 180 ms suppression and one-to-one matching within 100 ms. Select the threshold on T1–T3 only. The new calibration F1 was 86.63%. Neither calibration nor tripod clips enter gradient updates. The selected-path rerun reproduced the original results. Both anchors reproduced all five reference probability streams exactly, and their parameters remained identical to the selected checkpoints after adaptation.

Use [parity.sh](parity.sh) with a fresh scratch directory and the archived inputs described in the original protocol. The measured run overlapped independent preparation jobs and used the same training and scoring commands. All 15 unit tests passed. The input checks covered 29 real clips, 768 hybrid examples and 244 stereo views. Only aggregate results are retained. Production inference is unchanged.
