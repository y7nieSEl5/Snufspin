# RGB downtime benchmark

This comparison uses the same three complete, roughly 60-second CalTennis excerpts as the frozen review. The only labels in [review.json](review.json) are inclusive downtime frame ranges. They come from the review at `70a179f` (SHA-256 `7a20ca30acfb0c7d2d1cdcd824f22000ee3a009b916338a155879c17c5dc7e04`). The branch starts at `4044862`, before the rally tagger. The stock runs use only the uncut RGB videos. The additional RallyClip run uses calibrated player poses. All checkpoints and decoder settings were frozen before the comparison.

The [E2E-Spot event and v3 filtering follow-up](spot-events.md) scores native event times and replays the frozen v3 calls through the 008 activity mask.

The [released T-DEED and F3ED benchmark](rgb-spotters.md) compares their native events and v3 activity gates on the same review.

## Results

The three reviews span **123.91 s of play and 56.08 s of downtime**. E2E-Spot 008 with its high-recall foreground export and ±1.5 s windows kept 116.62 s of play and removed 40.19 s of downtime. This setting preserved a majority of all ten live intervals, but missed every pause on Oct 2. RallyClip removed almost all downtime by also cutting 77.61 s of play.

| Method | Play kept | Downtime removed | Live intervals passed | Pauses passed |
| --- | ---: | ---: | ---: | ---: |
| RallyClip v0.8.0 | 37.4% | 98.7% | 2/10 | 8/9 |
| RallyClip v0.8.0 with calibrated poses | 56.5% | 82.6% | 5/10 | 5/9 |
| E2E-Spot 002, top class | 13.4% | 100.0% | 0/10 | 9/9 |
| E2E-Spot 008, top class | 11.7% | 93.6% | 0/10 | 8/9 |
| E2E-Spot 002, high recall | 91.8% | 54.6% | 10/10 | 3/9 |
| E2E-Spot 008, high recall | 94.1% | 71.7% | 10/10 | 5/9 |

All E2E-Spot rows above use ±1.5 s. The smaller ±1 s window for 008 high recall kept 88.0% of play and removed 79.0% of downtime. Increasing it to ±2 s kept 97.4% and removed 66.0%. The [scores](scores.csv) cover every clip, radius and foreground rule. A method that discards everything would remove 100% of downtime and keep 0% of play.

![Timeline of manual play intervals and the vision-only cuts](timeline.png)

### RallyClip with calibrated player tracks

The calibrated poses recovered 23.74 s of live play. They also kept an extra 9.04 s of downtime. Both long pauses disappeared completely, but the Mar 9 output contained only 4.65 s of play. The temporal head still struggled with that view even when both players had observations.

| Clip | Samples with near / far / both | Play kept, original → calibrated | Downtime removed, original → calibrated | Calibrated live intervals (s) |
| --- | ---: | ---: | ---: | --- |
| Mar 4 | 300 / 289 / 289 | 19.8% → 56.5% | 100% → 89.3% | 0.38–8.71, 43.58–51.35 |
| Oct 2 | 299 / 285 / 284 | 77.5% → 98.3% | 86.9% → 0% | 0.38–59.45 |
| Mar 9 | 214 / 293 / 207 | 0% → 9.6% | 100% → 100% | 4.34–9.00 |

Each clip contributed 300 samples. Slot counts use camera-relative near and far. The following checks use raw activity scores before smoothing, merging and duration filtering. The decoder uses a 0.5 threshold on the smoothed series.

- **Mar 4.** The head scored all 147 samples inside the 29.48 s pause below 0.5. It scored all 23 samples in the opening pause at least 0.5. The output preserved 91.8% of the first stretch of play and 46.9% of the second.
- **Oct 2.** The head scored 24 of 28 downtime samples at least 0.5. All three pauses fell inside the single retained interval.
- **Mar 9.** After the first 10 s, 106 live samples had both players assigned. Their median activity score was 0.030 and their maximum was 0.484. All four live spans fell below majority coverage. The alternative two-slot tracker export also yielded an empty interval list under both far-partner preferences.

The adapter reads the YOLO11m COCO poses from the `player-tracker` exports at `f36ae59`. The tracker used CalTennis calibration and was developed with visual inspection of these clips. This comparison measures the whole pose substitution, including detector, court filtering and assignment. The original RallyClip and E2E-Spot runs use the video alone.

The adapter samples the first frame at or after each 0.2 s tick, scales source pixels from 1920×1088 into the artifact's 1920×1080 grid, and passes boxes, joint locations, joint confidences and detector scores through the released 290-feature builder, scaler, ONNX model and hybrid decoder. Missing observations use RallyClip's absent-slot representation. Oct 2's camera faces the opposite end, so its calibrated far half supplies the foreground slot. Each original video hash, full presentation clock and sample selection was checked. A separate replay through the upstream engine reproduced all three activity traces and decoded intervals exactly.

**Doubles sensitivity.** The head accepts one person per side. Among visible candidates on Mar 4, the primary run chose the foreground box with the lowest bottom edge in the image. On the far side it chose the player closest to the net among candidates within 1 m of the smallest lateral distance to the center line. As a control, each of the four possible partner pairs received priority in a separate run, falling back to the other partner during absences. Preferences 1/1, 1/2, 2/1 and 2/2 kept 57.4%, 86.0%, 56.5% and 57.2% of play respectively. All removed 89.2–89.3% of downtime. The aggregate uses the preselected geometric rule.

### What happened in the original RGB runs?

- **Mar 4, 9.08–38.56 s.** E2E-Spot 008 high recall cut 25.82 of 29.48 s (87.6%). It retained 79.1% of play across the clip. RallyClip cut the whole pause, but its only retained segment was 48.92–53.09 s.
- **Mar 9, 23.62–34.33 s.** The same E2E-Spot estimate cut 6.44 of 10.71 s (60.2%) and kept 97.7% of the clip's play. RallyClip returned an empty list.
- **Oct 2.** E2E-Spot 008 high recall kept 96.7% of play and all 5.61 s of pauses. RallyClip kept 0.41–43.27 s, cutting the final two stretches of play entirely.

### Original RallyClip pose availability

A second pass observed the upstream near/far assignments after court filtering. All three full-precision interval lists reproduced exactly. Each clip had 300 samples at 5 Hz.

| Clip | Near assigned | Far assigned | Both assigned | Peak activity score |
| --- | ---: | ---: | ---: | ---: |
| Mar 4 | 16 | 0 | 0 | 0.987 |
| Oct 2 | 299 | 289 | 288 | 0.999 |
| Mar 9 | 0 | 0 | 0 | 0.061 |

The low side views provided almost no assigned poses to the temporal model. The trace measures assignments after filtering, so it cannot tell whether raw pose detection or player selection caused each absence. The release also merges short gaps and applies a four-second minimum after merging. Because the three clips come from different scenes, these checks do not isolate camera angle as a cause. The results support testing the high-recall RGB baseline on additional recordings before using it to discard footage.

## Protocol

- **RallyClip** uses the v0.8.0 release artifact with its own pose extraction, court detection, sampling and interval postprocessing. Score the exported live intervals directly.
- **E2E-Spot** predicts discrete events. Evaluate the two published RGB tennis checkpoints separately. Follow upstream's 224-pixel height, aspect ratio, JPEG extraction, center crop and 50% overlapping 100-frame inference windows. Sample every second frame of these 59.93–59.94 fps clips to match the roughly 30 fps tennis training cadence. Preserve the source presentation timestamps.
- Treat any non-background argmax as evidence of activity, irrespective of event type. For the primary E2E-Spot estimate, keep the union of ±1.5 s around those frames. Also report ±1 s and ±2 s, and separately show the upstream high-recall threshold (any foreground class ≥0.01). The time windows are a benchmark convention. The original model outputs discrete events. Both rules and all radii were specified before scoring.
- Report the fraction of annotated live seconds kept and downtime seconds removed separately, pooled across the three clips. A contiguous labeled span passes when more than half its duration agrees. Time is measured on the original presentation clock with exclusive end times. Keep both the per-clip and the per-interval results, including the long Mar 4 and Mar 9 pauses.

## Sources and licenses

- [RallyClip source at 312ced8](https://github.com/iroblesrazzaq/RallyClip/tree/312ced8d39f63c6a7c309a3d14601533ba9513e1) contains the [GNU AGPL v3 license](https://github.com/iroblesrazzaq/RallyClip/blob/312ced8d39f63c6a7c309a3d14601533ba9513e1/LICENSE). The [release bundle](https://github.com/iroblesrazzaq/RallyClip/releases/tag/artifact-rallyclip_v0.8.0) includes the court model, YOLOv8n pose exports and temporal model. All seven files matched the pinned SHA256SUMS.
- [E2E-Spot source at edec420](https://github.com/jhong93/spot/tree/edec4201471beed631bed374bd0b95fcdc8a2f4f) carries a [BSD three-clause license](https://github.com/jhong93/spot/blob/edec4201471beed631bed374bd0b95fcdc8a2f4f/LICENSE). The [separate checkpoint repository](https://github.com/jhong93/e2e-spot-models/tree/10d07a4fb01f2eb76785e15552e5648bf0793509) did not contain a license file at that revision. The runner verifies the SHA-256 of each RGB checkpoint.

These are external benchmark runs. No third-party implementation, weights or footage are redistributed here. Check model and dependency terms before bundling anything. No external checkpoint was trained or selected by this project on the review. We cannot independently establish every upstream model's training provenance.

## Reproduction

Use the Python standard library to rescore the committed [intervals](intervals.json) without videos, checkpoints or a GPU. The file records seconds on the original presentation clock. The pose tests use NumPy and the optional chart uses Matplotlib.

~~~sh
tools="$PWD/benchmarks/trajectory/vision-downtime"
python "$tools/score.py" | cmp - "$tools/scores.csv"
python "$tools/score.py" --details
python -m unittest discover -s "$tools"
python "$tools/plot.py"
~~~

For the calibrated comparison, set `PLAYERS` to the parent of the three `CLIP/players.json` exports from `player-tracker`. The optional `mar9/players-two-slots.json` enables the extra Mar 9 control. The adapter can run independently once the pinned RallyClip checkout, dependencies and verified artifact are available. It writes scores and partner controls to `runs/calibrated.json`.

For fresh Linux inference, set `PILOT` to the parent of `mar4/clean.mp4`, `oct2/clean.mp4` and `mar9/clean.mp4`. Use a new scratch directory and the absolute `tools` path above. The measured run used Python 3.10.21, FFprobe, ONNX Runtime CPU 1.23.2 and PyTorch 2.9.1+cu130 with torchvision 0.24.1+cu130 on an A100. Start with that PyTorch pair installed in a virtual environment. The tested combination uses modern Torch and an older timm for the original RegNet module layout.

~~~sh
python -m pip install numpy==2.2.6 opencv-python-headless==4.14.0.94 av==17.1.0 \
    onnxruntime==1.23.2 timm==0.6.13 matplotlib==3.10.7 tabulate==0.10.0 \
    tomli flask flask-cors tqdm
git clone https://github.com/iroblesrazzaq/RallyClip.git rallyclip
git -C rallyclip checkout --detach 312ced8d39f63c6a7c309a3d14601533ba9513e1
python rallyclip/scripts/fetch_artifact.py
bash "$tools/run_rallyclip.sh" rallyclip "$PILOT" runs/rallyclip
TRACE=1 bash "$tools/run_rallyclip.sh" rallyclip "$PILOT" runs/pose-check

git clone https://github.com/jhong93/spot.git spot
git -C spot checkout --detach edec4201471beed631bed374bd0b95fcdc8a2f4f
base=https://raw.githubusercontent.com/jhong93/e2e-spot-models/10d07a4fb01f2eb76785e15552e5648bf0793509
for pair in 002:040 008:041; do
    dir=tennis_rny${pair%:*}gsm_gru_rgb
    mkdir -p "models/$dir"
    for file in config.json checkpoint_${pair#*:}.pt; do
        curl -fLsS "$base/$dir/$file" -o "models/$dir/$file"
    done
done
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
    python "$tools/run_spot.py" spot models "$PILOT" runs/spot
python "$tools/run_poses.py" rallyclip "$PLAYERS" --check-pairs > runs/calibrated.json
python "$tools/collect.py" "$PILOT" runs --poses runs/calibrated.json > runs/intervals.json
python "$tools/score.py" runs/intervals.json > runs/scores.csv
python "$tools/score.py" runs/intervals.json --details > runs/details.csv
~~~

`run_spot.py` skips the redundant ImageNet initialization, loads each full state dict strictly and supplies an empty label vector for the upstream evaluator. The trained weights, inference transforms and window averaging are unchanged. `collect.py` verifies source hashes and frame counts, checks all 1,798 per-frame probability vectors per clip and model against the native foreground exports, and maps frame i to source PTS at frame 2i. The nine downtime intervals and three end times matched the original scoring snapshot. The optional trace stores one near/far Boolean pair per sampled frame in the `slots` array and the pre-decoding activity in `activity`.
