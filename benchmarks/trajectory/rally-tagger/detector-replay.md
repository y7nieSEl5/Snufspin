# Does RacketVision improve hit detection?

**Decision, December 19, 2026 — RacketVision dropped.** Keep WASB Tennis. Replacing it lost 23 net matches and added 17 extra calls with matched far-court crops. Pooling both detectors also regressed. A separate full-frame rescan raised recall from 86.4% to 87.7% with nine extras in both runs. All additional matches came from one indoor doubles recording, even when the second crop was included. That narrow gain does not justify running and maintaining another detector. The study did not measure latency.

The scripts, checkpoint reference and [per-clip counts](detector-results.csv) below are an archive of the failed adoption trial at `d5789ea`. Neither the replacement nor the supplementary pass is part of the pipeline or planned validation. Use the [WASB rescan](reacquire.md) as the development control. The [follow-up analysis](contact-prior-work.md#what-the-wasb-rescan-kept) examines its remaining misses.

## Paired hit replay

The 18 reviewed clips contain 34,037 frames and 154 scored hits. Each cell under a recording group is **matches / extra calls** at 100 ms, one-to-one. The tighter column counts matches at 50 ms. Gains and losses compare matched reference IDs to the first row. C4 is a subset of C.

| Detector and use | All | Gain / loss | Tight | C (64) | C4 (9) | B + U (90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WASB with zoom, original rescan** | **133 / 9** | 0 / 0 | 128 | 47 / 6 | 4 / 3 | 86 / 3 |
| WASB full frame only | 123 / 13 | 0 / 10 | 120 | 39 / 10 | 4 / 3 | 84 / 3 |
| RacketVision full frame only | 99 / 26 | 2 / 36 | 89 | 28 / 11 | 2 / 3 | 71 / 15 |
| RacketVision with zoom | 110 / 26 | 6 / 29 | 99 | 35 / 10 | 3 / 3 | 75 / 16 |
| Pool both sources and both zooms before association | 120 / 22 | 4 / 17 | 109 | 42 / 12 | 3 / 4 | 78 / 10 |
| Keep WASB calls, append separate RacketVision final calls | 135 / 20 | 2 / 0 | 130 | 49 / 8 | 4 / 3 | 86 / 12 |
| Keep WASB calls, rescan with full-frame RacketVision | 135 / 9 | 2 / 0 | 129 | 49 / 6 | 4 / 3 | 86 / 3 |
| Keep WASB calls, rescan with RacketVision and zoom | 136 / 10 | 3 / 0 | 131 | 50 / 7 | 4 / 3 | 86 / 3 |

The last two rows pair the original primary track and V5b output with independently linked RacketVision paths. The frozen selector checks the motion and ball proposals and preserves all prior calls. No new training, threshold changes or edits to the reconstruction track. The extra ball pass alone yielded the same 135 / 9 as the two passes together. Motion alone on that extra path reached 134 / 9. Repeating the original WASB rescan added nothing. A second pass using full-frame WASB without zoom added two extras and no matches.

Adding the RacketVision crop recovered another C2 serve at 43.594 s. The cropped track stays near the server while WASB briefly switches to the other side of the image. The crop also moved the first recovered serve inside 50 ms and added a C1 call at 59.203 s, 118 ms after a missed mark. Under the frozen scoring rule that remains a miss and an extra.

The original WASB primary samples and final call times reproduced exactly on all 18 clips. Use [adjusted C revision 86](independent-c.md), including the two C3 uncertainty masks and one C4 duplicate correction. Exclude B7 and V4. The original assisted labels may favor the earlier system. This is a development comparison on reviewed footage. The reviews cover hits only, so no within-rally shot-pair or downtime score is available.

[Per-clip counts](detector-results.csv) use `wasb`, `full`, `rv`, `zoom`, `pool` and `both` for the original WASB configuration, full-frame WASB, full-frame RacketVision, RacketVision with zoom, pooled full frames plus WASB zoom, and pooled full frames plus both zooms. Prefix `aux_` uses that source for an additional rescan of frozen WASB calls. `union` merges final hits with WASB priority at 450 ms. The suffixes `_raw` and `_refined` report V5b peaks and the selector before rescanning.

## What the tracks show

We visually checked the two extra matches and one missed hit on C4. The coordinates below are in the 1920 × 1088 proxy. This is a spot check. There is no frame-by-frame ball ground truth on these 18 recordings.

* **C2 at 30.080 s.** The far player serves. The ball-only rescan added 30.130100 s, 50.05 ms after the mark. The alternate path includes a loose ball on the court at about (1039, 491) before picking up the outgoing flight. The hit counts at 100 ms and misses the tighter cutoff. Its position near contact would be unsafe to use as a reconstruction measurement.
* **C2 at 52.469 s.** The near player swings in front of a distant opponent. Both alternate passes added 52.452400 s, 16.68 ms early. Both detectors' primary tracks were empty within 100 ms. The independent return proposal had coherent outgoing measurements even with the occlusion.
* **C4 at 24.403 s.** A racket crosses a large, blurred near-side ball. The WASB rescan had no sample within 100 ms. The RacketVision rescan followed the incoming and outgoing ball, from (1091, 733) just before the mark to (1080, 725) just after it. Neither rescan proposed an accepted hit. This is a concrete case for improving contact proposals even when useful image evidence exists.

Of the 17 C misses after the original rescan, 11 lacked a primary observation within 100 ms. Pooling full-frame detections filled only the C4 window above among those 11. The independent WASB path already had some measurements near 16 of the 17 marks and RacketVision had some near all 17. Presence alone says little about whether they follow the active ball. These checks cannot partition the remaining errors reliably between detection, association and hit selection.

## Separate visible-ball timing check

Eight cached TrackNet broadcast excerpts have 2,043 frames with visibility code 1. Count a point within 12 native pixels of the annotation as correct. This is a clock and integration check on familiar material. Training overlap is possible. Neither the footage nor the metric supports a comparison to Table 3 in the [paper](https://arxiv.org/abs/2511.17045).

| Output | Within 12 px | Missing | Emitted outside gate | Median error when emitted |
| --- | ---: | ---: | ---: | ---: |
| Cached WASB, stride 1 | 2,038 | 1 | 4 | 1.86 px |
| RacketVision, final input timestamp | 1,901 | 127 | 15 | 2.83 px |
| RacketVision, delayed by one frame | 855 | 149 | 1,039 | 13.45 px |

Only one frame was correct for RacketVision alone, compared with 138 for WASB alone. The [training dataset](https://github.com/OrcustD/RacketVision/blob/c44af2a08524d3cb54d818f19686f4cdea4d2793/source/BallTrack/dataset/uball.py) ends the window at frame i. The [example inference loop](https://github.com/OrcustD/RacketVision/blob/c44af2a08524d3cb54d818f19686f4cdea4d2793/source/BallTrack/inference.py) ends it at i−1. We used the training clock throughout, with the first frame repeated at the start. The delayed control assigns each previous prediction to the current frame.

## Reproduction

These instructions apply only to the archived experiment. Routine WASB runs require none of these additional weights.

The [extractor](racketvision.py) uses the [released checkpoint](https://huggingface.co/linfeng302/RacketVision-Models/blob/a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/balltrack_best.pth) with strict parameter loading and checks its SHA-256. Use the pinned source above. The following prepares an inference-only copy outside the repository, removing MMEngine training dependencies while leaving the forward path intact.

```sh
sed -e '/^from mmengine/d' -e '/^from model.loss_utils/d' -e '/^@MODELS/d' \
    -e 's/(BaseModel)/(nn.Module)/' "$RV/source/BallTrack/model/tracknet_v3.py" > rv_model.py
```

On an A100 with PyTorch 2.9.1 we decoded BGR frames, concatenated a native median background and four consecutive frames resized to 512 × 288, and used CUDA autocast with batches of 24. Each clip supplied up to 121 evenly spaced frames for its median. Use the center of the largest bounding box above 0.5 for the visible-ball check. For hit replay preserve all boxes, use above-threshold heatmap mass inside each box for ranking and retain local maxima from 0.1 to 0.5 separately. Both zoom passes use the archived WASB crop and strong detections only. The downstream ranker and selector were trained with WASB inputs. This measures transfer without retraining.

The private working directory has a sibling for each review set U, B and C and a sibling file `keys` containing the 18 clip IDs. Stage full videos as `clips/ID/clip.mp4` or supply equivalent paths with the same parent names. Each clip directory also needs contact.jsonl, cal.json, candidates.json, peaks.json, zoom.json, ID-10.jsonl, ID-30.jsonl and ID-pixels.npz. Supply motion/ID.npz, context-model.json and the saved rank and native models. Put the eight broadcast MKVs, label CSVs and WASB JSONs in grid/. Keep model files and videos private.

```sh
export PYTHONPATH="$PWD:$TAGGER:$PROJECT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p paths calls
python "$TAGGER/racketvision.py" balltrack_best.pth cache clips/*/clip.mp4 grid/*.mkv
python "$TAGGER/racketvision.py" --crops clips balltrack_best.pth zoom clips/*/clip.mp4
for k in $(cat ../keys); do
    python "$TAGGER/detector_replay.py" build "$k" "$IMPACT"
done
cat paths/*.jsonl > tracks.jsonl
snufspin-shot --gpu 0 infer-rallies "$V5B" tracks.jsonl tagged --thresholds 0.55,0.55,0.4
python "$TAGGER/detector_replay.py" split
for k in $(cat ../keys); do
    python "$TAGGER/detector_replay.py" select "$k"
done
python "$TAGGER/detector_score.py"
```

Use Python 3.11 or newer for the selector. The [replay](detector_replay.py) expects these pinhole clips, equal source hashes and matching frame counts. The [scorer](detector_score.py) checks each control against the archived rescan counts. The V5b weights SHA-256 was `d430212919260503c26d7ac6580d8e7ae34d71eca8cd83b2523bd8ad5c7494d5`.
