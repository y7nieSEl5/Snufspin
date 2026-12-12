# Released Tennis spotters on the frozen CalTennis review

The benchmark covers all three one-minute clips and their 63 marked racket contacts, 62 bounce marks and nine downtime spans. All new inference ran on sc4 A100s with the public source and weights fetched through the configured sc4 proxy. The RGB models were run zero-shot. The E2E-Spot 008 and ball-only v3 rows reuse their frozen exports.

## Discrete events

| Model and decoding | Mar 4 hits | Oct 2 hits | Mar 9 hits | Matched at ±50 ms | Matched at ±100 ms | Bounce matches / calls at ±100 ms | Opening hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E2E-Spot 008 native | 0/10 | 2/27 | 1/26 | 3/63 | 3/63, 3 calls | 2/3 | 0/10 |
| T-DEED_v2 Tennis_big native | 0/10 | 0/27 | 0/26 | 0/63 | 0/63, 0 calls | 0/0 | 0/10 |
| T-DEED_v2 Tennis_small native | 0/10 | 0/27 | 0/26 | 0/63 | 0/63, 0 calls | 0/0 | 0/10 |
| F3ED with context | 3/10 | 1/27 | 0/26 | 3/63 | 4/63, 4 calls | No bounce class | 1/10 |

The per-clip columns use ±100 ms. E2E-Spot and F3ED both had 100% precision at that tolerance on their small call sets. F3ED recall was 6.3% versus 4.8% for E2E-Spot. The released F3ED checkpoint predicted two serves on Mar 4, at 6.474 s and 45.320 s. Both aligned with generic hit marks. The second was the first marked hit in its annotated live span and was missed by both E2E-Spot and v3. Serve-class precision and recall require separate serve annotations. Neither model is credited with a timestamp for the unmarked off-camera serve.

Both T-DEED checkpoints also returned zero calls at the upstream validation setting of 0.10 after class-wise NMS. Under its test-time hard NMS setting of 0.01, Tennis_big emitted one serve and four bounces on Mar 9, and Tennis_small emitted one swing on Mar 4. None matched its corresponding marks within 100 ms. Rerunning at the documented 398×224 resize preserved the zero native-call result also seen with aspect-preserving resize.

## Downtime and v3 gating

The activity mask uses the unchanged E2E-Spot protocol. Keep ±1.5 seconds around every sampled frame with at least one foreground score of 0.01 or higher. A v3 call survives if its time falls inside the mask. Matching keeps all 63 reference hits in the recall denominator. Time percentages pool seconds across clips. A reviewed span passes when a strict majority of its duration agrees.

| Gate | Play kept | Downtime removed | Live spans passed | Pauses passed | v3 matches at ±100 ms | v3 precision | v3 recall | v3 downtime false calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ungated v3 | 100% | 0% | 10/10 | 0/9 | 44/63 | 44.9% | 69.8% | 20 |
| E2E-Spot 008 | 94.1% | 71.7% | 10/10 | 5/9 | 44/63 | 55.0% | 69.8% | 6 |
| T-DEED_v2 Tennis_big | 5.3% | 100% | 0/10 | 9/9 | 2/63 | 50.0% | 3.2% | 0 |
| T-DEED_v2 Tennis_small | 2.5% | 100% | 0/10 | 9/9 | 0/63 | 0.0% | 0.0% | 0 |
| F3ED | 58.5% | 64.2% | 5/10 | 7/9 | 31/63 | 57.4% | 49.2% | 8 |

F3ED removed all seven Mar 9 downtime false calls and kept 7/15 v3 hit matches. On Mar 4 it kept all seven v3 matches and reduced downtime false calls from 13 to eight. E2E-Spot reduced the same clip to three. On Oct 2 the F3ED mask kept 17/22 v3 matches. Neither T-DEED mask kept a majority of any live span.

We also ranked activity without choosing a cutoff. Each source-frame interval received the peak foreground score within ±1.5 s of its midpoint. The time-weighted AUROC compares those scores across annotated live and dead time, with half credit for ties. Pooled AUROC was 0.860 for E2E-Spot, 0.666 for Tennis_big, 0.731 for Tennis_small and 0.650 for F3ED. Tennis_small did show some low-confidence separation on Mar 4 (0.891 AUROC versus E2E-Spot's 0.834), with only three samples reaching 0.01. The corresponding Mar 9 figures were 0.690 and 0.924.

## Inference and provenance

- **T-DEED_v2** uses the official `Tennis_big` and `Tennis_small` configurations from commit `99958640afc0c0834d9d61c3446d4b9057d96a29`. It samples every second source frame, uses 398×224 RGB JPEGs and a 224-pixel center crop, and runs the original 100-frame evaluator with 75% overlap and horizontal flip. The displacement decoder, frame accumulation and NMS come from upstream. [Source and license](https://github.com/arturxe2/T-DEED_v2) · [Tennis checkpoints](https://drive.google.com/drive/folders/17pmTDO_-hn5Way-u62UpGNf2ipXfHZcp)
- **F3ED** uses the context-enabled RegNetY-002 TSM/GRU checkpoint at epoch 49 and commit `04c6013d0aab13a3f92be58aed958becbcac392d`. It uses the E2E-Spot 224-pixel-height frame cache and the checkpoint's stride of two, giving one prediction per four source frames. The 96-sample windows overlap by half. The runner keeps F3ED's native five-sample suppression and serve/return/stroke attribute rule. The clips use the dataset loader's default right-handed inputs because the review lacks handedness labels. The original evaluator reproduced all discrete event frames and 0.01 mask samples. The maximum foreground-trace difference was 0.000039. [Source](https://github.com/F3Set/F3Set/tree/04c6013d0aab13a3f92be58aed958becbcac392d) · [F3ED checkpoint](https://drive.google.com/drive/folders/1MPTC4vdaIGOQEoev71P3eQyyUGeIksqp)
- The scorer verifies source video hashes, original presentation times and exact agreement with the frozen E2E-Spot mask. It uses the original one-to-one hit matcher. The [results JSON](rgb-spotters-results.json) contains per-clip events, masks, gated metrics and checkpoint hashes. The events are timed on the original source clock. The native F3ED task covers rally contacts, and the reviewed clips do not establish performance on other viewpoints.
- **Licensing.** T-DEED_v2 publishes a GPL-3.0 source license. GPLv3 and AGPLv3 can be combined under their Section 13 terms. The public checkpoint folder has no separate license file. The pinned F3Set tree has no root license file, and its checkpoint folder has no license file. The benchmark commits contain the adapters and results. [T-DEED_v2 license](https://github.com/arturxe2/T-DEED_v2/blob/main/LICENSE) · [Guide to GPL and AGPL combinations](https://softwarefreedom.org/resources/2014/SFLC-Guide_to_GPL_Compliance_2d_ed.html) · [F3Set tree](https://github.com/F3Set/F3Set/tree/04c6013d0aab13a3f92be58aed958becbcac392d)

## Reproduction on sc4

Run in a new scratch directory. `TOOLS` holds this directory from the benchmark branch, `PILOT` holds the original clips and `CACHE` is the saved E2E-Spot `runs/spot` directory with `videos.json`, extracted frames and the 008 exports. `REVIEW`, `RALLY_SCORE` and `V3_EVENTS` are the original full review JSON, original rally matcher module and frozen event JSONL. Use the existing configured proxy for Git and Google Drive. The measured run used PyTorch 2.9.1+cu130, timm 1.0.3 for T-DEED and timm 0.6.13 for F3ED. T-DEED's evaluator imports SoccerNet, and F3ED's loader imports pandas.

~~~sh
git clone https://github.com/arturxe2/T-DEED_v2 tdeed-v2
git -C tdeed-v2 checkout --detach 99958640afc0c0834d9d61c3446d4b9057d96a29
git clone https://github.com/F3Set/F3Set f3set
git -C f3set checkout --detach 04c6013d0aab13a3f92be58aed958becbcac392d

mkdir -p models/tennis-big models/tennis-small models/f3ed
gdown 1QUatymnpFFeNfQjhgm_rPSe6Gmc1jwZi -O models/tennis-big/checkpoint_best.pt
gdown 1Fx6_th80bW-KvHdbfxXpNCoWhYA68cV2 -O models/tennis-small/checkpoint_best.pt
gdown 1QM9FSHpZ0e6WWaNepUdIsORc56B4GPEK -O models/f3ed/checkpoint_049.pt
gdown 1MILmsh_SF89U-56ymkhYNDDJ7C1FqBre -O models/f3ed/config.json
gdown 1zwzKCRpUe6tuB7LODRDGDdMlqcUkdQzp -O models/f3ed/loss.json

python "$TOOLS/prepare_tdeed_frames.py" "$PILOT" "$CACHE/videos.json" tdeed-398
"$TDEED_PYTHON" "$TOOLS/run_rgb_spotters.py" deed-big tdeed-v2 tdeed-398 models/tennis-big runs/deed-big
"$TDEED_PYTHON" "$TOOLS/run_rgb_spotters.py" deed-small tdeed-v2 tdeed-398 models/tennis-small runs/deed-small
"$F3ED_PYTHON" "$TOOLS/run_rgb_spotters.py" f3ed f3set "$CACHE" models/f3ed runs/f3ed
python "$TOOLS/score_rgb_spotters.py" "$PILOT" "$REVIEW" "$RALLY_SCORE" "$V3_EVENTS" "$CACHE" runs > rgb-spotters-results.json
~~~

The source, GPU logs, frames, native forecasts and score traces are retained in `~/Projects/snufspin-rgb-spotters.3ZcWeL` on sc4.
