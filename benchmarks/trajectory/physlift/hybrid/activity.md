# Player activity, learned fusion and contact-time refinement

The new model reached **83.85% hit F1** on the six reused session groups. It matched 558 of 690 hits and made 83 extra calls. Against the availability model it gained 22 matches and removed 27 extra calls. Against the earlier, more conservative gate it gained 39 matches at the cost of 20 extra calls.

| Model | Matches | Extra | Precision | Recall | F1 | Pooled AP |
|---|---:|---:|---:|---:|---:|---:|
| Original gate | 519 | 63 | 89.18% | 75.22% | 81.60% | 84.27% |
| Availability prior | 536 | 110 | 82.97% | 77.68% | 80.24% | 82.37% |
| Activity and refined time | 558 | 83 | 87.05% | 80.87% | **83.85%** | **87.04%** |

All three rows use the same two-group calibration protocol. At the fixed .55 operating point, the new model reached 77.28% F1, between the availability model's 70.57% and the original gate's 78.61%. The primary comparison uses the calibrated operating point. [Full metrics](activity.csv), [availability baseline](availability.csv), [original gate](availability_control.csv)

| Test group | New threshold | Prior matches → new | Prior extra → new | New F1 |
|---|---:|---:|---:|---:|
| P | .84 | 98 → 101 | 10 → 5 | 95.73% |
| T | .85 | 255 → 265 | 26 → 23 | 89.53% |
| V | .90 | 31 → 33 | 1 → 3 | 83.54% |
| BC | .85 | 75 → 79 | 43 → 27 | 69.60% |
| UD | .85 | 39 → 37 | 25 → 17 | 64.91% |
| E | .80 | 38 → 43 | 5 → 8 | 79.63% |

## Where the gains came from

**Downtime.** Of the 30 previously reviewed downtime false calls in BC and UD, nine had a new unmatched call within 180 ms under one-to-one matching. The seated-player call at D2 47.3 s disappeared. The one at 44.8 s persisted. Across all categories, 29 of the 68 old errors had a nearby extra call. The new model made 44 extras across BC and UD, including 15 outside those matched neighborhoods. Those 15 have no visual classification in this audit. [Reviewed calls](activity_review.csv)

**Reserved downtime.** The frozen P-fold ensemble made zero hit calls in 193.68 seconds of March 22 downtime across two clips at its .84 threshold. Test1 contained both activity and downtime. The live head scored 96.9% of frames within 250 ms of a reviewed hit above .5, and 1.1% of its downtime frames above .5. On the all-downtime Test2, 1.5% of frames scored above .5. This check used the auxiliary full-frame ball detector, excluded a 150 ms collar at downtime boundaries and covered one recording date. The hit neighborhoods do not measure full-rally live recall. [Reserved results](activity_reserved.csv)

**Contact time.** With the same model, thresholds and seeds, switching on the offset changed 547 matches and 100 extras to 558 matches and 83 extras. Fifteen hits entered the 100 ms tolerance and four left it. Of the 15 previously reviewed likely timing errors, three reference hits matched before refinement and six after. Among the 543 references matched both ways, median absolute error rose from 15 to 20 ms. The refiner helps the tails and sacrifices some precision on already-localized strikes. [Offset ablation](activity_offsets.csv), [paired contact times](activity_contacts.csv)

**Court ownership and fragment rescues.** Seven of the eleven old adjacent-court errors still had a nearby extra. The U6 call at 5.817 s disappeared, but all three reviewed U7 calls recurred. D2 retained four of the five previous reference matches and gained a different one, finishing at 5/9 with two extras instead of five. D4 dropped from 4/9 to 1/9. E1 rose from 10/21 to 13/21, with extras rising from one to four. Court ownership and D4 fragment recovery remain open problems. [Clip results](activity_clips.csv), [previous clip results](availability_clips.csv)

## Training and evaluation

The decoder sees player activity on the original video clock resampled to 60 Hz independently of ball visibility. Each side contributes pose visibility, calibrated foot speed, box aspect, torso verticality, wrist validity, shoulder-relative wrist speed, reach and excursion. Two more channels describe simultaneous side coverage and movement. The fusion head sees anchor and fragment logits, observed and linked tick fractions, non-null association, each stream's proximity to the two players, and a soft court-footprint feature. A learned live probability conditions both the stream weights and a residual correction to the hit logit. Anchor dropout blanks a contiguous span in 18% of training windows. [Features and supervision](activity_context.py), [network](path_net.py)

Four auxiliary clips from February 27 and March 6 supplied 267.22 seconds of reviewed downtime after boundary trimming. Each has a second version with synthetic tosses and ground-to-waist pickups injected in downtime. Both versions share pose, clock and labels. Real hit neighborhoods and simulated flight states supply positive live supervision. Other unreviewed frames carry no live loss. The two live classes contribute equal mean losses when both are present. The 68 visually classified errors entered only the post-training audit. [Training and prediction](compete.py)

Hit supervision uses a 60 ms Gaussian width and a separate bounded signed offset within 200 ms of a known contact. At inference the two seeds' mean offset moves local hit maxima to the nearest 60 Hz tick before the archived 180 ms suppression. The training and prediction paths retain the continuous offset in seconds. One-to-one scoring uses the original 100 ms tolerance.

The six splits, two seeds, 29 recordings and 690 hits follow the [existing grouped protocol](holdouts.md). The selected-path control reproduced the previous metric table exactly. These development recordings informed the design, and the experiment changes activity, fusion, augmentation and timing together. Only the inference-time offset has a same-model ablation here.

Run [holdouts.sh](holdouts.sh) in a fresh scratch directory with the original archives and pool helpers. All training, inference, tests and scoring ran on sc4. The 23 tests passed. Rebuilding the summary and contact audit reproduced their checksums. The six result tables were verified after transfer, and the scratch directory, checkpoints and detector caches were removed.
