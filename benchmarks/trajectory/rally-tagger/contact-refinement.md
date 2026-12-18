# Refining selected hits after the B review

Run this offline experiment after [multi-ball selection](court-recovery.md). The [frozen review](independent-review.md) remains the transfer result. We used the errors on the B clips and earlier footage to design the rules below. The new numbers measure development performance. Keep the application defaults and the original tracks for reconstruction unchanged.

## Paired replay

Each cell gives matches within 100 ms / extra calls using one-to-one matching. Each individual change starts from the same combined predictions. The [per-clip report](refinement-results.json) includes the edit times, source path, scores and 50 ms counts. B7 is excluded throughout because of uncertain contact timing. V4 is an elevated mini-tennis stress case only.

| Pass | B, 57 marks | U, 33 marks | P2, P3, V5, T1–T3, 452 marks |
| --- | ---: | ---: | ---: |
| Combined baseline | 49 / 4 | 30 / 2 | 415 / 21 |
| Far serve fit, including toss replacements | 54 / 2 | 30 / 2 | 415 / 21 |
| Return timing replacement | 50 / 3 | 30 / 2 | 416 / 20 |
| Near recovery | 50 / 4 | 30 / 2 | 415 / 21 |
| All additions, forbid every replacement | 53 / 4 | 30 / 2 | 415 / 21 |
| All three changes | **56 / 1** | **30 / 2** | **416 / 20** |

No previously matched hit moved or disappeared. B matched 56 at 50 ms, up from 49. All original 49 were retained from prefill during review, so the most informative timing check is the seven corrections. All seven new matches fall within 35 ms of the reviewed marks, subject to frame rounding. B1–B5 moved from 45/51 with three extras to 51/51 with none. B6 and B8 moved from 4/6 to 5/6 with one extra. U stayed at 29 matches within 50 ms. The earlier controls gained a V5 match at both tolerances, reaching 362 within 50 ms. Consecutive contacts correctly separated within live spans rose from 332 to 333 of 392. U and B have no live spans. V4 stayed at 20/63 with four extras.

Two additional replays removed the far view or omitted player input during refinement. Each preserved the pooled results in every group. Both started with the same combined calls, which already used pose and zoom. The no-pose replay also retained the existing player-weighted alternate path. These checks isolate the incremental evidence needed by the new pass. They cannot establish that the entire pipeline can drop pose or zoom.

## Which calls changed

- **Far serves.** Fit an ascending toss and an outgoing flight at each plausible observed contact without a generic peak requirement. [The fit](serve_arc.py) uses image distances scaled at the far baseline, approximate gravity on the toss, a common impact position and a quadratic departure to allow perspective change. Samples may be missing around the apex. Rank by robust fit error before requiring a velocity jump. Protect active exchanges because a lob in U1 also fit a toss. Only replace an isolated early call. For changes of 450 ms or more, require a visible low launch in the same column. All five winning fits used the original ball track. B1 moved from 8.847 to 9.118 s and B4 from 27.817 to 29.033 s. New calls landed at 0.813 s in B2, 3.500 s in B4 and 20.366 s in B6.
- **Return timing.** The [post-pass](contact_refinement.py) checks alternate event and phase evidence during an exchange. For an early far call, require absence of the ball near the proposed position at the old time and reacquisition on the original path near the later peak. B5 moved from 2.627 to 2.745 s and V5 from 151.298 to 151.415 s. Keep the old call if replacement would collide with a neighbor.
- **Near recovery.** Below the previous far-court image gate, require a displaced or missing original path and a sustained upward flight that extrapolates back to the alternate position. B5 gained a contact at 30.390 s. This route will miss some flat shots and volleys. It is a conservative recovery rule, and the image gate alone does not determine player side.

B8 still misses the likely far return at 7.808 s. Its alternate track has weak phase support. The remaining B6 extra at 9.833 s coincides with teammates high-fiving and a background ball. The reviewer labeled contacts only. Descriptions of action and court side are interpretations of the footage.

## Synthetic check and limits

[The simulation](serve_arc_stress.py) samples projected toss velocity, 0.045 units of Gaussian position noise per axis, 15% missing samples and a gap of up to 400 ms around the apex. It tests simple arcs in the same coordinate system as the fit. It does not simulate all camera errors, crowding, lobs or detector failures.

On seed 724, filtering for a velocity jump before ranking found 566/600 simulated strikes and triggered twice on 600 negative examples. Ranking first reduced that to 503/600 with zero false calls. With the latter rule fixed, seed 10933 recovered 256/300 straight and 234/300 wide serves within 100 ms. It produced no calls on 300 unhit tosses and 300 smooth flights with changing acceleration. This tradeoff favors precision for an optional pass on top of the existing detector.

Freeze the combined baseline and refined variant before another recording-level test. Include lobs, abandoned tosses, doubles and simultaneous balls. Check every replacement for lost hits. Keep the prefilled correction workflow and exclude clips with unreliable timing before comparing variants.

## Reproduction

Set `b` to this directory and `runs` to the private outputs directory. The [replay](refinement_replay.py) verifies the archived B scores and reproduces earlier combined scores and edits before comparison. No additional detector inference is required.

~~~bash
python3 "$b/refinement_replay.py" "$runs/rally-independent-01" "$runs/rally-unseen-dec18" \
  "$runs/rally-september/review-176" results.json
python3 "$b/serve_arc_stress.py"
python3 "$b/contact_refinement.py" "$track" trial.json refined.json \
  --view multi.jsonl multi/frames.jsonl --view far.jsonl far/frames.jsonl --players "$dense"
~~~

Use the single-clip inputs from the court recovery example. Both player input and alternate views are optional. With only the original track and selected calls, the command runs the serve fit. Use `--modes serve timing near` or a subset to select edits. The output preserves previous changes and adds a refinements list. Scores rank proposals and are uncalibrated.
