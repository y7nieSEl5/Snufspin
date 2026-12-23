# Can pixel motion seed useful hit candidates?

**Keep live-play unchanged.** On the twelve reviewed misses, pixel motion supplied a supported segment on both sides of contact in three cases. WASB alone did so in zero cases. The local scorer often selected clutter or a serve toss. Under the same 222-call budget, a longer-context scorer matched 130 hits with WASB alone and 123 with both sources. The most promising use for pixel motion is to preserve alternative short flights for a later decision.

## Protocol

This is a development replay of 115,574 exposures. The six training recordings P2, P3, T1, T2, T3 and V5 have 452 marks. The other 23 U/B/C/D/E recordings have 238 scored hits in 15.01 minutes. Previous work used these recordings to develop live-play, and the review informed this experiment. The baseline freezes the latest saved calls at live-play commit `5c79b50`. Its 215 matches are a development reference. These results cannot establish generalization to a new camera.

[Proposal generation](propose.py) uses the original exposure clock, camera transforms, pose checks and bidirectional path linker from live-play. WASB includes full-frame, zoom and weak peaks. The independent source consists of cached transient pixel peaks with score at least 15. Each source starts its own paths before any fast-approach or previous-hit requirement. At each endpoint we keep the longest passing line fit with 3–11 samples over 45–180 ms, no gap over 70 ms, at least 12 px travel, at most 8 px maximum residual and at most 4 px backward movement along the fitted direction per step. Units are virtual pixels at width 1920. The sign of backward movement follows the order in which the observations are stored. A test covers a fast flight replayed in reverse.

Each leg can project up to 90 ms to a player within 1.35 body heights. The best incoming and outgoing legs per person and source compete on duration, travel, residual, confidence, time gap and player reach. Same-frame point features survive without a segment. A player can have zero, one or two supported sides. The combined input includes within-source and cross-source endpoint distances and velocity changes. Only one leg per source, side and person reaches the network. This compression can discard the active ball. No existing selected track, event score or human ball click enters these features.

[Local scoring](evaluate.py) uses a shared two-hidden-layer network with the three source masks in every batch. Each exposure takes the highest player score. The single-source rows mask the other source at inference, with shared training across all masks. Fits use Gaussian targets of width 52 ms, 14 epochs and three seeds (17, 41, 73). The ensemble averages exposure scores before 32 ms smoothing and 450 ms suppression. Each source condition calibrates its own thresholds on grouped out-of-fold scores from P2/P3, T1/T2/T3 and V5. These groups are a conservative training split. They do not give a leave-one-session-out estimate over all recordings.

* Standalone uses the threshold maximizing training-fold F1.
* Equal count takes the top 222 standalone calls globally as a ranking diagnostic. It has no per-clip quota.
* Additions lock live-play calls, exclude candidates within 450 ms of them, and require a score strictly above the highest harmful addition out of fold. This prevents retiming and cannot rescue a close timing miss. No threshold was chosen from the evaluation labels.

Scoring uses the existing one-to-one matcher within 100 ms and excludes unknown and approximate regions. The 50 ms column is a separate matching pass. The 12 reviewed cases are used only for diagnostics after inference. A second score pass substitutes the derived review timestamps and verdicts. It leaves all three local addition results unchanged.

## Event results

Each pair is **matched hits / unmatched calls**. The last column includes all existing calls. Live-play alone had 215 / 7, including 208 within 50 ms, or 0.47 extras per minute.

| Scorer | Input | Standalone | At 222 calls | Within 50 ms at 222 | With live-play |
|---|---|---:|---:|---:|---:|
| Local | WASB | 118 / 124 | 115 / 107 | 85 | 216 / 17 |
| Local | Motion | 71 / 173 | 68 / 154 | 34 | 215 / 8 |
| Local | Both | 117 / 115 | 116 / 106 | 83 | 216 / 24 |
| Temporal | WASB | 130 / 108 | 130 / 92 | 98 | 215 / 7 |
| Temporal | Motion | 96 / 181 | 92 / 130 | 50 | 215 / 7 |
| Temporal | Both | 125 / 107 | 123 / 99 | 89 | 215 / 7 |
| Alternate frames | WASB | 124 / 200 | 110 / 112 | 85 | 216 / 25 |
| Alternate frames | Motion | 76 / 261 | 67 / 155 | 39 | 215 / 7 |
| Alternate frames | Both | 111 / 149 | 109 / 113 | 85 | 217 / 34 |

**Local.** Both sources added C3 at 34.017 s against 34.001 s, already recovered with WASB alone. There were 17 new unmatched calls, all over 750 ms from any scored hit. Twelve fell before the first or after the last labeled hit in their clip. These are timing proxies because the hit-only reviews lack complete downtime intervals. The extra rate rose to 1.60 per minute. The 17 were spread across B1 (1), B6 (4), D1 (1), D4 (2), U1 (2), U2 (1), U3 (1) and U6 (5). [Preview inspection](preview.py) showed serve preparation on both U1 calls at 9.643 and 20.087 s, about 0.88 s before their serves, and repeated tosses on U6. B6 includes players retrieving balls. These are visual observations, without new ground-truth labels. The three individual combined runs recovered 2, 1 and 0 hits at a cost of 16, 12 and 8 new extras. A one-hit gain is unstable here.

**Temporal follow-up.** After seeing the local errors, we tested a [dilated temporal network](context.py) with the same inputs, pooling across people and exposures at 30 Hz with about 2.07 s of context on each side. Its different pooling and capacity also affect the comparison. The first useful combined addition moved from rank 11 to rank 3. D1 at 9.009 and U1 at 9.626 ranked ahead of E1 at 27.543. E1 scored 0.785 against a 0.957 cutoff. The ensemble abstained on every addition. At equal count, WASB beat the combined condition in each individual temporal fit (123 vs 104, 126 vs 115, 124 vs 122). These are training seeds on the same clips.

**Alternate-frame follow-up.** To probe repeated exposures, we linked even and odd frames separately for clips at 45 fps or higher. We kept both phases and restored native indices. D4 at 18.740 went from two to four supported incoming motion observations. At 41.760 it went from zero to five, and the WASB approach also reached five. Both were still missed by the combined additions. The two recovered hits were C3 at 34.001 and E1 at 27.543 at a cost of 27 new extras. This tests sampling cadence, without proving that duplicate frames caused the misses.

## Where the ball was lost

[Diagnostics](diagnostics.py) count distinct visible frames within 12 raw pixels of the human mark along a single leg. Endpoints must lie on the correct side within 90 ms of the revised time. Each cell gives the best incoming / outgoing overlap. We exclude the contact exposure itself. A leg with at least three matches is treated as supported. The two sides can belong to different hypotheses. Proximity alone cannot prove identity or a physical join.

| Reviewed miss | WASB | Motion | What happened in the native replay |
|---|---:|---:|---|
| C1 53.797 | 0 / 7 | 10 / 8 | Both motion legs survive at contact. The top person score in the window peaks 17 ms earlier with zero overlap on either selected leg. |
| C3 57.791 | 0 / 0 | 8 / 9 | Both legs pass player reach. Neither survives the one-leg ranking at contact. |
| C4 24.403 | 0 / 0 | 0 / 0 | One raw motion point near the ball. |
| D2 29.160 | 0 / 0 | 0 / 0 | Nearby motion points start 140 ms late. |
| D2 38.400 | 0 / 9 | 0 / 10 | Neither supported departure projects within reach at the revised time. Some WASB evidence returns later. |
| D4 18.740 | 0 / 0 | 2 / 2 | Fragmented despite 17 nearby raw motion points. |
| D4 41.760 | 2 / 0 | 0 / 4 | Reachable motion departure loses the local ranking. |
| E1 1.100 | 0 / 0 | 0 / 0 | One late raw motion point. |
| E1 2.701 | 0 / 0 | 0 / 0 | Neither source near the marks. |
| E1 6.235 | 3 / 0 | 0 / 0 | Only a WASB approach survives. |
| E1 27.543 | 5 / 0 | 5 / 5 | WASB approach and motion departure survive. Local standalone calls it. The conservative addition falls short at rank 20. |
| U7 7.241 | 0 / 0 | 0 / 0 | Neither source near the marks. |

The original candidate audit found near-click points on 55/178 visible frames from WASB and 104/178 from motion, 109/178 combined. At three observations per side, five windows had raw support on both sides with motion. Three retained two supported segments. These figures describe 12 deliberately hard misses, with overlays used on 155 visible labels. The other 11 misses lack comparable identity labels.

**Next experiment.** Preserve several alternative legs through player assignment. Measure whether the marked legs survive at each rank before training a larger model. Include serve tosses, aborted serves and retrieval as explicit negative events in training from separate sessions. Simply relaxing the cutoff accepts many credible ball motions that are outside scored play.

## Reproduction

Use the project root with its private cached outputs. The script streams measurements and references only. The optional two review files enable diagnostics. Use a fresh destination on the compute host.

```sh
B=benchmarks/trajectory/physlift/motion_candidates
O=outputs/motion-audit-8546458/identity/review-517
python3 "$B/stage.py" | tar xzf - -C "$DEST"
cp "$O"/{distances.csv,derived-truth.json} "$DEST/"
export PYTHONPATH="$PROJECT:$LIVE/benchmarks/trajectory/rally-tagger:$LIVE"
export PYTHON=/absolute/path/to/python
cd "$DEST"
"$PYTHON" "$PROJECT/$B/test_candidates.py"
bash "$PROJECT/$B/run.sh"
```

Set PROJECT to the absolute path of this checkout and LIVE to the live-play checkout at `5c79b50`. The run used Python 3.10.21, PyTorch 2.9.1, NumPy 2.2.6, SciPy 1.15.3 and OpenCV 4.14.0 on CPU. Staging used the project Python on the Mac. Input meta SHA-256 is `931b745099b5bba7dd76d417014f98e9bc73c26fbfbb645ec3779ef61043f44d`.

The nine candidate tests passed. A second full run in a clean directory reproduced all six results and diagnostics files byte for byte.

The run directory holds the native replay, with `stride/` and `temporal/` for follow-ups. Each writes `results.json` with predictions, matches, thresholds, ranked additions and changes, plus `diagnostics.json` when review files are available. Per-person traces apply only to the local models. To inspect the native additions on the machine holding the previews, run `python3 "$B/preview.py" "$DEST/diagnostics.json" /tmp/additions` from the project root. No production settings, learned checkpoints or original marks are modified.
