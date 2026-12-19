# Short tracks, direction and player interaction for missed hits

**Keep the [WASB rescan](reacquire.md) as the control.** None of the three changes improved the full selector on its own. The most promising follow-up kept all existing calls and checked additional player-assisted peaks against outgoing ball motion. It recovered one to three far-side serves depending on the training seeds. The twelve-model average recovered two with no extra calls on the 18 reviewed clips. An earlier regression check found two new false calls. Leave this experiment off by default.

## Paired comparison

These are adaptations of the [three research ideas](contact-prior-work.md#studies-relevant-to-the-remaining-errors). We kept the WASB detections, weak peaks, existing far crop, primary track, V5b weights, poses and prior selector fixed. We ran V5b on each new path. Every control rescan addition reproduced its archived timestamp. No detector training, RacketVision inputs, new annotations or reconstruction edits.

The six earlier clips P2, P3, T1, T2, T3 and V5 supply 452 contact labels for training. The 18 reviewed clips U, B and C have distinct video hashes and contribute no training examples. They informed the design, so these results are development checks. Use the [original C review](independent-c.md) for independent performance. Keep B7 and V4 excluded. Use the original C3 mask and count the duplicated C4 swing once.

One-to-one matching uses ±100 ms. Tight counts use ±50 ms. Gains and losses compare matched reference IDs with the merged control. The control and replacement rows start with the same 127 matches and nine extras before rescanning. The last row preserves the entire control. See [all comparisons](joint-results.csv).

| Rescan | Matches / 154 | Extras | Tight | Gain / loss |
| --- | ---: | ---: | ---: | ---: |
| Original motion plus ball fallback, control | 133 | 9 | 128 | 0 / 0 |
| Original ball only | 132 | 10 | 127 | 0 / 1 |
| Graph, ball only | 132 | 10 | 127 | 2 / 3 |
| Direction on original paths, merged | 133 | 9 | 127 | 0 / 0 |
| Graph with flight and impact costs, ball only | 130 | 10 | 126 | 1 / 4 |
| Same with wrist evidence | 130 | 10 | 126 | 1 / 4 |
| All three, player first with ball fallback | 130 | 10 | 126 | 1 / 4 |
| Original control plus graph suggestions | 135 | 10 | 129 | 2 / 0 |

On C2, the graph gained the hits at 30.080 and 52.469 s but lost the hits at 9.860, 14.348 and 47.481 s. It also added an unmatched call on C1. With the frozen checks the merged three-way experiment scored 44/64 with seven extras on C, versus 47/64 with six for the control. The earlier 14 clips stayed at 86/90 with three extras. C4 stayed at 4/9 with three extras.

## Implementations and limits

1. **[Tracklet graph](joint_paths.py).** Split forward and backward links into 100 ms bins. Preserve competing runs with at least two measurements from tracks of at least four samples. Reward support, movement and confidence. Use dynamic programming to connect compatible runs, skip observations or start over. A restart can bridge a gap without inventing a measurement. This adapts [Yan et al.](https://doi.org/10.1109/TPAMI.2007.70834) to a single selected path.
2. **[Learned direction features](joint_direction.py).** Fit incoming and outgoing velocities over 100, 200 and 360 ms. Include measurement support, relative direction, turn angle cues and projected separation. Train the existing contact network on the resulting 30 Hz features, using the same three seeds, labels, masks and training schedule. This tests the [trajectory-context idea](https://doi.org/10.1109/ISCTech63666.2024.10845251) on our data. The network learns hit scores, with non-hit frames as negatives.
3. **[Physical and player states](joint_paths.py).** Each graph edge chooses the cheapest explanation among smooth flight, a possible bounce and a racket impulse. Estimate the impulse time inside the gap. A nearby moving wrist reduces the hit cost when pose is available. Without pose this cost reverts to the physics-only version. We use a soft gravity prior at the apparent far-court scale. Perspective limits that approximation. These are image-space costs inspired by [Maksai et al.](https://arxiv.org/pdf/1511.06181). They supply a measured path for the tagger, without estimating metric 3D or directly declaring hits. Within-bin contacts can still be missed.

The CSV names are `both` for the original bidirectional ball path, `motion` for its wrist-weighted version and `control` for the merge. The new paths are `graph`, `physics`, `player` and `joint` for the last two merged. The suffix `_dir` adds direction features. The suffix `_raw` uses only the new neural peaks after excluding nearby prior calls, before phase, outgoing-flight and fixed proposals. Prefix `append_` keeps the control and adds only non-overlapping calls. Groups are `cub` for all 18, `c` for the four new recordings, `c4` for their floodlit subset, `bu` for the previous 14 and `train` for the six earlier clips. Ball-only describes the rescan. The prior calls already use pose.

## Why the extra peaks failed

The merged direction models proposed seven new matches and 32 additional unmatched calls before the fixed checks. At the proposed time three gains failed only the existing phase check, three failed only the departure check and one failed both. In the [gate ablation](joint_gates.py), keep all original calls, use the original 0.65 peak cutoff and 450 ms separation, and only change the tests on additional neural peaks.

| Additional evidence required | Matches | Extras | Tight |
| --- | ---: | ---: | ---: |
| Both checks | 133 | 9 | 128 |
| Phase only | 136 | 25 | 129 |
| Outgoing flight only | 136 | 10 | 130 |
| Neither | 140 | 41 | 131 |
| Outgoing flight, player-assisted peaks only | 136 | 9 | 130 |

The last row was chosen after inspecting the results. The ball-only fallback introduced a C4 call at 33.071 s in the middle of a flight, about 300 ms after the reviewed hit. Rejecting well-observed straight transits removed it but also lost a C2 serve. A separate [logistic verifier](joint_verify.py) trained on 1,158 proposals from the earlier clips produced 133 matches with ten extras at 0.95 and no additions at 0.99. We held out each training suite when generating its direction scores. Upstream models still had access to earlier footage.

## Stability of the player-assisted fallback

[Per-clip repeats](joint-repeats.csv) compare unchanged control calls plus peaks from the player-assisted direction model with only the departure check. Average probabilities before peak extraction.

| Training seeds | Matches | Extras | Tight |
| --- | ---: | ---: | ---: |
| 731–733, first run | 136 | 9 | 130 |
| 734–736 | 135 | 10 | 129 |
| 737–739 | 134 | 9 | 129 |
| 740–742 | 135 | 9 | 130 |
| All twelve | 135 | 9 | 129 |

Video checks show all three gains were far serves. All four ensembles recovered C2 at 30.080 s. Three recovered C1 at 59.085 s. Only the first recovered C2 at 43.594 s. The pooled calls were 30.130100 s and 59.068333 s. The C2 error of 50.05 ms just misses the tight tolerance. The second ensemble also fired at 16.633 s on C2. There was no gain on B, U, C3 or C4.

The six earlier clips scored 421/452 with 20 extras on the control. The fallback using suite-held-out direction scores added no matches and two extras, P3 at 81.960 s and V5 at 29.461 s. This is a regression check because the prior models used these recordings. The seed runs reuse the same labels. They measure training variability and cannot establish generalization.

**Next check.** Freeze the fallback and measure it separately on previously unseen service games, failed tosses, returns and adjacent-court activity. Prefill any new review with the strongest frozen predictions. Compare timing and extras separately on serves and exchanges. The reviewed hits alone cannot establish which candidate was the active ball or whether a reconstructed shot is accurate.

## Reproduction

Use a fresh private directory with `keys` listing the 24 IDs from [the control results](reacquire-results.json), separated by spaces. In each `data/ID/` put the following files.

- `tr.json` and `fr.json` are the primary contact track and its V5b signals. `pose.json` is the dense 30 Hz pose report for the player arms of the benchmark.
- `candidates.json`, `peaks.json` and `zoom.json` are the original full-frame components, weak maxima and projected far-court crop. Supply `cal.json` for native-to-virtual lens mapping on the six earlier clips.
- `prior.json` is the list of refined timestamps before the original rescan. `ref.json` contains the frozen `truth`, `unknown_s` and `approx_s` arrays. Apply the C4 adjustment before staging.

Set `V5B` to the same V5b checkpoint as [the previous replay](detector-replay.md#reproduction). Set `SHOT` to the GPU-enabled snufspin-shot binary and `PYTHON` to the experiment interpreter. Run `bash "$TAGGER/joint_benchmark.sh"` with `TAGGER` set to the absolute rally-tagger directory. The [driver](joint_benchmark.sh) rebuilds the 120 alternate tracks, trains the direction models, checks the original calls and writes [paired results](joint-results.csv), [repeats](joint-repeats.csv) and detailed local JSON. No model download is needed with those inputs. A clean second run reproduced both CSVs and the detailed gate ablations byte for byte.
