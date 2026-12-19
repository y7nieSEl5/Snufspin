# Reacquiring the ball around missed contacts

Run this as an **optional offline pass** after [contact refinement](contact-recovery-b.md). The aim is to add hits while preserving every existing call and every original reconstruction measurement. The [previous physics replay](physics-hit-replay.md) found 11 empty contact windows beyond the reach of both short gap searches. Here, candidate tracks can start anywhere in a clip.

## Paired development results

[Per-clip counts and added times](reacquire-results.json) use one-to-one matching at 100 ms. Each cell gives matches / extra calls. Keep the [original C review](independent-c.md) as the independent comparison. The models did not train on U, B or C. We inspected these recordings and their errors while designing the checks and combining the passes. A new recording-level test is still needed. The original review used prefilled calls, which also limits timing comparisons.

| Rescan | C, 64 marks | B, 57 marks | U, 33 marks | C within 50 ms |
| --- | ---: | ---: | ---: | ---: |
| Frozen input calls | 41 / 6 | 56 / 1 | 30 / 2 | 39 |
| Ball only | 46 / 7 | 56 / 1 | 30 / 2 | 42 |
| With optional player motion | 46 / 6 | 56 / 1 | 30 / 2 | 43 |
| Motion first, then non-overlapping ball proposals | **47 / 6** | **56 / 1** | **30 / 2** | **43** |

The merged pass moved C2 from 7 to 11 of 16, C3 from 5 to 6 of 9 and C4 from 3 to 4 of 9. C1 stayed at 26 of 30. Three recovered contacts were among the 14 empty primary windows, at about 9.86 s on C2, 31.80 s on C3 and 7.73 s on C4. The other three already had primary samples. These are hit labels. A match cannot establish ball identity at every frame or metric 3D accuracy.

The motion pass timed the C2 hit near 47.48 s within tolerance. The ball pass fired about 117 ms early there, and contributed a separate match near 14.35 s. This motivates taking motion first when available. The no-pose result omits player information from the new pass only. The frozen calls already used it. V4 and B7 remain excluded. C uses revision 86 with the two uncertain C3 times masked and one C4 swing counted once.

On the six training clips the merged replay changed 416/452 with 20 extras to 421/452 with 20 extras. Treat this solely as a regression check. V5 has an additional unscored proposal at 135.436 s inside an unknown interval.

The [subsequent detector comparison](detector-replay.md) retained this WASB configuration as the development control. See [track coverage and remaining errors](contact-prior-work.md#what-the-wasb-rescan-kept) for the follow-up.

## What changed

1. [Associate detections](reacquire.py) from ordinary WASB, weak peaks and optional zoom. Link in increasing and decreasing time separately. The reverse search seeds from later flight and tracks back toward the player. A fresh path needs no primary anchor. Rank measured alternatives using local travel, support, detector strength and distance from the court center. The motion variant adds a soft weight near moving wrists. Missing pose leaves the ball ranking available.
2. Run the same V5b detector on each alternate path. With the existing recovery rules alone, forward and reverse each matched 42/64 with six extras. Pooling the paths reached 43/64 with six extras. Adding wrist ranking kept 43 matches and improved the count within 50 ms from 40 to 41.
3. [Train three temporal convolutional models](reacquire_net.py) per variant with seeds 731–733, using the 452 reviewed hits from P2, P3, T1, T2, T3 and V5 in that order. Inputs pair the original and alternate V5b scores, observations, image motion and far-baseline offsets at 30 Hz. The motion pass also receives timing, wrist speed and wrist proximity. Mask unreviewed times. Average the three probabilities.
4. [Check the outgoing flight](reacquire_select.py). The new network by itself at 0.65 added many bad calls. With original inputs alone the C result was 45/64 with 16 extras. Using motion-ranked paths gave 44/64 with 19 extras. Video inspection showed tosses, background play and abrupt ball switches. For a new neural call, require the existing contact phase to reach 0.8 within 100 ms and measured points 50–350 ms later to support a robust line back to the contact neighborhood. Require lateral travel to reject vertical tosses. Existing service proposals retain their own toss and departure checks. Every addition must stay at least 450 ms from accepted calls.

The geometric checks sacrifice straight shots and low-visibility contacts, particularly on C4. The scale is the apparent size of a meter at the far baseline. The fit does not reconstruct shot speed. Freeze these choices before the next review. Check straight shots, crowded doubles, adjacent courts, feeds and nighttime footage.

## Replay one clip

Use one JSON record per file with identical clip IDs, video hashes and clocks. Start with the original contact track, V5b frame scores and selected hit record. For a distorted lens, pass the matching calibration to both tracking commands with `--lens`. The original track must already be in the matching virtual view. Zoom is optional.

```sh
python reacquire.py contact.jsonl candidates.json peaks.json ball.jsonl --zoom zoom.json
python reacquire.py contact.jsonl candidates.json peaks.json motion.jsonl --zoom zoom.json --players pose-30.jsonl
snufspin-shot --gpu 0 infer-rallies "$V5B" ball.jsonl ball-out --thresholds 0.55,0.55,0.4
snufspin-shot --gpu 0 infer-rallies "$V5B" motion.jsonl motion-out --thresholds 0.55,0.55,0.4
python reacquire_select.py contact.jsonl frames.jsonl motion.jsonl motion-out/frames.jsonl selected.json merged.json --players pose-30.jsonl --ball-fallback ball.jsonl ball-out/frames.jsonl
```

Without pose, generate only the ball track and its scores, then run

```sh
python reacquire_select.py contact.jsonl frames.jsonl ball.jsonl ball-out/frames.jsonl selected.json ball-only.json
```

The output holds only the new times in `additions_s`. The experiment leaves the application and existing files unchanged.

To refit, run `python reacquire_net.py manifest.json new.npz` for ball or add `--motion` for motion. Use a JSON array in the training order above. Each object gives relative paths for `track`, `frames`, `alternate`, `signal`, `ref` and, for motion, `players`. Use the corresponding alternate path and its frame scores, and the existing phase replay references with `truth`, `approx_s` and `unknown_s`. Both refits reproduced the packaged checkpoint hashes on the development machine.
