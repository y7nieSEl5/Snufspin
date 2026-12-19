# Does physics-guided ball recovery improve hit tagging?

**Keep the current hit input.** The strongest replacement on the [four C clips](independent-c.md) gained three matches in C2, lost three in C1 and one in C3, and increased unmatched calls by five. The same replacement also regressed on the 14 earlier clips. No change to the default selector, thresholds, or review marks.

## Paired replay

Each cell shows **matched hits / extra calls** within 100 ms, with one-to-one matching. C has 64 marks after the revision 86 uncertainty mask and C4 duplicate adjustment. U and B have 90 marks combined, excluding B7. They are development checks. These runs took place after C review, so preserve the original C result as the independent test. The assisted review also favored the original predictions, especially for timing.

| Primary track | C, raw V5b | C, final | U + B, final |
| --- | ---: | ---: | ---: |
| Original | 24 / 11 | **41 / 6** | **86 / 3** |
| Two-sided, 2D | 24 / 14 | 35 / 12 | 82 / 9 |
| Two-sided, calibrated | 25 / 13 | 38 / 9 | 82 / 9 |
| Physical bank with free follower | 27 / 16 | 40 / 11 | 78 / 12 |
| PointFlow + wide 2D | 28 / 15 | 37 / 13 | 80 / 9 |
| PointFlow + calibrated | **29 / 13** | 38 / 12 | 80 / 10 |
| PointFlow + calibrated, entropy policy | 28 / 15 | 38 / 12 | 81 / 10 |
| Entropy policy with frozen peak fallback | 28 / 13 | 34 / 14 | 78 / 20 |

The calibrated PointFlow mixture had the best controlled recovery on the physics branch. Its raw hit count improved here, but the ball-only context selector matched 24 with nine extras versus 25 with three originally. The sequence selector matched 32 with 11 extras versus 34 with six. Keeping all original final calls and using each variant separately as an additional full-frame view under the existing recovery rules gained zero C matches. The mixture added one false call in that role.

## What the search can reach

Fourteen of the 23 original misses had no primary measurement within 100 ms. The two-sided bridge requires observations at most 400 ms apart and can reach two of those windows. Searching the first 300 ms of each outage can reach three, including those two. **Eleven windows are outside both searches.** The PointFlow mixture added 1,195 observations but reached only those three windows. Only one of those three contacts became a new final match. Two other gains came from changes in the surrounding evidence.

Ordinary WASB had candidates within 100 ms of 12 of the 14 marks. For 11, at least one was within two player heights of a visible tracked torso on either side. That screen permits distractors, especially in doubles. The [follow-up rescan](reacquire.md) tested independent restarts and backward association with optional player motion. [Track coverage around the remaining misses](contact-prior-work.md#what-the-wasb-rescan-kept) still leaves active-ball identity unresolved. The other nine misses already had a primary sample, which also does not establish ball identity.

## Camera geometry

| Clip | Estimated height (m) | Behind baseline (m) | Approx. far baseline px/m | Original final | Free follower final |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 3.22 | 6.57 | 45.2 | 26 of 30 | 23 of 30 |
| C2 | 2.64 | 7.97 | 33.6 | 7 of 16 | 10 of 16 |
| C3 | 2.63 | 7.13 | 34.5 | 5 of 9 | 4 of 9 |
| C4 | 1.63 | 5.39 | 31.7 | 3 of 9 | 3 of 9 |

Heights are court calibration estimates. All 18 fall within the [synthetic camera height range](../../../rust/shot-model/README.md) of 1.2–4.8 m. C2 and six U cameras exceed the [sampler's](../../../rust/shot-model/src/real_physics_data.rs) 7.5 m setback. The five views above 4 m matched 13 of 15 hits. C2–C4 give the ball fewer far-court pixels than C1. Camera geometry, movement, visibility and match type vary together. None of these hit labels measure 3D error. The learned shot reconstruction runs downstream of hit selection.

## Reproduction details

Use physics-guided-search at `c1ca3e2` and live-play at `063043d`. [Paired counts, input hashes, model hashes and gap audit](physics-hit-replay.json) include the separate batches and 50 ms check.

- Start from each original motion-ranked contact track. Keep every observed point and add only measurements from image crops or WASB. Rebuild gap and wrist restart views, run frozen V5b on all three inputs, and keep the original multi-ball and far views, player reports and selector weights fixed. Original C call times reproduced exactly for ball, sequence, combined and refined. U and B reproduced per-clip final counts at both tolerances.
- `tagmetric` and `tagimage` use the contact_rally weak-heat search with original automatic V5b shot windows and local context elsewhere. `metric` and `image` use local context throughout.
- `free` follows crop peaks with a calibrated backup. `mix` and `wide` use the matched probe_match policy with two crops per frame and PointFlow seed 731. `history` includes the entropy term. PointFlow sampling ran on CPU, so draws may differ from CUDA. The crop reader uses exposures four frames before and after the target.
- `prior` scores fresh 512-wide WASB peaks with the frozen seed 0 spatial prior from abc_advice. `freeprior` and `mixprior` use this on abstention by the free and history policies respectively. No new training. `aux` applies the existing additions rule to each alternate primary path after the unchanged final calls.
