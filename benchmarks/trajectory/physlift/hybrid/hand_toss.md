# Hand tosses and net contacts

Keep the [original frozen benchmark](blind/README.md) separate. G1 and G2 motivated these changes, so this replay is diagnostic. The reviewed labels remain unchanged. The old checkpoint reproduced all 37 hit calls at identical times on the regenerated inputs.

| Hit evaluation at 100 ms | Cutoff | Matched | Missed | Extra | F1 |
|---|---:|---:|---:|---:|---:|
| Previous pooled calibration | .88 | 553 | 137 | 66 | 84.49% |
| Candidate pooled calibration | .86 | 565 | 125 | 71 | 85.22% |
| Previous G1 and G2 | .88 | 35 | 5 | 2 | 90.91% |
| Candidate G1 and G2 | .86 | 35 | 5 | 3 | 89.74% |

Each cutoff maximizes pooled out-of-fold F1 across the six groups of 29 recordings. Both ensembles use seeds 801 and 802, neighboring courts, weight 12 and soft0to35. Each final fit includes all 29 recordings plus the four auxiliary clips.

## Replay

- G2 serve prep at 6.600 s fell from .925 to .649. The actual 8.192 s serve scored .993 at 8.200 s. G1's first serve stayed at 5.367 s.
- G1's partner throw at 22.272 s remained a hit at 22.267 s (.985 to .975). The candidate's live score was .894. A second downtime call at 46.300 s rose from .872 near that time to .887. The far player redirects a ball while players reset. The live score was .993.
- G1's last reviewed hit at 72.923 s was missed by both models. The candidate's raw peak was at 73.000 s (.888). A +57 ms correction rounded to three ticks, moving the call to 73.050 s, 127 ms late. It separately predicted net peaks at 73.333 and 73.533 s, plus one at 41.783 s. The review has no net labels. These peaks cannot establish the number of net touches or explain the late hit.

## Separate checks

| On 640 held-out simulated timelines | Previous | Candidate |
|---|---:|---:|
| Serve prep calls before the 100 ms contact window | 55 | 13 |
| Serves matched out of 324 | 273 | 294 |
| Hit calls during 84 partner throws | 7 | 5 |
| Spurious hits within 100 ms of a labeled net event | 0 | 1 |

The candidate matched 80 of 101 synthetic net contacts with 194 calls (41.2% precision, 79.2% recall). On the two reserved real clips it matched both annotated net contacts with two calls. Neither model made a spurious hit near those two events. There is no demonstrated reduction in net-related hit errors. Avoid using net calls as an automatic veto.

## Supervision and reproduction

The archive omits the serve flag. Identify high opening contacts with positive time and no incoming flight. Extend the clock by whole source frames where needed. Of 3,072 hosts, 1,543 received a 1.0–1.8 s lift and toss ending at the strike. The toss is live with zero hit target until the final 100 ms of the strike target. Another 389 throws travel 3–15 m during downtime with live and hit both zero. The synthetic pool contains 532 net events. The four auxiliary recordings supply five exact net labels. Uncovered net intervals and uncertain contacts are masked. The fragment decoder emits a separate net score that also enters temporal fusion.

Run the preparation steps in `holdouts.sh` through `activity_context.py`, then run `bash freeze.sh "$PWD/frozen-model"` with the script from `blind/`. Training draws four hybrid crops per step for 800 steps in shuffled cycles. Half the crops with eligible events sample around a toss, throw or net contact. For evaluation prepare test1 and test2 poses and captures as in `holdouts.sh`. Run `python check_net.py --models previous frozen-model` and repeat with `--synthetic`. Use a fixed net cutoff of .5 and 100 ms one-to-one matching. The synthetic test uses 640 separate hosts with training-pool background and adjacent-court donors.
