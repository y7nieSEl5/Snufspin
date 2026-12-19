# Selecting the ball around a contact

This optional pass starts from the [competitive detector](competitive-hits.md), optionally followed by [near-serve recovery](independent-d.md#post-review-near-serve-experiment). Run it on saved detections, even when the earlier pass produced an empty hit list. The original measurements and the assisted review stay unchanged.

## What a hit needs

[flight_bank.py](flight_bank.py) links strong detections separately and then links all candidates, in each time direction. A detection with mass at least one counts as strong. The weak cache also provides peaks below the component threshold. Keep competing short segments up to 235 ms. Select the measurements around each potential contact locally. Any segment can end without a call.

- **Reversal.** Find when approaching and departing lines are closest. Check their separation, lateral impulse, outgoing direction, player reach and independent measurements on each side. Veto a crossing if the approaching ball continues through the proposed contact.
- **Interrupted return.** A strong approach ending near a player can seed a search for departure without any other accepted hit. Late detections suggest directions. Test how well other observations follow the same receding path. Count each exposure once, require at least five supporting frames over 70 ms and require WASB corroboration. Transient bright pixels can fill gaps. Repeated frames remain correlated.
- **Far toss.** Search back from each measured departure for a narrow descending column consistent with gravity near the far baseline. This allows a gap at the strike, sparse player observations and weak early detections. Reserve this fallback for a pause in play. Without that guard a rally on C1 generated an extra at 55.78 s.
- **Reject an outward path.** A prior call can be removed if the original track follows a coherent path well beyond the projected far sideline, moving farther out, with visible target players out of reach and no competing local contact nearby. Preserve ambiguous cases with inadequate pose coverage. This is a conservative 2D test. A single projection does not establish depth or court ownership.

The output retains prior metadata. Use `hits_s` for the updated list. `flight_rejections` records removed calls. For each addition, `flight_additions` includes the fitted location and measured support as zero-based frame, x, y and strength or motion source. These coordinates use the virtual camera. Keep the added evidence out of reconstruction. This pass selects contact evidence locally and leaves the continuous tracker unchanged.

## Post-review replay

One-to-one matching uses 100 ms. Entries give matches / reviewed marks and the count of extra calls. The D recordings and previous errors informed the rules. These are development results on assisted labels. The primary comparison continues to exclude D3 on every pass. See the [frozen comparison](independent-d.md) for the independent result.

| Set | Competitive | With near serves | With local flights | Adjacent pairs before → after |
| --- | ---: | ---: | ---: | ---: |
| D1 | 7/9 +1 | 7/9 +1 | 8/9 +0 | 3 → 5 of 6 |
| D2 | 3/9 +2 | 3/9 +2 | 6/9 +1 | 2 → 3 of 8 |
| D4 | 1/9 +2 | 3/9 +2 | 4/9 +2 | 0 → 0 of 6 |
| Primary D | 11/27 +5 | 13/27 +5 | 18/27 +3 | 5 → 8 of 20 |
| D3 exploratory | 0/7 +0 | 0/7 +0 | 4/7 +0 | 0 → 1 of 4 |
| All D | 11/34 +5 | 13/34 +5 | 22/34 +3 | 5 → 9 of 24 |
| Earlier U/B/C | 147/154 +6 | 147/154 +6 | 147/154 +4 | 94 → 96 of 105 |
| Earlier P2/P3/T1–3/V5 | 421/452 +20 | 421/452 +20 | 421/452 +20 | 339 → 339 of 380 |

No matched timestamps were removed. Short adjacent pairs require both marks matched with no intervening call. They are a timing diagnostic. The labels do not specify rally boundaries. The six earlier controls trained upstream models.

D1 gained 19.236 s and lost the extra at 23.006 s. D2 gained 29.92, 36.58 and 39.58 s. The outward flight at 14.72 s was rejected. The 17.62 s false call has no such track. D4 gained 23.40 s and still has extras at 26.66 and 27.78 s. C4 and U7 each lost one extra.

## Why D3 changed

The old rescan could retain a point on nearly every exposure and still follow a different ball. Its return fallback also depended on a neighboring call. The new pass found these four contacts from an empty prior.

| Reviewed estimate | Call | Evidence |
| ---: | ---: | --- |
| 12.38 | 12.38 | Twelve strong approach measurements, then one weak WASB peak and five transient brightness peaks along the departure. |
| 33.18 | 33.18 | Descending toss and seven departure measurements, five weak. |
| 40.56 | 40.50 | One early weak observation and a short descending cluster. The toss fit is particularly uncertain. |
| 42.36 | 42.30 | A strong approach followed by a mostly weak outgoing path that reaches strong components again. |

With ordinary components alone the new pass still returned zero. Adding the crop alone also yielded zero. Ordinary components plus weak peaks recovered 42.30 s. Adding the crop to those two recovered both far candidates. Adding motion pixels recovered 12.38 s. The other 27 recordings had the same counts with or without motion pixels. Only two D3 calls fall within 50 ms of the estimates. The 10.42, 13.30 and 44.64 s marks remain unmatched. Use the rough D3 labels for diagnostics only.

## Reproduce

Set `b` to this directory and run from the private D run directory. The optional pixel cache comes from [phase_pixels.py](phase_pixels.py) and must match the same video, virtual lens and exposure clock. Use fresh output names.

~~~sh
python3 "$b/flight_bank.py" raw/d3/contact.jsonl replay/d3-competitive.json \
  raw/d3/candidates.json raw/d3/peaks.json raw/d3/d3-30.jsonl d3-local.json \
  --zoom raw/d3/zoom.json --lens raw/d3/cal.json --pixels raw/d3/d3-pixels.npz
python3 "$b/flight_bank_replay.py" . local-d.json
~~~

For all 28 recordings, regenerate the competitive comparison in the staged joint replay. Set `pairs` to its absolute directory, `controls` to the directory of the six earlier pixel caches, and `b` to an absolute path. The replay reads U/B/C pixels from the sibling `rv/clips` directory.

~~~sh
run=$PWD
(cd "$pairs" && python3 "$b/competitive_replay.py" "$run/current.json" --csv "$run/current.csv")
diff "$b/competitive.csv" current.csv
python3 "$b/flight_bank_replay.py" . all-local.json --pairs "$pairs" \
  --competitive current.json --controls "$controls"
~~~
