# Why the WASB control misses contacts

The [frozen control](joint-trials.md) found 133 of 154 reviewed hits with nine extras on 18 U/B/C recordings. Seventeen of the 21 misses were on C. Close inspection identified at least eight far serves among those 17. Two extra calls came within 450 ms of a matched swing. One missed mark was 167 ms from an extra. Keep these timing and duplication errors separate from absent tracks.

![Three examples of the measurements around a reviewed contact](hit-evidence.png)

## How a strong change in velocity can be missed

A strike can reverse a 20 m/s ball without changing its speed. The vector change is then 40 m/s. Even that reversal can look small from behind the baseline. For example, use the estimated C2 camera, contact 1 m above a singles sideline at court y = 1.37 m, and instantaneous velocities (+20, 0, +2) and (−20, 0, +2) m/s. Projecting through the pinhole camera gives the following image velocities in pixels per 1/60 s. Positive image y points down. This is a geometry example independent of shot labels.

| Contact location | Incoming | Outgoing | Vector change | Absolute speed change |
| --- | ---: | ---: | ---: | ---: |
| Far baseline | (−1.30, −1.72) | (+1.33, −0.57) | 2.87 | 0.71 |
| Near baseline, reversed order | (+20.63, +4.51) | (−20.06, −13.29) | 44.41 | 2.95 |

For camera coordinates (X,Y,Z), the horizontal rate is fx times (X′Z − XZ′)/Z², with the corresponding formula for y. Depth, location across court and lift all matter. In the far example both sides move upward in the image. In [phase features](phase_model.py) and [the rescan](reacquire_net.py), horizontal velocity enters as an absolute value. A horizontal reversal of similar magnitude largely disappears. The prior [direction trial](joint-trials.md) retained relative direction and still changed no final matches. Removing only the [outgoing lateral minimum](contact-prior-work.md) added five extras and zero matches. The reviews have no shot-direction labels. We cannot estimate down-the-line recall.

**C4 at 32.771 s** is a low far return. On the independent ball track the fitted velocities change from (−50, +126) to (−102, −468) px/s. The speed changes by 344 px/s and the vector by 596 px/s. The primary track is following a different location, x ≈ 288 versus 1098 at contact. The independent ball event score reaches 0.769. Its phase head reaches 0.841 for bounce, 0.984 for preparation and 0.396 for contact within 100 ms. These are independent scores. The return requires contact ≥0.8. The learned rescan peaks at 0.058 against 0.65. There is no far-arm support here. The classifier saw a downward-to-upward turn consistent with both a bounce and a low strike.

As a sensitivity check, zeroing just the input bounce score within 250 ms raises that contact response to 0.455. Zeroing the three velocity channels instead lowers it to 0.106. Motion already helps here. These artificial inputs probe one decision and give no estimate of accuracy.

## Why there can be two calls

* **C4 at 30.704 s.** [Ball scores](contact_sequence.py) at 30.637 and 30.904 s are 0.450 and 0.428. Both [±180 ms arm windows](swing_support.py) contain the same near-arm maximum at 30.754 s. Each receives +0.25 and clears 0.50. Initial selection has no spacing constraint. [Cleanup](contact_refine.py) looks for a weak first call followed by a strong contact. Here contact scores are 0.89 then 0.13. The first matches 67 ms early and the second is extra. In a replay without sparse arm support, keeping dense timing, the pair becomes one call 167 ms early. Removing pose altogether would not solve timing.
* **C1 at 13.220 s.** Both calls already pass the ball selector. At 12.898 s pooled phase scores favor bounce (0.91) and preparation (0.95) over contact (0.11). The later contact scores 0.96, but its swing response is zero, so the merge fails. Ball evidence is sufficient to raise both proposals and missing pose prevents cleanup.

These were the only two reviewed contacts with two final calls within ±450 ms. Neither lost the match. None of the 21 missed marks had final calls on both sides in that window.

## Why serves disappear

The [dedicated serve path](court_contacts.py) expects a toss column, a departure, a service score of at least 0.70 and no accepted hit 0.5–2.5 s earlier. Proposals within 450 ms of an accepted call are skipped before scoring. Camera cuts can connect unrelated points. Other paths can also recover a serve. The following are examples of where individual paths fail, checked against video and frozen scores.

| Reviewed far serves | Observed failure |
| --- | --- |
| C1 23.153 | The preceding call at 22.288 makes this second serve look like a return to the selector. The far score is also weak at 0.049. |
| C1 53.797 | The far view has no eligible local proposal within 100 ms. The full-frame multi-track proposal has a zero serve score. |
| C1 59.085 | Far service score 0.871. The selected pre-contact column lies only 0.020 above contact at the far baseline scale, below the required 0.35. |
| C2 30.080 | Toss geometry passes on the far view and contact phase reaches 0.860. The service score is 0.445. The independent track alternates between incompatible positions after contact. |
| C2 43.594 | Far score 0.677. Toss height margin 0.347 falls just short of 0.35. The separate motion track jumps from x ≈ 872 to 1076 and back over three frames. |
| C4 6.301 | Multi-track contact phase 0.892, no earlier exchange. Far service score 0.016. The ball rescan fires on time but its own phase reaches only 0.681. |
| C4 23.403 | Ball rescan geometry passes but the service score is 0.673. |
| C4 49.606 | An accepted 49.439 call blocks reconsideration. Removing only that call before court recovery lets the unchanged far branch add 49.606011 with service score 0.988. This is a timing error with usable evidence. |

At C2 52.469 s the far crop also finds a return candidate with event 0.668 and phase 0.957. It fails the crop-only arm requirement (0 versus 0.30). At C4 24.403 s a visible near return has no primary or independent ball samples within 100 ms. These cases require different remedies.

## What the counts establish

* Thirteen misses have no V5b peak ≥0.55 within 100 ms across seven WASB views, compared with 21 of 133 matches. The peak is an event score downstream of ball tracking. This cannot establish a detector failure.
* Seventeen misses stay below 0.65 on both learned rescans in that window. Twelve also lack a V5b peak. Of the remaining four with a threshold crossing, C1 48.338 and B8 7.808 have stronger displaced maxima, C4 49.606 is blocked and C4 6.301 fails phase on the ball path. No on-time learned proposal fails solely at the final flight check.
* Measure velocity separately on each side using linear least squares 20–160 ms from the mark on the independent ball track. Require three measurements spanning 60 ms per side. Call a fit clean when each RMS error is ≤6 px and the extrapolated positions agree within 15 px at review time. These are diagnostics on 1920 × 1088 images. A clean fit can still follow the wrong ball. The counts below exclude sparse and unstable fits from both medians.

| Sample | Clean / total | Median vector change (px/s) | Median absolute speed change (px/s) |
| --- | ---: | ---: | ---: |
| U/B/C matched | 32/133 | 299 | 148 |
| U/B/C missed | 3/21 | 258 | 242 |
| U/B/C extras | 2/9 | 93 | 39 |
| Earlier P2/P3 hits | 15/105 | 610 | 181 |
| Earlier P2/P3 bounces | 36/104 | 647 | 157 |

All 36 clean bounces and six of 15 clean hits turn from downward to upward. The older clips have bounce marks and were used in training. Selection bias and different camera scales limit comparisons. A velocity jump can nominate a contact, but its size alone is ambiguous. Fourteen of 21 misses have unstable fits and four are sparse. Counts by failure stage overlap.

**Next targeted checks.** Evaluate a single timing choice per supported swing, including replacing an early call. Keep genuinely close opposing volleys as controls. For serves, score the toss and outgoing flight jointly across candidate paths and reset point history across edits. For low returns, compare a court bounce that continues forward with a strike that sends the ball back across the net. Use the subsequent flight and optional wrist evidence. Validate these distinctions on stereo tracks before requesting manual direction labels. Leave the default pipeline unchanged.

## Reproduction

From the private [joint replay directory](joint-trials.md#reproduction), run the following with the [paired detector paths](detector-replay.md#reproduction). The script uses the seven WASB views and verifies both saved rescans and their merge. P2/P3 additionally require bounce times in the reference files.

~~~bash
python3 "$TAGGER/hit_impulse_audit.py" "$DETECTOR_REPLAY/paths" > hit-impulse.csv
~~~

The [event table](hit-impulse.csv) lists independent track fits, original track fit status, nearby final calls, event peaks and learned rescan stages. The column named both is the bidirectional ball path. Kept includes inherited calls. Suppressed includes a stronger maximum outside the window or a spacing conflict. Contact and bounce columns report maxima within ±100 ms of the reference. Stage decisions use the actual proposal time. The serve and duplicate traces above use the earlier selection passes and video inspection, separate from this table.
