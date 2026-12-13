# CalTennis experiments after v5b

The [aggregate results](caltennis-experiments.json) cover the historical Mar 4, Oct 2 and Mar 9 clips on sc4. They contain 63 hits, 62 bounces and 53 eligible intervals. The new review batch is separate.

## A. Frozen v5b with directional decoding

Both runs used the same weights and thresholds (0.55 hit, 0.55 bounce, 0.40 net). The frame score files matched byte for byte. With `--joint-events --directional`, the decoder keeps the v3 near and far destinations for each incoming and post-bounce state. It scores transitions with event log odds relative to the thresholds. A hit during flight reverses direction. Missed transitions remain possible. This preserves the v5 joint decoder's timing and support rules.

| Decoder | Hits matched ±50 / ±100 ms | Hit calls | Bounces matched ±50 / ±100 ms | Bounce calls | Separated | Downtime hits | Two arcs on matched hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 and automatic physics | 36 / 44 | 98 | 28 / 31 | 37 | 26 | 20 | 16 |
| v5b pooled | 30 / 36 | 96 | 43 / 46 | 96 | 18 | 25 | 16 |
| v5b directional | 30 / 38 | 102 | 43 / 47 | 96 | 20 | 26 | 16 |

Direction added two separated intervals with six additional hit calls. Hit precision at ±100 ms went from 37.5% to 37.3%. Keep v3 as the shot-window control. V5b bounce counts use direct predictions and v3 uses Stage2 output.

## C. Bounce proposals inside fixed v3 windows

Use proposals.py prepare with the v3 result directory, v5b event directory and frozen references. Run infer-real-physics on candidates.jsonl to produce fits.jsonl, then use proposals.py score with the same paths in a fresh run directory. The proposal timestamp is shot-local. Stage2 requires six reliable observations before or at the proposed contact and four after it, with a bounded bracketing gap.

A two-arc fit must stay within 80 ms and 8 px RMS. Rank accepted fits by pixel RMS plus 25 times absolute timing shift in seconds minus log probability. An existing two-arc solution is replaced only for lower RMS. The RMS comparison uses each solution's own sample support. Of 16 windows with supported alternatives, 10 changed.

| Selector | Bounce matches ±50 / ±100 ms | Calls | Two arcs on matched hits | Accurate two arcs on 21 separated single-bounce intervals | Median timing error there |
|---|---:|---:|---:|---:|---:|
| Automatic | 28 / 31 | 37 | 16 | 10 | 5.30 ms |
| Assisted | 29 / 32 | 38 | 17 | 10 | 5.30 ms |

Both recovered some trajectory for 43 of 44 matched hits. The extra bounce did not improve the clean interval subset. Timing and fit availability are proxies for reconstruction quality. There is no independent 3D trajectory reference here.

## B. Review and paired fine-tuning

Clip offsets are seconds from the start of each source. Row numbers in caltennis-split.jsonl are one-based. The two reserve dates are training only. The preview selection aimed to include singles, doubles and drills. Confirm play types during review.

| Role | Date in 2026 | Source rows in review order | Offsets | Minutes |
|---|---|---|---|---:|
| Train | Feb 27 | 29, 30 | 900, 1380 | 6 |
| Train | Mar 6 | 46, 45 | 700, 1020 | 6 |
| Validation | Mar 18 | 55 | 720 | 3 |
| Test | Mar 22 | 57, 59 | 480, 1320 | 5 |

Start each clip with L for live or D for downtime. Mark changes, every racket contact (H), court bounce (B) and net contact (N) for the target play. Include second bounces. Use approximate for uncertain timing. Leave retrieval and adjacent-court play in downtime. Use M for notes about unusual activity or track switches.

On training and validation clips, select each hit and check the ring at contact. J advances to the next measured detection. V confirms the first clean outgoing observation at or after the hit. Skip ambiguous or missing observations. The test UI hides points. Finish each clip and export reviewed.json.

The exporter masks ±100 ms around approximate events for their class. For v3, only a verified, precisely timed hit supervises onset and offset. Other detections from that contact until the next hit are onset negatives. Unknown stretches, real cleanliness and real phase receive no supervision. Both trainers use half synthetic replay. On sc4, from the prepared abcd directory after export, use a fresh output directory per run.

~~~bash
tools=benchmarks/trajectory/rally-tagger
bin=target/release/snufspin-shot
v4=~/Projects/snufspin-pose-tagger.ygGsi3
python3 "$tools/caltennis_batch.py" . reviewed.json labeled
mkdir replay
head -n 8000 "$v4/data/train.jsonl" > replay/train.jsonl
schedule=(--batch-size 16 --epochs 5 --steps-per-epoch 16 --seed 831)
"$bin" train-rallies replay v3-real --real labeled --init "$v4/models/ball" "${schedule[@]}"
"$bin" train-rally-events replay v5b-real --motion-features --init ../models/v5b \
  --real-train labeled/train.jsonl --real-validation labeled/validation.jsonl "${schedule[@]}"
~~~

Select thresholds on validation. Report the two March 22 views and historical regression separately. The second test clip has only 302 WASB points in 8,991 frames. Check its live duration during review.

## D. Training-only mining

After training, run infer-rallies with v5b-real on labeled/train.jsonl. Use frame_score.py mine on the training references and corresponding frames.jsonl at the validation-selected hit threshold. Review high-confidence false hits against notes, downtime, nets and repeated bounces. If any qualify, compare a continuation using --hard-negatives against an equal-step continuation from the same checkpoint. Keep validation, test and historical clips out of replay and mining.

## December review results on sc4

[Full aggregate metrics including precision and recall](dec-results.json)

The December autosave includes explicit notes about two-ball play and two clips with no play. Use `python3 benchmarks/trajectory/rally-tagger/dec_review.py . session.json labeled` from the sc4 batch directory with a fresh output name. This applies the reviewed exceptions without changing the session. Exclude train3 before frame 272 and from 4196 onward, train4 from 1656 onward, and the unobservable hit and bounce gap between train2 frames 6795 and 6932. The train2 camera movement and estimated off-screen contacts remain potential sources of noise. The retained spans cover 453 seconds with 60 hits, 49 bounces and 5 nets.

March 18 has only downtime. Use the B schedule above with --fixed-epochs, keeping epoch five and the previously selected thresholds 0.55, 0.55 and 0.40. Validation loss is diagnostic only. All v5 rows use event-only decoding. The v3 row uses the existing ball checkpoint and automatic Stage2 bounces. No verified onsets were present for v3-real.

D used the four training clips only, with a 0.55 mining threshold. Eight false hit peaks qualified, four in downtime. Two were within 15 frames of notes about wrong-ball tracking. From epoch five, compare two three-epoch continuations with seed 832 and the same 16 steps per epoch. The control uses eight synthetic and eight ordinary real windows per batch. The mined arm replaces four ordinary real windows with mined windows. Both use the fixed final epoch.

The tables give matched events at ±50 and ±100 ms followed by the number of calls. Two arcs counts Stage2 two-arc solutions on hits matched within 100 ms. Fit availability alone cannot establish 3D accuracy.

### March 22 test

One 150-second clip contains all 64 hits and 60 bounces. The other 150 seconds contain only downtime. No model called a hit on the empty clip.

| Model | Hits 50 / 100 / calls | Bounces 50 / 100 / calls | Separated / 60 | Downtime hits | Two arcs |
|---|---:|---:|---:|---:|---:|
| v3 | 52 / 58 / 70 | 2 / 5 / 18 | 50 | 4 | 2 |
| v5b | 53 / 59 / 76 | 38 / 48 / 87 | 52 | 7 | 2 |
| v5b-real | 51 / 59 / 63 | 37 / 47 / 72 | 52 | 1 | 2 |
| Continuation control | 54 / 59 / 63 | 38 / 51 / 75 | 52 | 1 | 2 |
| Mined continuation | 53 / 59 / 62 | 38 / 49 / 76 | 52 | 1 | 2 |

### Historical regression

The three historical clips contain 63 hits and 62 bounces.

| Model | Hits 50 / 100 / calls | Bounces 50 / 100 / calls | Separated / 53 | Downtime hits | Two arcs |
|---|---:|---:|---:|---:|---:|
| v3 | 36 / 44 / 98 | 28 / 31 / 37 | 26 | 20 | 16 |
| v5b | 31 / 41 / 132 | 44 / 49 / 101 | 16 | 38 | 13 |
| v5b-real | 27 / 38 / 68 | 40 / 46 / 60 | 16 | 6 | 11 |
| Continuation control | 29 / 36 / 68 | 41 / 48 / 67 | 14 | 6 | 9 |
| Mined continuation | 27 / 35 / 66 | 42 / 49 / 68 | 14 | 5 | 9 |

Fine-tuning reduced false calls but left interval separation unchanged on both sets. Historical recall and two-arc availability declined. Mining removed one more false hit on March 22 relative to the control and lost two bounce matches. There is too little evidence to promote the mined model.

For v3-real, reopen the original review and use Finished · Edit clip on completed training clips. U selects an unverified hit, J steps through measurements and V verifies the first clean outgoing ball. Skip ambiguous observations and the discarded tails. Finish edited train1, train2 and train4 again. The autosave is sufficient for this batch. Use the same fixed schedule with --fixed-epochs after verification. The confirmed empty validation clip supplies only negative onset labels.
