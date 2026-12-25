# Can a sound confirm a visual hit?

Strong onsets help distinguish reviewed downtime from real play. The current evidence supports keeping a visual fallback on every recording. Automatic retiming lost eight matches at 10 ms, and promoting weaker visual peaks recovered no hits. The experiment leaves AnchoredPathNet, its checkpoints and downstream timing unchanged.

## Source and synchronization audit

The 29 development recordings have 690 reviewed hits. The frozen out-of-fold hand_toss peaks use soft0to35 and the .86 threshold. The [68 reviewed errors](availability_fp_review.md) came from an earlier detector. Its 30 downtime calls are a separate diagnostic set, even though the current detector also happens to have 30 extras on audio-bearing recordings.

- B, C, D, E and U1–6 have 22 verified audio copies. Check both the proxy identity in the audio manifest and the actual file digest. Use the longer C review clips. Their audio covers 229 hits including 74 of the 125 misses. All 30 downtime calls and 15 timing examples have audio.
- The hash-matched T originals and U7 camera file have no audio stream. P2/P3 were recovered from an unindexed source with a missing moov atom. No trustworthy decoded audio clock was available. The V5 original starts both streams at zero but their durations differ by about 12 seconds. Decoding the benchmark window beginning at 8100 s produced repeated AAC errors. These seven cases are explicitly excluded, never assigned a silence score.
- [Stream audit](audio_clips.csv) includes G1/G2 separately. Each usable development copy starts both streams at zero. This cannot establish physical sync. The decoder preserves timestamps through AAC decoding and resampling, relative to the first video frame. Tests cover no stream, silence, AAC priming and a 125 ms delayed stream.

For each court half, estimate propagation from camera center to the median player distance, assuming a 1.2 m impact height and 343 m/s. Use the baseline center if pose is absent. The microphone may be elsewhere, the player may be away from the contact point and the visual peak itself has error. A single transient cannot identify its court or side.

Estimate residual lag using visual peaks ≥.90 only. Where visual association supplies a side, use that delay, otherwise search both. Smooth the clipped onset response at 14 ms and search ±500 ms. Require at least six anchors, a peak away from the boundary, agreement of each chronological half within 45 ms of the pooled estimate, contrast ≥3 and an empirical tail fraction ≤.01 under 499 independent circular shifts of the lag curves. This is a conservative stability heuristic. It cannot certify absolute synchronization, correct nonlinear drift or rule out a shared visual timing bias. A rejected clip may simply have too few hits.

Only B3, B4, B5, C1 and E2 passed, with residuals of −2, +32, +2, +42 and +4 ms respectively. This leaves only 16 misses and six reviewed downtime calls on accepted recordings. G1 failed the contrast check. Its two errors had weak propagation-only scores, but timing uncertainty prevents treating them as verified silent events. G2 passed at +56 ms. Neither G clip has complete pose inputs for the ownership test.

## Zero-training probe

Compute positive spectral flux on mono 16 kHz audio in 12 ms Hann windows every 2 ms, using 250 Hz to 6 kHz. Score each event by the maximum log(1 + flux / local floor) within ±40 ms of the expected arrival. The floor is a one-second moving average after clipping extreme flux. This is transient contrast, not calibrated SNR or a hit probability. The two-delay variants take the maximum over both windows.

| Positive vs negative | Counts | No shift AUC | +50 ms | +20/+90 ms | Player delays |
|---|---:|---:|---:|---:|---:|
| Matched reference vs reviewed downtime | 155/30 | .669 | .759 | .870 | .861 |
| Matched detector peak vs reviewed downtime | 155/30 | .669 | .727 | .871 | .856 |
| Missed reference vs reviewed downtime | 74/30 | .548 | .587 | .714 | .691 |
| Matched detector peak vs current extra | 155/30 | .650 | .680 | .709 | .702 |

[All contrasts](audio_contrast.csv) include comparisons restricted to pairs from the same recording. The two fixed delays control for searching more time. The player-specific calculation showed no clear additional gain. On the same five accepted recordings, AUC for true vs extra peaks went from .786 to .777 after the residual adjustment. The anchors and evaluation peaks overlap, so these numbers are exploratory.

With a tenfold flux threshold and player delays, 68/155 matched peaks, 4/30 current extras, 0/30 reviewed downtime calls and 11/74 missed references had a strong transient. Only eight of 15 timing examples scored higher at the nearest reference than at the original call. The missed reference score uses known times and cannot establish recoverability. At .40–.86 visual peaks the analogous AUC for proximity to any reference was only .557. Five reviewed bounces and four apparent net events are insufficient to validate sound classification.

## Paired replay and outputs

Use the original peak unless sync passes, a visible player can be associated on one side, and that side has a tenfold onset within ±40 ms. Retiming subtracts the side delay and estimated residual. The separate promotion experiment accepts visually owned peaks in [.70,.86) with the same evidence and leaves their times unchanged.

| Development replay | Calls | ≤10 ms | ≤20 ms | ≤35 ms | ≤100 ms | Extras |
|---|---:|---:|---:|---:|---:|---:|
| Visual | 636 | 188 | 302 | 431 | 565 | 71 |
| Retime 42 | 636 | 180 | 301 | 428 | 565 | 71 |
| Promote one | 637 | 188 | 302 | 431 | 565 | 72 |
| Lower visual threshold to .70 | 752 | 193 | 312 | 443 | 593 | 159 |

Run `.venv/bin/python benchmarks/trajectory/physlift/hybrid/audio_probe.py` from the repository root with the archived outputs, FFmpeg and FFprobe. The [summary](audio_summary.json) excludes G1/G2. Local outputs/contact-audio also holds per-event scores, per-clip comparisons, flux arrays and 60 Hz NPZ files. Each NPZ stores the video hash, lag, audio_available, sync_valid, audio_valid per tick and two court-half onset features followed by the validity bit. A tick requires at least fivefold local contrast and support inside the audio clock. Invalid features are exactly zero. The detector does not consume the files.

Before training a fusion head, collect more independently synchronized sessions with real bounce, adjacent-court and downtime labels. Test against the fixed-delay control and preserve the frozen visual output when audio is unavailable. Random audio dropout alone cannot guarantee identical muted predictions after changing shared weights.
