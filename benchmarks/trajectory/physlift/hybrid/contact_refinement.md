# Geometric timing and candidate verification

The strongest timing result came from requiring agreement across two fit windows. It moved 41 of 636 calls. Matches within 20 ms rose in four groups and held steady in two. The median improved by 0.83 ms, but the 90th percentile worsened by 0.75 ms. All new stages remain opt-in.

## Replay

The [per-group results](contact_results.csv) use the existing 29 development recordings, 690 references and frozen hand_toss out-of-fold peaks. The saved peaks already include soft0to35 and suppression. These results cannot establish the effect of the newer soft35to70_guarded policy. For P/T/V the replay uses the archived both track and restart pose. Other groups use the prepared contact stream and 30 Hz poses. The source hashes and video frame counts were checked, including proxies. Tracks are matched to the recordings but may differ from those used to generate the frozen peaks.

| Timing at .86 | ≤20 ms | ≤35 ms | ≤50 ms | ≤100 ms | Median / P90 ms |
|---|---:|---:|---:|---:|---:|
| Archived | 302 | 431 | 487 | 565 | 18.33 / 59.06 |
| ±180 ms fit | 305 | 427 | 484 | 565 | 18.00 / 60.10 |
| Two windows | 309 | 432 | 487 | 565 | 17.50 / 59.81 |

The [timing fit](contact_geometry.py) searches a 1 ms grid within ±100 ms, sharing a position between two lines and fitting different velocities. Huber residuals limit the influence of outliers. Require three supported observations per side, a constrained minimum, and lower cost than smooth quadratic motion. The second pass requires a ±125 ms fit to agree within 8 ms. The reported uncertainty is a heuristic based on residuals, velocity change and cost profile. A bounce can also produce a kink. Geometry cannot label an event as a strike.

### Candidate classification

Each second-stage fit uses only the designated training recordings and predicts its test group. The development group stays out of that fit. All learned arms use a fixed .43 cutoff, approximately half the archived F1. The original .86 threshold was selected on the pooled development data. Matching is one-to-one at each tolerance. This is exploratory reuse of existing out-of-fold predictions. The underlying detectors that generated other groups' training peaks can have seen the test group. A fully nested evaluation would require new detector training. The two-window check and interval-only variant followed initial inspection of the results.

| Evidence with detector score | Matches | Extras | F1 |
|---|---:|---:|---:|
| Archived detector | 565 | 71 | 85.22% |
| Logistic calibration only | 560 | 69 | 84.91% |
| RGB | 561 | 72 | 84.81% |
| Flight | 558 | 77 | 84.23% |
| Neighbor scores by side | 561 | 69 | 85.00% |
| Flight, neighbors and RGB | 558 | 74 | 84.42% |
| Joint inference with intervals and sides | 565 | 72 | 85.15% |
| Joint inference with intervals alone | 566 | 71 | 85.31% |

- [RGB](contact_rgb.py) found usable crops for 703 of 1,022 peaks at or above .40. It extracts seven frames at 50 ms spacing with fixed player and ball centers. A frozen DINO ViT-S/8 encodes two 80 px crops per frame. The [linear verifier](contact_verifier.py) sees appearance, before/after differences and motion. Its target is agreement with reviewed hit times. There are no independent racket-contact labels. Missing crops receive zero visual features.
- [Ballistic fits](contact_flight.py) use player depth as a soft prior, gravity and up to 850 ms of observations on either side. They supplied 272 incoming and 338 outgoing estimates. Only 112 outgoing fits bracketed a net-plane crossing. Height relative to 0.91 m is a coarse cue. Drag, spin, net shape and collision dynamics are omitted. Neither speed nor net crossing is a veto.
- [Joint inference](contact_chain.py) uses a binary linear-chain conditional random field. Consecutive peaks interact through the time gap and optionally player sides, with no interaction across gaps over two seconds. The interval-only model gained five matched references and lost four. Its UD group dropped from 38 to 35 matches.

The separate G1/G2 diagnostic uses the guarded trim-v1 peaks, which already recover the late G1 contact. It reproduces 36 of 40 with two extras before and after interval scoring. Both G1 errors survive, with scores .940 at 22.267 s and .565 at 46.300 s. Complete archived pose and contact inputs were unavailable for these two clips, so the RGB and flight models were not evaluated on them.

## Reproduction

Run from the repository root with the archived outputs tree, NumPy, SciPy, OpenCV and PyTorch. The encoder uses the local Torch Hub facebookresearch_dino_main checkout and checkpoints/dino_deitsmall8_pretrain.pth. Use an empty cache when changing crop extraction.

```sh
H=benchmarks/trajectory/physlift/hybrid
O=outputs/contact-refinement
.venv/bin/python "$H/contact_rgb.py" outputs "$O/rgb"
.venv/bin/python "$H/contact_replay.py" outputs "$O"
```

The replay writes metrics.json, predictions.json, contact_results.csv and models refit on all development recordings. Use the refits only for new recordings. The following command writes a separate JSON file alongside an existing prepared recording. Omit --model to test timing alone. Use flight+sequence+rgb.npz for the combined classifier with original clip.mp4 and pose stream.

```sh
.venv/bin/python "$H/contact_export.py" "$recording_dir" "$key" \
  "$recording_dir/$key-experimental.json" --geometry --model "$O/intervals.npz"
```

The exporter preserves hit_peaks for trimming. Read contacts for refined times, scores and heuristic uncertainties, and hits_s for the resulting decisions. It refuses to overwrite existing files.
