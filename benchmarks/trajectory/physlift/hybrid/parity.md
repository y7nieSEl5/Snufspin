# Initial tripod parity check

This page records the run at `c95e558`. See [the anchored rerun](anchor.md) for the current detector pool and model.

**The selected-path encoder passed. The competing-tracklet model failed.** Keep the production decoder unchanged and defer the seven-arm matrix. [Frozen results](parity.csv) cover P2 and P3 together, one previously studied camera session with 105 hits. This experiment tests a practical threshold for proceeding. It cannot attribute the gains to architecture alone.

| Input and model | Threshold | Matches / calls | Extra | Missed | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|
| Archived v5b-real | .55 | 94 / 114 | 20 | 11 | 85.84% | 87.15% |
| New encoder on the same selected paths | .55 | 96 / 113 | 17 | 9 | 88.07% | 89.49% |
| Selected paths, calibrated | .88 | 95 / 103 | 8 | 10 | **91.35%** | 89.49% |
| Competing paths | .55 | 96 / 134 | 38 | 9 | 80.33% | 84.34% |
| Competing paths, calibrated | .79 | 86 / 100 | 14 | 19 | **83.90%** | 84.34% |

At .55 both new runs found 96 hits. The competing model made 21 more extra calls. At the two independently calibrated operating points it missed nine more hits and made six more extra calls. Its lower AP indicates a ranking problem that changing the threshold alone cannot resolve. The detector stream, association training, poses and temporal fragmentation all changed together.

## Scoring and separation

[gate.py](gate.py) imports the original joint evaluation, revision 312 review masks, selected tracks and archived frame scores. It verifies 94 matches from 114 calls against 105 marks. Both new runs use the historical 180 ms suppression and one-to-one matching within 100 ms. The new models average probabilities from seeds 801 and 802. Each selects its own threshold on T1–T3 by maximizing pooled F1 over .05 to .99 in .01 steps, breaking ties toward the lower value. These three calibration clips never enter gradient updates. Their calibration F1 was 85.51% for selected and 79.86% for competing paths. P2/P3 are excluded from fitting and calibration. Their labels are used for scoring only.

The new selected-path system uses more supervision than the historical model. It trains for 2,400 updates on 8,000 simulated timelines and 600 updates on equal numbers of synthetic and real windows. Real training uses 24 other pilot clips plus the four February 27 and March 6 reviews. The four reviews provide bounce as well as hit labels. Unknown labels stay masked. The comparison uses identical P2/P3 selected observations, not identical training budgets. A weighted binary loss on a soft time target does not establish the true event posterior for an arbitrary score.

## Representation and data

[features.py](features.py) encodes a common 60 Hz grid with signed observation offsets, normalized camera origin, world rays, ground intersection and validity, and separate incoming and outgoing motion at three lags. Simulation retains each procedural camera. For measured clean flight states, projection plus independent one-pixel Gaussian noise per axis replaces the simulator pixel error. This is a controlled noise assumption. Synthetic player context uses two noisy moving body boxes, without wrist keypoints. Real clips with available body boxes use the same relative distances. Training mirrors the court width, drops pose and masks short spans.

[tracks.py](tracks.py) links detections before constructing variable-length rows. [PathNet](path_net.py) applies six temporal blocks independently to each linked ID before pooling overlapping rows with a learned score and an explicit null option. Six more temporal blocks decode hits and bounces. The multi-tracklet adaptation uses 800 updates per seed, four synthetic windows, four real windows and one stereo example per update. It randomly drops entire tracks. It initializes from the passed single-path models. No hard K limit remains. Fragmented tracks can still have different IDs on opposite sides of contact.

* [dense.py](dense.py) processed all 115,574 source exposures in 29 clips, using four overlapping tiles and triplets at offsets −2, 0, +2 wherever both neighbors exist. [zoom.py](zoom.py) filled 13 missing far-court zoom caches. All 29 use full, tiled and zoom observations. Weak peaks were available on 26. Video hashes and frame counts are checked before merging. Within 7 px, the earlier source wins. After deduplication the streams contributed 75,993 full, 31,743 tiled, 5,980 zoom and 59,615 weak observations. The linker produced 39,730 tracklets.
* The 768 hybrid timelines transplant contiguous reviewed downtime in focal-length-normalized image coordinates, keeping the simulated camera and original component masses. This transfers angular offsets, without reconstructing distractors in 3D. Contact-side removals are paired with noncontact gaps. The 244 stereo views exclude March 22. Donor clutter added competition on 2,105 of 10,482 supported positive observations. Other stereo frames are masked when identity is unknown.
* [oracle.py](oracle.py) holds the earlier full, tile and native review inputs fixed. Of 178 visible clicks, 142 had a detection within 12 px. The old eight slots retained 73. Uncapped rows represented 139 within one 60 Hz tick of the original exposure. Three detections lost their individual representation during resampling. This measures access to the observation, not correct neural selection. These 12 cases were selected misses.

## Replay

For these original numbers, check out `c95e558`. Stage the hybrid scripts in a fresh scratch directory on the experiment host with the sibling ball_pool Python scripts under `pool/`. Run `bash parity.sh` with the archived inputs and four visible GPUs. The driver exits nonzero on either failed comparison. Exit 2 after writing `multi.json` is the expected outcome of this run. It intentionally does not launch a larger sweep. The recorded run executed the component commands with overlapping detector jobs and verified the final combined streams before training. The wrapper was syntax checked. All 11 unit tests passed, and the real, hybrid and stereo feature and target arrays passed finite-value checks.

The original [pilot](README.md) is preserved for comparison. These experimental heads do not replace the production tracker, activity model or Stage 2.
