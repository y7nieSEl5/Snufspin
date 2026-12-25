# Stroke review

From the repo root run `.venv/bin/python -m benchmarks.stroke_review.review --open` or use the adjacent macOS launcher. Local data stays in `outputs/stroke-review`. Export downloads the latest review per shot as JSONL. Back up `labels.sqlite` before changing datasets. Use a separate root for a different queue.

Space accepts the visible attributes. Correct any field before saving. A question mark leaves that attribute unlabeled. Invalid excludes a non-hit, Unsure excludes a whole ambiguous example, and Skip leaves it pending. The green marker indicates the previously reviewed contact. More context shows five seconds of lead-in where available. Zoom follows the predicted contact location with a fixed crop. Double-click the full view to choose a different center.

- Choose Overhead serve for a conventional service motion, including faults. Select Groundstroke and Yes for a confirmed underarm service attempt. Look for a self-release initiating play. Gaps, clip boundaries, practice feeds and partner throws are insufficient. A second service attempt also counts as a start here.
- Use Volley for airborne rally contacts, including high backhand blocks. Use Overhead for a smash after a bounce. Keep side and spin unknown if unclear.
- The reviewed swing and start flag live in `label`. The derived display category lives in `result`. The original prediction stays separate. The production event detector exports hits and net events, with no verified service-start output. This workflow only resolves underarm serves from reviewed starts.
- Run `.venv/bin/python -m benchmarks.stroke_review.score` after reviewing. It reports known labels, predictions, correct calls and confusion counts. Unknown reference attributes are excluded. Missing predictions count against coverage. Spin is family-specific. Assisted review can bias agreement. Blind items hide our prediction, though source videos may have baked-in graphics.

## Rebuild the pilot

Use Python 3.11+, NumPy and ffprobe. The local cache contains `full.gz`, `refs.json` and `release/<clip>/{events,physics,shots}.jsonl` from the same selector run. Run `.venv/bin/python -m benchmarks.stroke_review.prepare` from the repository root with the matching videos under outputs. This regenerates the queue and frame metadata. It runs the checkout classifier using the default right-hand assumption and archived detector inputs. No new pose, flight or handedness inference is run.

Only unambiguous matches within 100 ms of an existing hit mark enter review. This conditions the sample on detection and excludes misses and unmatched extras. The pilot samples up to 24 examples per clip prefix, treating the three pilot recordings separately. P2 and P3 are held out from future stroke training. This is a recording split with no guarantee of player independence. The existing replay pipeline has seen these recordings. Scores measure classification on matched events only.

## First motion benchmark

Run from the repository root using the environment with CPU PyTorch and NumPy.

```sh
.venv/bin/python -m benchmarks.stroke_review.motion
.venv/bin/python -m benchmarks.stroke_review.metrics
.venv/bin/python -m benchmarks.stroke_review.predict RUN_FOLDER PLAYERS_JSON
```

The experiment reads the local corrected December snapshot and the replay caches described above. It writes normalized targets, per-shot predictions, three checkpoints and metrics under `outputs/stroke-review/motion-v1`. The optional prediction command reads events.jsonl and shots.jsonl plus a matching player file. It emits raw side candidates for directed contacts with pose evidence. Suppress side on serves downstream. Scores are uncalibrated. The default replay is unchanged.

For this batch only, unmarked starts mean no. There are 55 starts and 483 non-starts after exclusions. We use the swing before point-level interpretation, so a groundstroke opening stays a groundstroke motion. Spin is excluded. The start baseline counts only heuristic serves because the event detector lacks explicit point starts.

Each model sees 41 samples from 1.5 s before to 0.5 s after detected contact. Inputs are confidence-weighted upper-body joints and ball detections relative to the torso, scaled by box height and oriented by camera and court end. The family and start heads additionally see detector gap, heuristic arrival evidence and court depth. A preceding gap can reflect a miss. No handedness estimate is used. Training uses inverse square root class weights, masking unknown side labels. The ensemble averages three seeds.

Development predictions leave out each of B, C, D, E, the three pilot recordings together, T, U and V. P2/P3 are always excluded from fitting. The saved models train on all 445 development examples. Results below count abstentions as misses. The fill variant retains heuristic side calls and fills blanks with the learned model. It was examined after seeing initial results.

| Side benchmark | Heuristic | Learned | Fill |
|---|---:|---:|---:|
| Grouped development | 358/425 | 400/425 | 401/425 |
| P2/P3 | 45/89 | 73/89 | 67/89 |
| Blind subset across both | 22/26 | 24/26 | 23/26 |

Most labels were prediction-assisted. The blind subset has only groundstrokes and no starts. Neither it nor P2/P3 measures rare-family recall. Grouped development family macro F1 fell from 0.764 to 0.456. The learned start head found 5 of 10 P2/P3 starts with 6 false calls. Keep family and point-start outputs experimental.
