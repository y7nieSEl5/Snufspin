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
