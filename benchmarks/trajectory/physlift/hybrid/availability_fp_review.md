# Review of 68 unmatched hit calls

Downtime is the largest group, with 30 of 68 calls. Try real between-point negatives and player activity supervision first. Keep a separate check for timing around true swings. Treating those examples as downtime would train against real contacts.

| Likely explanation | BC | UD | All | High or medium confidence |
|---|---:|---:|---:|---:|
| 1. Between points, serve preparation, pickups or drill resets | 18 | 12 | 30 | 22 |
| 2. Adjacent court | 6 | 5 | 11 | 9 |
| 3. Court bounce | 3 | 2 | 5 | 4 |
| 4. Possible clutter or disconnected fragments | 1 | 2 | 3 | 0 |
| T. Likely early or late call on a real stroke | 12 | 3 | 15 | 15 |
| N. Apparent net impact or drop | 3 | 1 | 4 | 4 |
| Total | 43 | 25 | 68 | 55 |

The [event table](availability_fp_review.csv) contains one best visual interpretation per call. H, M and L denote high, medium and low confidence. A short visual review cannot establish causal attribution. In particular, real downtime and background play can coincide. When the dominant stream visibly tracked another court, ownership took precedence. Low confidence includes uncertain drill feeds and possible clutter. There is no verified measure of track fragmentation in this review.

The original [branch audit](availability_fragment_calls.csv) covered 25 of the 68 calls. Replaying the availability experiment for BC and UD reproduced all 25 timestamps and each clip's extra count. Run [the exporter](false_positives.py) after fold scoring with the published availability tables to recover the numerical fields in extras.csv. Both folds used .84, 180 ms peak suppression and one-to-one 100 ms matching. Offset is prediction minus nearest label in milliseconds. Weight is the mean fragment logit weight over both seeds. Branch probabilities are averaged separately.

I inspected before, center and after frames with time-colored ball observations, selected tracks and fragment association overlays. D2 at 44.8 and 47.3 s shows a seated player between points. U6 at 5.817 s shows the selected track on the left court while the server holds balls. Nine of eleven suspected wrong-court calls gave more weight to the anchor. Court ownership should cover both streams.

Thirteen calls were 101–200 ms from a still-unmatched label. Two more likely timing cases were 212 and 232 ms away. These remain scored errors. Net impacts are listed separately because the trajectories terminate or drop at the net and do not establish a court bounce. Even combining net events, court bounces and all possible clutter gives 12 cases. This sample provides little evidence for prioritizing linker replacement over activity and timing.
