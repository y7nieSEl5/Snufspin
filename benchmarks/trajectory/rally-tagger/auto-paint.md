# Automatic court alignment

Using the supplied pinhole camera as a starting point, search rotation against a distance transform of bright ridges in a temporal median. Project the known court to assign line identities. Recenter samples along local normals and robustly refine rotation, position and focal scale. Service lines are reserved for accepting the update. Their alignment score therefore participates in selection. Keep the original camera on insufficient support or weak improvement. No pixel seeds or ball tracks enter the correction.

Six of 13 clips passed (four February 27 and March 6 training clips and both March 22 clips). All six additional views and the validation clip retained supplied geometry. Four candidates failed the score gate and three lacked sufficient paint support. Side views remain a limitation. A pass alone gives no guarantee of accurate depth.

## Frozen replay

Use the same [March 22 stereo reference](paint-check.md) including its manually assigned segments and clock offsets for both arms. Common long-gap shots under the 400 ms policy gave the following median absolute disagreements. The baseline reference shares the input view. The last two columns compare partial speeds in other cameras. Counts overlap.

| Model | n | Landing m | Speed km/h | 57/58 km/h | 57/59 km/h |
|---|---:|---:|---:|---:|---:|
| v3 | 9 | 2.661 → 0.158 | 22.670 → 1.515 | 11.770 → 0.307 (7) | 10.772 → 3.330 (6) |
| v5b-real | 8 | 2.736 → 0.153 | 23.994 → 1.563 | 13.508 → 1.117 (6) | 8.281 → 3.330 (4) |

Of 58 eligible March 22 intervals, strict/adaptive/global timing counts went from 4/23/27 to 6/24/26 and 3/21/25 to 6/22/24 respectively. On 37 other reviewed intervals v3 stayed at 6/14/15 and v5b-real moved from 4/10/11 to 5/10/11. These include training footage. No independent speed or landing validation on those dates. Retain experimental status.

From the sc4 checkout with the same artifacts and environment as paint-check.md, run the following using a free GPU. Camera files, medians and predictions stay in the sibling auto-paint directory.

~~~bash
"$py" "$b/auto_paint.py" 2
"$py" "$b/auto_paint_score.py"
~~~

[Aggregate results](auto-paint-results.json) include proposed parameters even for rejected candidates. Fit and service values are mean proximity scores on a scale of zero to one.
