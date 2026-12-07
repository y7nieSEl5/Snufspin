# Does spin help recover the incoming arc?

The frozen ray-depth checkpoint supplied the same six spline controls, detection confidences, and camera to every fit. The solver could change all 18 court-space control coordinates. It minimized mean confidence-weighted squared pixel reprojection error (3 px scale), displacement from the initial curve (1.3285 m scale), the prior soft bounce-height residual at the frame-jittered contact time, and a three-axis acceleration residual sampled at 12 interior times. The soft anchor used the same fixed timing draw and height uncertainty in every arm. Incoming path RMSE and average speed error were scored independently on identical frames. The neural network was frozen throughout.

## Physics calibration

We used 3,575 labeled training trajectories, 16 equally spaced velocity samples per trajectory and centered finite differences to estimate acceleration. Least squares gave a common quadratic drag coefficient of 0.045045 per meter and a Magnus multiplier of 0.00082091 for the cross product of angular velocity in rad/s and linear velocity in m/s. Equivalently, the coefficient multiplying the unit spin axis crossed with velocity is 0.00082091 times spin magnitude. Topspin and left sidespin determine the transverse spin vector in the flight frame. The calibration uses the recorded initial velocity to define that frame. Every inference arm uses the frozen spline's initial tangent and holds the resulting spin axis fixed in court coordinates. Even the labeled arm receives only the two spin components. The approximation omits spin decay and axial spin.

Adding Magnus reduced training per-component acceleration RMS from 3.409 to 2.512 m/s². Both arms divide the acceleration residual by the latter scale before squaring. We selected the dimensionless multiplier by equally weighting median validation path and speed errors relative to their values at multiplier 1. The validation subset was selected by a fixed physical-shot hash and comprised 468 views of 158 shots. The drag arm selected 1 from 0.01, 0.1, 1 and 10. At this weight labeled spin improved both held-out scores, triggering the predicted-spin comparison. In a second sweep for the Magnus arm we extended the validation grid to 30, 100, 300 and 1000 since its initial optimum was at the boundary. Weight 10 minimized both validation metrics. The analytic residual Jacobians for both force models matched numerical derivatives to relative error below 2e−10 on a validation example.

## Held-out results

Clean synthetic oblique test views with a supported curve, simulated visible bounce and spin label gave 2,179 views of 742 physical shots. The same 134,732 incoming frame observations were scored in each arm. High spin means a labeled magnitude at least 357.22 rad/s, the training 75th percentile. It covered 513 views of 176 test shots. Every fit converged and retained positive camera depth at the detections.

| Physics and spin source | Weight | Median path RMSE (m) | Median absolute speed error (km/h) | High-spin path (m) | High-spin speed (km/h) |
|---|---:|---:|---:|---:|---:|
| Gravity and drag | 1 | 0.781 | 2.450 | 0.931 | 2.940 |
| Labeled Magnus | 1 | 0.752 | 2.242 | 0.852 | 2.552 |
| Predicted Magnus | 1 | 0.756 | 2.313 | 0.860 | 2.714 |
| Gravity and drag | 10 | 0.786 | 2.779 | 1.065 | 3.350 |
| Labeled Magnus | 10 | 0.684 | 2.060 | 0.793 | 2.439 |
| Predicted Magnus | 10 | 0.733 | 2.382 | 0.826 | 2.608 |
| Shuffled predicted Magnus | 10 | 0.908 | 3.196 | 1.121 | 3.597 |

At matched weight 10 the labeled-spin reduction in median path error was 0.102 m (95% paired shot-bootstrap interval 0.072–0.137 m). Predicted spin recovered 0.053 m (0.026–0.083 m). One fixed reassignment of predictions across shots within each camera region degraded both metrics, supporting shot-specific spin information. The comparison against the separately tuned drag control gives smaller overall predicted-spin gains of 0.048 m and 0.068 km/h. These results apply to the synthetic incoming-arc setting with a visible bounce.

## Reproduction

Run `CUDA_VISIBLE_DEVICES=2 benchmarks/trajectory/bounce-plane/run-magnus.sh ~/Projects/snufspin-physical.k31SCi` on sc4 after staging the existing bounce-plane experiment. The three magnus JSON result files contain validation sweeps, test medians, tails, and the paired intervals. Per-view CSVs live in the physical experiment's runs/magnus directory.
