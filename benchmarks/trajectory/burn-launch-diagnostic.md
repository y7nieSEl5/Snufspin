# Independent drag fit and encoder overfit

Independent launch fits recovered all eight directions with 0.156 m median 3D path RMSE. Both encoder runs missed all four increasing-X shots after 2,400 updates. They fit the four decreasing-X shots within 0.65 m each. The largest error comes from the launch states the encoder learns under this objective. The same decoder can represent these paths when given good launch states.

## Matched inputs and objective

The diagnostic uses eight AD training groundstrokes, four in each court-X direction. It pairs shots by detection count, duration and along-court displacement. Every shot uses the same baseline-midpoint camera, exact calibration and its clean 60 Hz detections. Detections cover at least 96% of each flight. All four pairs have the same detection count within the pair. In the `7619` / `9935` pair, camera, duration and all 76 detection timestamps are identical. The detection coordinates differ by a median of 397.5 pixels at matching timestamps.

Both arms call the same Burn gravity-and-drag decoder, checkpoint normalization and flight loss. That loss combines normalized position and velocity Huber terms over 49 nodes with normalized average-speed Huber loss on the observed interval. The encoder trains only against this flight objective. It retains the production architecture and its training dropout.

Each direct fit has its own six trainable launch values and its own Adam optimizer. It gets two 480-step starts, one at the normalization mean and one at the AD launch label, and the lower-loss iterate is used for that shot. The two encoder runs repeat the same eight-example batch for 2,400 AdamW steps at the production learning rate of 3e-4. One starts from the production initialization seed and the other from the frozen joint drag checkpoint with a fresh optimizer. Encoder snapshots are evaluated without dropout at steps 0, 40, 320, 800, 1,600 and 2,400.

Launch position and velocity errors are Euclidean differences from the AD launch values. Path error is 3D RMSE at the loss nodes. Direction is the sign of end-to-end court-X displacement. Pixel miss is the median Euclidean reprojection error at the input detection times. The diagnostic retains off-image projections and logs nonpositive-depth counts.

## Results

The regression and pixel columns report medians across the eight shots. Each encoder row is one shared model. All projections had positive depth.

| Run | Launch position (m) | Launch velocity (m/s) | Path RMSE (m) | Pixel miss (px) | Direction correct | Flight loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent fit, best of two starts | 0.24 | 1.95 | 0.156 | 10.7 | 8/8 | 0.0119 |
| Independent fit, normalization-mean start only | 0.26 | 2.01 | 0.163 | 11.6 | 7/8 | 0.1009 |
| Frozen checkpoint before overfit | 8.55 | 24.78 | 6.175 | 84.1 | 4/8 | 0.6271 |
| Encoder from scratch, 2,400 updates | 8.15 | 17.49 | 4.157 | 34.6 | 4/8 | 0.3597 |
| Encoder from frozen checkpoint, 2,400 updates | 7.65 | 17.44 | 4.044 | 36.0 | 4/8 | 0.3593 |

Every cell below gives launch position error in m / launch velocity error in m/s / 3D path RMSE in m / fitted court ΔX in m / median pixel miss in px. Positive ΔX points toward the camera. The full log records the true and predicted launch vectors, both independent initializations and all six snapshots per encoder run.

| AD trajectory | True ΔX (m) | Independent fit | Encoder from scratch | Encoder from frozen |
| --- | ---: | --- | --- | --- |
| 2542 | +13.62 | 0.20 / 1.49 / 0.128 / +13.86 / 10.3 | 15.28 / 29.45 / 7.673 / −12.33 / 208.9 | 14.78 / 29.44 / 7.624 / −12.33 / 190.8 |
| 8161 | −13.86 | 0.28 / 2.11 / 0.171 / −13.59 / 12.0 | 0.32 / 2.12 / 0.412 / −13.65 / 14.8 | 0.24 / 2.22 / 0.258 / −13.61 / 14.8 |
| 7619 | +17.58 | 0.46 / 4.07 / 0.323 / +17.20 / 23.1 | 19.56 / 39.75 / 9.666 / −15.50 / 102.1 | 19.88 / 39.65 / 9.690 / −15.44 / 103.5 |
| 9935 | −22.02 | 0.55 / 5.48 / 0.425 / −22.66 / 32.9 | 1.03 / 5.53 / 0.642 / −22.79 / 35.5 | 0.53 / 5.44 / 0.465 / −22.74 / 35.2 |
| 9313 | +15.18 | 0.24 / 1.99 / 0.156 / +14.97 / 8.7 | 16.85 / 35.50 / 8.463 / −13.69 / 33.8 | 16.97 / 35.11 / 8.424 / −13.43 / 36.7 |
| 4611 | −14.35 | 0.02 / 0.21 / 0.018 / −14.38 / 1.5 | 0.30 / 0.34 / 0.193 / −14.56 / 9.7 | 0.26 / 0.13 / 0.239 / −14.43 / 5.2 |
| 9306 | +14.61 | 0.10 / 0.80 / 0.061 / +14.53 / 4.5 | 16.05 / 32.50 / 7.909 / −12.20 / 137.5 | 15.82 / 32.40 / 7.875 / −12.19 / 125.9 |
| 9929 | −15.75 | 0.24 / 1.91 / 0.155 / −16.01 / 11.1 | 0.54 / 2.05 / 0.281 / −16.24 / 11.4 | 0.39 / 1.85 / 0.240 / −16.08 / 10.2 |

The from-scratch flight loss fell from 2.2933 to 0.3597. Every inspected update count still had four directions right, including the original smoke-test budget of 40 and pilot budget of 320. At 2,400 steps, both encoders predicted decreasing X on all eight shots. The warm-start model's median path error was 8.15 m for increasing-X shots and 0.25 m for decreasing-X shots.

Initialization matters for the loss itself. On shot `9313`, the independent fit from the normalization mean also went the wrong way, with 8.41 m path RMSE. Starting at the AD launch reached 0.156 m for the same shot. The other seven independent mean-start fits found the correct direction. A wrong-direction solution can persist under this objective even with six free launch values. The encoder experiment leaves the relative contributions of the objective, optimization and input representation open.

## Reproduction on sc4

Use `~/Projects/snufspin-burn` with the existing AD export and frozen checkpoint.

```sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml --bin snufspin-shot
CUDA_VISIBLE_DEVICES=0 rust/shot-model/target/release/snufspin-shot diagnose-launch \
  data/shots.jsonl runs/frozen/drag-joint-balanced-64e-step320 \
  runs/launch-diagnostic-step320/results.json
```

The sc4 run also retained `runs/launch-diagnostic-step320/progress.log`. All three Rust tests passed. The drag decoder matched its Python reference fixture to 0.000012 m in position and 0.000004 m/s in velocity and passed the finite-difference gradient check. The frozen snapshot checksums passed and inference reproduced the pre-save prediction byte for byte.
