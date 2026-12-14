# Offline tennis activity sequences

See the [joint frame experiment](joint-frames.md) for the follow-up architecture, court coverage, WASB error replay and optional guarded comparison.

The conservative eight-state experiment recovered 16.4 seconds of downtime in 300.16 seconds of tripod footage while preserving all 16 reviewed live intervals. The equally trained binary control recovered 15.5 seconds. Keep both for comparison. This is a post-review experiment on reused dates. The September T1–T3 test remains sealed.

## What changed

The new Rust generator flag `generate-rallies --activities` produces complete sessions with a single camera and 30 or 60 Hz exposure clock. State transitions and the explicit end time supervise even frames with no measured ball. The states describe the intended activity, independently of the per-observation phase used by the existing hit model.

| State | Simulation | Editing target |
|---|---|---|
| idle | Break with distractors, including adjacent-court motion | Downtime |
| carry | Walking with a ball, a retrieval proxy | Downtime |
| pass | Transferring a ball between players without starting a point | Downtime |
| dribble | Server tapping the ball before the toss | Downtime |
| loose | Out, stopped by net, or left bouncing and rolling | Downtime |
| serve | Toss through first contact | Keep |
| rally | Feed, contact and active flight | Keep |
| delayed_return | Flight after an intentional second bounce until a reachable return | Keep |

The simulator has no human intent sensor. A pass and a deliberate feed can be visually indistinguishable. It models short activities with a common camera, without rendering player intent, fully continuous movement between points or two independently played balls. Labels on real footage describe only live/dead intervals. The eight individual states have **no real-world accuracy estimate**.

The generator produced 1,800 training sessions (27.49 h), 180 development sessions (2.75 h) and 180 check sessions (2.48 h). We replayed intermittent detection availability sampled from the Feb 27 and Mar 6 training footage, retaining only covered spans. The observed 450.75 seconds had 22.81% detection occupancy and 16.7/50.1/1,518 ms median/90th/99th percentile spacing. Post-replay synthetic training occupancy was still 59.59%. These statistics include genuine absence. They cannot measure the detector's miss rate. No test dates supplied noise masks.

The frozen v5b-real model scores label-free inputs. A separate PyTorch temporal network consumes 10 Hz bins of calibrated ray motion, continuity, occupancy and hit/bounce/net peaks. Five residual dilated convolution blocks see 3.1 seconds on each side. Ground truth, pose, 3D fits and player identities never enter this network. The event auxiliary loss trains coarse event readouts during activity learning. Hit timestamps remain the frozen Combined calls. Stage2 and WASB weights were unchanged.

## Controls

Each seed (801 and 802) used 12 epochs. **Activity** uses eight-state supervision. **Robust** adds randomly reduced availability and gaps. **Joint** adds event supervision with weight 0.2. **Joint-real** continues for 48 updates, mixing 12 synthetic sessions and four windows of up to 24 seconds from the existing training review. The real loss sums the probability of all compatible activities before taking the negative logarithm. Coverage gaps are masked. **Binary-joint-real** matches this schedule and architecture but pools the synthetic activity targets into two groups as well. Its individual state IDs have no interpretation.

On synthetic check data, joint-real achieved 92.13% and 92.01% eight-class accuracy. Recall for the specific delayed-return state was only 32.9% and 31.6%. The most likely state was still a live activity on 95.6% and 94.1% of delayed-return bins. The binary controls had comparable pooled live recall. The nominal 10 Hz bins measure activity rather than contact timing.

## Real footage

The initial policy protected every bin with at least 5% pooled live probability and applied two-second margins. Neither seed removed any P2/P3 downtime. On V4/V5, the individual joint-real models lost 18.28 and 27.09 seconds of live video. The direct output of activity_model.py is a diagnostic. Do not use it to trim footage.

After review we averaged the two seeds' live probabilities and combined them with the [existing quiet policy](rally-validation.md). We require both low flight occupancy and low pooled live probability in a centered two-second neighborhood. We preserve 2.5 seconds around evidence and contacts and consider only gaps of at least 2.5 seconds between detected hits. Additional cuts require five seconds of strong flight support across the clip and a linked path with at least half as many observations as the original. Veto cuts touching stalls. These rules are exploratory and cannot guarantee retention on unseen footage.

Downtime removal on clips containing play only, followed by lost live seconds in parentheses.

| Policy | Tripod P2/P3 | Elevated V4/V5 | Historical active clips |
|---|---:|---:|---:|
| Existing two-path quiet | 0.0% (0) | 10.1% (0) | 13.2% (0) |
| Matched guarded motion alone | 32.2% (0) | 23.8% (2.02) | 30.7% (2.24) |
| Eight-state, synthetic activity labels only, guarded | 0.0% (0) | 16.4% (0) | 13.2% (0) |
| Binary-joint-real, guarded | 13.7% (0) | 17.1% (0) | 21.5% (0) |
| **Joint-real, guarded** | **14.5% (0)** | **17.4% (0)** | **21.4% (0)** |
| Joint-real, guarded + pose veto | 6.2% (0) | 4.8% (0) | No paired pose run |

Joint-real guarded removed 16.40/112.79, 25.46/146.21 and 21.64/101.24 downtime seconds respectively. It preserved 187.37, 194.31 and 228.75 live seconds, all 16/15/13 intervals and 30/30/26 endpoint hits. The motion-only control retained every endpoint too, yet cut three live intervals partially. P1 and V3 were excluded for simultaneous balls. The guarded model proposed no cuts there. V1/V2 were downtime-only. See [tripod limitations](tripod.md) for recovered clocks, and [validation masks](rally-validation.md) for source glitches. Historical clips have no stall masks and some inferred boundaries. P2/P3 share one camera and date. V4/V5 share another.

The optional player test reused the existing tracker with YOLO11m pose at 1280, single full view sampled at 10 Hz. Rapid torso or relative wrist movement protects an entire proposed edit with a 1.25-second margin. Missing joints or a missing sidecar supply no evidence. This veto preserved the missed hit in a looser agreement policy on V4/V5 but still lost 0.22 seconds of play. The stricter ball-only policy already preserved all reviewed play. Keep the pose veto off by default.

## Stereo as a training data source

We paired the Feb 27 train2 clip with a second view from the same session. Both 90-second halves selected an 83 ms relative lag with peak-to-median support ratios of 19.5 and 18.8. The existing ray intersection code plus local consistency and motion checks identified 128 overlapping 300 ms windows at 100 ms spacing. Of 39 windows scored in the latter half, five fell in reviewed downtime. They are correlated windows, not independent points. A real flight can occur during a break. We excluded these proposals from training. Next, use triangulated coverage to measure camera-specific detector errors and generate harder synthetic downtime examples. Keep ambiguous windows unlabeled.

## Reproduction on sc4

The run directory is `~/Projects/snufspin-frame-tagger.CFaAGH/activity-v6`. Keep data, scores, masks and checkpoints private there. To replay from scratch use an empty sibling checkout with the same frozen inputs and toolchain. The commands below assume the checkout root. Use available GPUs.

~~~bash
b=benchmarks/trajectory/rally-tagger
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/$b:$HOME/Projects/snufspin-tracker-benchmark/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1
cargo build --offline --locked --release --target-dir target --manifest-path rust/shot-model/Cargo.toml
bin=target/release/snufspin-shot
$bin generate-rallies train.jsonl --activities --rallies 1800 --seed 601
$bin generate-rallies dev.jsonl --activities --rallies 180 --seed 602
$bin generate-rallies check.jsonl --activities --rallies 180 --seed 603
$py "$b/activity_data.py" . ../abcd/reviewed-final/train.jsonl
for x in train dev check real; do
    input=$x-input.jsonl
    if [ "$x" = real ]; then input=../abcd/reviewed-final/train.jsonl; fi
    $bin --gpu 0 infer-rallies ../abcd/v5b-real "$input" "scores-$x" --thresholds 0.55,0.55,0.4
done
for seed in 801 802; do
    $py "$b/activity_train.py" . final-$seed --seed "$seed"
    $py "$b/activity_eval.py" final-$seed replay-$seed
done
$py "$b/activity_decode.py" guarded.json replay-801 replay-802
$py "$b/activity_diagnostics.py"
$py "$b/activity_stereo.py" stereo --prepare
weights=$HOME/Projects/snufspin-players.DrYe14/yolo11m-pose.pt
$py "$b/activity_pose.py" ../validation "$weights" motion-val.jsonl
$py "$b/activity_pose.py" ../tripod/batch "$weights" motion-tripod.jsonl
$py "$b/activity_decode.py" audit-final.json replay-801 replay-802 --with-pose
~~~

### Run the guarded proposal without labels

Use existing reference, linked observations, frozen event scores and video integrity inventory. The label-free command emits activity segments, live probabilities and proposed keep/remove intervals. It writes no edited video. Use a fresh output filename. Optional `--motion motion-tripod.jsonl` enables the paired veto.

~~~bash
d=../tripod/batch
$py "$b/activity_apply.py" "$d/reference" "$d/link" "$d/guarded.jsonl" new-proposals.jsonl \
    final-801/joint-real.pt final-802/joint-real.pt
~~~

Both standalone tripod runs reproduced the aggregate benchmark exactly with and without pose. Checkpoint SHA-256 values in seed order are `37cba6615251ce86f91e2051cb3a7c6df9f8872ceaff692437c79e42d203e1fd` and `b5765e35e53b6f2cc701f2c942ddb8a12d774517dff214f7cb1f6e8b875fb632`.
