# Spin classification before and after the bounce

The frozen `c-physical` encoder supplies the same incoming estimate to all three classifiers. The Rust inference command can load the validation-selected set of heads from `heads.json`. The output records which head produced the category and its class probabilities. A weak incoming track produces an unresolved category.

| Inputs available to the classifier | AD test accuracy | AD test macro-F1 | ACE automatic accuracy | ACE automatic macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Incoming only | 78.11% | 0.7151 | 75.27% | 0.4594 |
| Add observed rebound in 2D | 78.46% | 0.7199 | 75.27% | 0.4594 |
| Also add fitted impact velocities | 79.15% | 0.7276 | 75.27% | 0.4594 |

The synthetic comparison covers 2,307 views of 769 held-out physical shots. All three policies classified every view. Adding both sources of rebound information gained 1.25 macro-F1 points over incoming only (paired 95% shot-bootstrap interval +0.18 to +2.37 points). The incremental gain attributable to fitted velocities over both image arcs was 0.77 points (−0.15 to +1.64). The richest policy used velocities on 1,140 views, both image arcs on 394 and incoming alone on 773. Restricting velocities to the 112 views that passed the stricter outgoing-speed gate yielded 0.7202 macro-F1. With all three heads trained on the same 5,419 shared-fit views and scored on the same 1,140 shared-fit test views, the three macro-F1 scores were 0.7310, 0.7274 and 0.7382.

On the real tracks, the automatic detector and confidence checks produced a spin call on 283 of 516 labeled shots across ten games. All three policies correctly classified 211 of 211 topspin shots and 2 of 72 backspin shots among those 283. There were 258 incoming-only calls, five using both image arcs, 20 using velocities and 233 abstentions. Using the dataset's supplied bounce times classified 312 of 416 shots with an in-range mark. All three policies scored 0.4557 macro-F1 there, with one correct backspin call in 65. These are transfer results with AD-trained heads. ACE provides annotated broadcast tracks and manual top/backspin labels. Flat predictions count as errors, and real flat-shot performance is unmeasured. [ACE dataset card](https://huggingface.co/datasets/XSpaceCoderX/ACE-Trajectories_noTosses)

## Inputs and scoring

- **Incoming** uses eight time-sampled bearing coordinates in the calibrated image, their time span and the frozen incoming encoder's two predicted spin components. It requires four confidence-selected measurements spanning 100 ms.
- **Both arcs** adds four sampled 2D positions and their time span from a coherent rebound in the existing 150 ms window. It requires at least four confidence-selected detections over 45 ms. Fewer usable observations select the incoming head.
- **Fitted velocities** adds horizontal incoming speed, incoming vertical velocity, and forward, lateral and vertical outgoing velocity from the accepted shared-contact fit. These are fitted features in m/s. The separate speed-publication check is reported as a sensitivity analysis. A rejected shared fit with a supported 2D rebound selects the two-image-arc head.
- AD targets use the signed launch topspin component. The benchmark defines flat as −50 through +50 rad/s, inclusive. The simulator's airborne and impact spin conventions disagree, which limits physical interpretation of a synthetic classification gain. The controlled synthetic comparison uses the existing jittered mark and clean rebound archive. ACE automatic uses the existing WASB automatic split routine on the dataset's visible centers and reads no bounce annotations for that split.
- Three standardized, class-balanced multinomial logistic heads were trained on their eligible AD views. Each training shot has equal weight within its class. Each head's L2 penalty and the preferred deployment policy were selected by routed validation macro-F1. All splits are disjoint by physical shot. Test scores are per resolved view. Macro-F1 averages over three classes for AD and the two labeled classes for ACE. The detailed results contain confusion matrices (rows truth, columns prediction, in backspin/flat/topspin order), coverage, and 2,000 paired bootstrap replicates summarized by percentile intervals.

## Reproduce

The heads in `heads.json` were trained on Alexandra Göppert's [AD-Trajectories](https://huggingface.co/datasets/XSpaceCoderX/AD-Trajectories). The dataset card lists GPL-3.0.

Run from the repository root with the AD archive from the two-arc benchmark and ACE revision `d9482f72009bc69ba9815126d50103df2ca0a1f7`. The recorded feature exports used Burn 0.23.0-pre.3 with the Metal device on the Mac. The standard project binary uses CUDA. The Python scorer joins by view ID and checks split disjointness.

~~~sh
bin=rust/shot-model/target/release/snufspin-shot
out=outputs/spin-class
bench=benchmarks/trajectory/spin_class
python -m benchmarks.trajectory.spin_class.prepare "$out" ad "$EXAMPLES" "$SHOTS"
python -m benchmarks.trajectory.spin_class.prepare "$out" ace "$ACE_ROOT"
for split in train validation test ace ace-auto; do
    "$bin" spin-features "$CHECKPOINT" "$out/$split-inputs.jsonl" "$out/$split-features.jsonl"
done
python -m benchmarks.trajectory.spin_class.compare "$out" "$out/scored"
python -m benchmarks.trajectory.spin_class.verify_fallback "$bin" "$CHECKPOINT" "$bench/heads.json" "$out"
~~~

The fallback check exercises normal single-shot inference with a supported full rebound, then with zero, one and two retained rebound detections. On the recorded run all three sparse cases returned exactly the same category and probability vector as the incoming-only request. The full result matched the offline fitted head within 0.001 probability. [Detailed results](results.json)
