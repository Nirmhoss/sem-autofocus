# Protocol and limitations

## Scope

This is a fixed-policy evaluation of the SEM-FASTGym V1.0 offline simulator at the pinned upstream revision `95d5048c8623050ba747a8a16940952c23c87350`. No new model training, selection of thresholds or navigation optimization took place in this comparison. The protocol is a local simulator evaluation. Its settings differ from some published benchmark harnesses. These numbers must not be presented as a replication of an entire published leaderboard.

## Observations, decisions and accounting

The simulator returns a 388 × 388 grayscale image. Z controls focus, X and Y control astigmatism. The starting frame counts as image 1. The controller uses ordered image features and coordinates relative to the start. Only the evaluator sees the expert offset and outcome. All methods use the same recorded starts. Moving one or several axes costs one acquisition, including a return to a previous setting. An in-place repeated request also costs an image. The first read of the reset image is reused. Terminal STOP is free. The expert setting must be the current position when STOP is declared. A request past the action budget gives a truncation. Leaving the two-step open-world margin consumes an action but supplies no image. All results include failures. A synthetic image within that margin counts exactly like another acquisition.

Physics + Original was evaluated at 20 actions. For each of the five folds, a model fitted on 32 other volumes searched all starts in eight held-out volumes. The date model used 1–31 for training and 32–40 for evaluation. The 6,561 date starts also occur in the five-fold comparison. The registry of 40 volumes describes 10 specimens without a specimen-to-volume mapping. The splits cannot establish exclusive material holdout.

## Frozen inference pipeline

1. Read the start and the symmetric probes at Z+1 and Z−1 relative to the start. The second displacement is −2 from Z+1.
2. Compute 66 image descriptors including the original sharpness channels, directional gradients and polar spectral power. Combine through-focus differences, curvature and angular harmonics with the original triplet representation. The first displacement model receives 242 inputs. A 64-tree ordinal regression ensemble estimates cumulative probabilities for 10 thresholds on each axis. A median displacement gives the proposed correction.
3. Hybrid20 navigates and refines the candidate using the measured history. The PAIR family of stopping checks can terminate the search early or verify a neighboring position. If the best point is elsewhere the controller pays for the return. The model receives no start offsets relative to the optimum, hidden distances, future images or volume labels.
4. The evaluation uses the original audited trajectories, verified by hash against the saved Physics + Original branch in two existing studies. For this export, selected policies were rerun on the original simulator and 436 trajectories matched exactly, including failures. The 31,907 frozen traces were not all regenerated from raw images during packaging. The full replay command is provided.

## Reference controllers

Each classical function is taken unchanged from vendor/baselines/methods.py. Parameters were fixed before this comparison. These are individual configurations in the upstream grid. No per-fold hyperparameter selection was performed. MAPFoSt, BEACON, GPR, imitation and DeepFocus training are outside this comparison.

| Entry | Configuration |
|---|---|
| Start | Declare the starting point |
| Random | 10 offsets without replacement, radius 1, image variance, seed sequence [42, volume number, lexicographic start index] |
| Coordinate sweep | One pass on each axis with radius 1 or 2, variance after a 3 × 3 median filter |
| Hill climbing | Six neighbors at step 1 with variance |
| Quadratic search | Variance at offsets 0, −1, +1 per axis |
| Nelder–Mead | Normalized variance, simplex step 1, x tolerance 0.5 |
| Released PPO | Frozen plain47_64_64_32 ONNX, authors’ ROI, 47-input observation builder and deterministic argmax. Single-axis steps ±1, ±2 and STOP. All 40 volumes participated in training. |

The classical wrapper charges every measurement and any final move, as in the direct-simulator adapter. It does not declare an unvisited answer for free. It never forces a favorable STOP at the cap. This matters for methods that expect a longer budget. PPO retains its original action vocabulary. Physics + Original has a direct multi-axis interface and can propose jumps larger than two steps. Consequently the result covers navigation, action space and stopping behavior together. It does not isolate a neural architecture effect. The separate 50-action PPO check reuses completed searches and reruns the 11,603 timeouts through the larger budget with an exact prefix check.

Only deterministic image-derived values are memoized. Costs still count every action. Independent checks on four starts in each volume for all eight 20-action reference entries matched the existing project adapters, totaling 1,280 full paths. Reference trajectories were evaluated once per volume and reused for the date slice because their weights and settings are fixed.

## Metrics

In summary.csv and the corresponding volume and split tables, paid is the count of received images, steps counts simulator actions including reset and failed exits. Accuracy and images weight starts equally. Macro gives each volume equal weight. visited counts searches reaching the target at least once. at1 counts actual STOPs with Manhattan distance at most one. under10 and under15 count successful terminations within those image counts at the original cap. They are descriptive completion counts. A different cap could change behavior.

Paired columns compare Physics + Original to the controller named on each row. gains and losses count exclusive successes of Physics + Original and the reference respectively. saved equals reference images minus Physics + Original images. paired_saved restricts this difference to starts where both succeed. We resample volumes with replacement 10,000 times and recompute paired differences using all starts in the selected volumes. Percentile intervals are descriptive. No independence across volumes from the same material is guaranteed. Dates and CV must not be merged.

## Interpretation

The date result of 99.83% describes one acquisition date. Volume 14 alone has 1,007 failures out of 1,331 CV starts. Performance on a new specimen, wall-clock speed on a microscope, actuator travel cost, beam dose and scan noise under repeated acquisition are all unmeasured. An independent material-level evaluation would require specimen identifiers or new data.
