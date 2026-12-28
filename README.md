# SEM autofocus and astigmatism correction

A closed-loop controller for a simulated scanning electron microscope. It gets one grayscale image at a time and must decide **where to move next and when to stop**. Each new image costs one action, including a return to a previous setting.

**[Watch the interactive demo](https://nirmhoss.github.io/sem-autofocus/demo/)** · [Explore the benchmark report](https://nirmhoss.github.io/sem-autofocus/demo/report.html) · [Download model weights (1.01 GiB ZIP)](https://github.com/Nirmhoss/sem-autofocus/releases/download/1.0.0/sem-autofocus-weights-v1.zip)

[![A recorded search on volume 32. The controller reaches the expert setting on image 8, probes four neighbors and returns on image 13.](docs/search.png)](https://nirmhoss.github.io/sem-autofocus/demo/)

*One search from the date split. The graph shows Manhattan distance in grid steps. Only the evaluator can see this distance. Micrographs from [SEM-FASTGym V1.0, Zhang et al.](NOTICE.md).*

**90.73% exact stops · 13.08 images per search · 25,346 starting positions** across 40 recorded volumes in five-fold evaluation.

[Method and limits](docs/protocol.md) · [Results by volume](results/by_volume.csv) · [Run the controller](docs/reproduce.md) · [Attribution](NOTICE.md)

## Replay a search

Open [the viewer (`demo/index.html`)](https://nirmhoss.github.io/sem-autofocus/demo/) to compare Physics + Original and the released PPO side by side in five recorded searches. The first example plays once when you open the page. If your device is set to reduce motion, press **Play** to start. Pause or use the arrow keys to inspect individual frames.

Open [the report (`demo/report.html`)](https://nirmhoss.github.io/sem-autofocus/demo/report.html) to compare methods and sort volumes by difficulty.

**Offline viewing.** Extract the repository and open either HTML file in a browser. Keep the `frames` folder next to the files. Both pages work without the model weights or dataset.

## Reproduce the results

To check the numbers from the recorded trajectories, run this from the repository root with Python 3.12. It uses only the standard library.

```bash
python -m evaluation.analyse
```

This checks the splits, image accounting, final positions and summary tables. For a new search on raw micrographs, download the [model weights from release 1.0.0](https://github.com/Nirmhoss/sem-autofocus/releases/tag/1.0.0) and the [SEM-FASTGym V1.0 dataset](https://doi.org/10.5281/zenodo.25042491), then follow the [inference instructions](docs/reproduce.md).

## How it works

1. **Measure a change in focus.** Capture the start, then one focus step above and below it. A single blurry frame can be ambiguous. The difference between the two probes gives directional information.
2. **Predict a three-axis correction.** Combine changes in directional Fourier power and image gradients with the original triplet features. A tree ensemble estimates a discrete distribution over offsets for focus Z and stigmators X and Y.
3. **Refine and verify.** A learned navigator explores nearby positions. A separate stopping policy uses measured history to decide whether to keep searching, check a neighbor or commit to a measured point.

The final controller is called **Physics + Original**. The name describes the two groups of inputs to its first move. Start reading at [`Controller.run`](physics_original_sem/controller.py), then follow the [first move](physics_original_sem/policy/physics_original.py) and [STOP decision](physics_original_sem/policy/stop_controller.py).

## Results

A successful search must issue STOP **at the expert setting**. Means include failed searches. Every method starts from the same recorded positions.

| Controller | Action limit | Exact stops | Success | Mean images |
|---|---:|---:|---:|---:|
| **Physics + Original** | **20** | **22,996** | **90.73%** | **13.08** |
| Released PPO | 20 | 12,477 | 49.23% | 17.72 |
| Coordinate sweep, radius 2 | 20 | 1,946 | 7.68% | 15.77 |
| Hill climbing | 20 | 887 | 3.50% | 19.55 |
| Released PPO, extended budget | 50 | 21,883 | 86.34% | 21.81 |

At 20 actions the controller used **117,594 fewer images** than the released PPO, a **26.19% reduction**. Among 12,184 starts where both succeeded, it saved 4.26 images per search. [All methods and intervals](results/summary.csv)

**What the comparison measures.** Physics + Original can move multiple axes at once. PPO moves one axis by one or two steps and was trained on all 40 volumes. PPO timed out on 11,603 starts at the shorter limit. Its 50-action result shows how much the budget matters. The performance gap reflects the whole system, including the available moves.

**Where it fails.** Volumes 14, 16 and 21 account for 1,746 of 2,350 failures. Only 14 failed searches ever reached the target. Improving how the controller finds the right neighborhood would address more of these failures than changing when it stops.

**Scope.** The controller was developed on the same collection used for evaluation. Each CV model excludes its eight test volumes during fitting. Specimen identities across splits are unknown. Performance on new materials and physical instruments remains unverified.

## Project scope

This personal project grew out of microscopy challenge 3.25. It contains the frozen inference code, evaluation tools, recorded trajectories and interactive replay. Exploratory training runs are outside this release.

The controller and evaluation live in [`physics_original_sem/`](physics_original_sem/) and [`evaluation/`](evaluation/). [`vendor/`](vendor/) contains the simulator, reference implementations and pretrained PPO from [SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym). See [source credits and licenses](NOTICE.md).
