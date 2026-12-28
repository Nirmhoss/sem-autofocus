# Reproducing the evaluation

[Project overview](../README.md) · [Protocol](protocol.md) · [Reference numbers](../results/summary.csv)

Use Python 3.12 and run commands from the root of the checkout. The model was tested locally on Windows. The source checks require no third-party packages.

## 1. Check the recorded outcomes

```bash
python -m unittest discover -s tests -v
python -m evaluation.analyse
```

The audit reads the compressed JSON paths in [results](../results/), checks their SHA-256 digests and pairs methods by volume and starting coordinate. It verifies all non-bootstrap entries of the three CSV tables without writing files. Two optional tests require numerical dependencies and, for one of them, a model plus raw data. They are skipped when unavailable.

The headline row is `cv physics`. The table's last column gives the reference image count minus the Physics + Original count. The `vol` block reuses the nine most recent volumes with a different model. Keep the two evaluations separate.

## 2. Run inference from images

Create a virtual environment and activate it.

```bash
python -m venv .venv
```

Activate the environment in Windows PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS use `source .venv/bin/activate`. Then install the pinned packages.

```bash
python -m pip install -r requirements.txt
```

Two external inputs are required.

- Extract [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491). Point `SEM_DATA` at the directory containing `volumes.csv` and the `vol_01` through `vol_40` folders. The default is `data/sem_fastgym_v1` under the repository root.
- Obtain the separate release asset `sem-autofocus-weights-v1.zip` and put it next to the repository folder. The source archive excludes fitted parameters. The installer checks the archive hash and each extracted file against [the manifest](../tools/weights.json). It leaves modified model directories untouched.

Example environment variable in PowerShell.

```powershell
$env:SEM_DATA = 'D:\data\sem_fastgym_v1'
```

On a POSIX shell use `export SEM_DATA=/path/to/sem_fastgym_v1`. For one episode, `--data` also accepts the directory directly.

```bash
python -m tools.weights ../sem-autofocus-weights-v1.zip --split vol0
python run.py --volume 32 --start -3 0 -3
```

The output should end with `success | paid images 13` and `Exact trace match`. The simulator sends images to the controller. The runner compares the resulting path to a saved path after the episode. The terminal prints both relative coordinates and the evaluator's target-relative offsets for debugging.

## 3. Check all six models

```bash
python -m tools.weights ../sem-autofocus-weights-v1.zip
python run.py --protocol cv --volume 14 --start -3 -4 1
python run.py --verify sample --workers 2
python run.py --verify all --workers 2
```

The volume 14 example is an intentional miss. A trace match means the failure was reproduced. The sample checks 436 paths. The full option uses all 31,907 model episodes across the overlapping protocols and takes considerably longer. Each worker loads its own model. Use one worker if memory is limited.

The default protocol selects the date model `vol0` for volumes 32–40 and the assigned CV fold for earlier volumes. Choose `--protocol cv` for the main five-fold result. The target-relative start is an argument to the simulator. The policy observes positions relative to its first image.

## 4. Rerun the baselines

These commands require raw data and Python dependencies. The released PPO and the referenced simulator code are included under [vendor](../vendor/). No Physics + Original weights are needed for this step.

```bash
python -m evaluation.benchmark --volumes 1 --workers 1
python -m evaluation.benchmark --workers 2
python -m evaluation.ppo50 --workers 2
python -m evaluation.check_reproduction
```

The first command is a one-volume test. The next command reuses completed volume files from the same recorder version. Extended PPO replays the original timeouts and verifies the first 20 actions against the frozen PPO trajectories. The comparison checks the new paths under `reproduced/` against the originals in `results/`. These scripts never train a new policy.

## 5. Rebuild derived reports

```bash
python -m evaluation.analyse --write
python -m tools.report
```

These commands overwrite the three tracked CSV tables and [interactive report](../demo/report.html) from the frozen trajectories. The bootstrap calculation uses NumPy and a fixed seed. The `recorders` hashes in [provenance](../results/provenance.json) identify the original scripts used to capture those files. In this repository the scripts have been reformatted and adapted to the local directory layout. Reproduction compares the actual paths and outcomes.
