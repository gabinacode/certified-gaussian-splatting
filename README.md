# Camera localisation bounds in 3D Gaussian Splatting

**Gabin Bruniaux** · Independent research prototype

[Experiment protocol](data/protocol.json) · [Quadratic compositing](experiment/compact.py) · [Results by test](data/all_trials.csv) · [Reproduction guide](docs/experiment.md)

Can a neural network estimate the lateral position of a moving camera to within **1 cm** everywhere along a path? This experiment tracks a single camera displacement through the renderer and a trained GateNet pose estimator. It measures how much of each path a verifier can cover within a fixed time budget.

## Results

Across 24 paired tests on one scene, the quadratic implementation verified **57.16%** of each path on average, compared with **49.74%** for the optimised Abstract Rendering baseline. At 30 seconds it covered more of the path in 11 tests and tied in 13. Both approaches certified the same seven paths in full.

![Paired coverage for every centre, radius and rendering variant](docs/coverage.svg)

| Decision budget per test | Quadratic mean | LSR + CROWN mean | Full paths, quadratic | Full paths, baseline |
|---|---:|---:|---:|---:|
| 10 seconds | 33.33% | 22.92% | 5/24 | 5/24 |
| 30 seconds | 57.16% | 49.74% | 7/24 | 7/24 |

Coverage is the fraction of a continuous interval for which the verifier established the error bound. An unverified section might still meet the tolerance. Each test receives equal weight, including those with zero coverage. The two budgets are cutoffs on the same recorded run.

## Reproduce the result

Run the following from the repository root with Python 3.11 or later. This step uses only the standard library and the recorded data.

```sh
python3 analyse.py
```

The script audits 130 trials and 1,006 evaluated cells, checks the charges against the logs, reconstructs the accepted intervals using exact fractions and compares them with the archived table. It also checks the two weight files and the figure. Use `python3 analyse.py --write-chart` to regenerate the SVG.

To check the compositing code on CPU, install PyTorch and SymPy in a virtual environment and run the polynomial tests.

```sh
python3 -m pip install -r requirements-kernel.txt
python3 experiment/verify_kernel.py
```

This checks 48 colour-channel examples using exact root counts on continuous intervals. [GPU setup and input hashes](docs/experiment.md) are provided for fresh measurements.

## What changes in the renderer?

A camera moving sideways changes many pixels together. Each channel is represented as a quadratic in the **same** normalised displacement, plus a bounded remainder. Compositing keeps terms up to degree two and transfers the discarded terms to the remainder. Expressing colours relative to a local reference helps avoid counting the same opacity uncertainty twice. The network bounds then use that shared displacement to compare the estimated position with the true one.

The comparison uses the [Abstract Rendering](https://arxiv.org/abs/2503.00308) linear relaxation with an optimised prefix operation. Both methods receive the same projection bounds and subdivide unresolved intervals. The approach draws on established [Taylor model verification](https://arxiv.org/abs/2112.09197) techniques.

## Limits

- Four camera centres, three radii and two rendering variants all use the same `mini_line` scene. The test covers lateral translation with fixed depth order and 16 × 16 images.
- At the smallest radius, removing the quadratic term while retaining the same colour treatment left average coverage unchanged. The comparison cannot isolate the quadratic term as the cause of the gain.
- Certificates assume valid CROWN bounds in real arithmetic. The exact kernel checks do not establish end-to-end IEEE floating-point or CUDA soundness.
- Follow-up radius trials have separate budgets. Their results are excluded from the fixed-grid averages above.
