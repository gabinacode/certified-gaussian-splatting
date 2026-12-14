# Reproducing the camera experiment

## Reading the evidence

The target is a lateral localisation error of at most 0.01 metres for **every** camera position in a closed interval. Each centre and radius defines one test per rendering variant. The variants use different frozen GateNet weights. The original measurements used Python 3.12.3, PyTorch 2.11.0 with CUDA 12.6 and an RTX 3070 Laptop GPU.

For each trial, the verifier starts with the entire path. When it cannot prove the property, it bisects the interval and continues breadth first, up to depth six. A successful cell at depth *d* covers exactly 1/2ᵈ of the path. Only disjoint successful cells completed by the cutoff count. The time accounting charges both methods in full for any shared setup and projection work. Late computations still incur costs.

| File | Contents |
|---|---|
| [protocol.json](../data/protocol.json) | Frozen grid, tolerance, time limits and method names |
| [trials.jsonl](../data/trials.jsonl) | Trial summaries with accepted leaves as triples of depth, index and elapsed time |
| [cells.jsonl](../data/cells.jsonl) and [overheads.jsonl](../data/overheads.jsonl) | Cell results, time charges and cleanup time |
| [all_trials.csv](../data/all_trials.csv) | Original fractions and costs, including failed attempts |
| [followup_protocol.json](../data/followup_protocol.json) and [followup_radius.csv](../data/followup_radius.csv) | Separate checks of two selected radii |
| [radii_after_confirmation.csv](../data/radii_after_confirmation.csv) | Radius estimates after the extra confirmation budget |

The 130 trials comprise 48 fixed comparisons, 24 additional ablations, 48 radius searches and 10 confirmation runs. Only the first 48 trials enter the 24 paired comparisons. The two selected confirmation cases succeeded with both methods. A failed search does not establish an upper bound on the true robust radius.

The ablations compare degree one and two, each with and without colour centring. Degree one moves the quadratic term to the remainder after every multiplication. It retains the same storage layout. Use the ablation for precision comparisons, not for estimating the speed of a dedicated linear implementation.

## Fresh GPU measurements

The bundled runner covers the fixed grid, its ablations and the optional initial radius search. The later confirmation study is archived as data only. Timing depends on hardware and system load. Keep the GPU free of other workloads during a run.

Use a Python 3.12 environment with CUDA-enabled PyTorch 2.11.0. The optional imports use the upstream source trees directly. The commands below assume a POSIX shell in the repository root.

```sh
python3 -m pip install numpy==2.5.2 scipy==1.18.1 sympy==1.14.0 graphviz==0.21 appdirs==1.4.4 packaging tqdm
mkdir -p external/assets/scene
git clone https://github.com/IllinoisReliableAutonomyGroup/Abstract-Rendering.git external/upstream
git -C external/upstream checkout --detach c0c4b858a35185ec74d821f30e9a5b00713ffb2c
git clone https://github.com/Verified-Intelligence/auto_LiRPA.git external/vendor
git -C external/vendor checkout --detach e3930353a3589f7d10879f1e71223d1eefb57196
```

Obtain the original [scene checkpoint](https://drive.google.com/file/d/1icGwYaatBxxKS4FYVJVF0Mg3ia7_SFtf/view) and [camera transforms](https://drive.google.com/file/d/163vE_qGQa2DOHKnthPMvNAfkFvyoxCa0/view) from the Abstract Rendering project. Save them as `external/assets/scene/mini_line.ckpt` and `external/assets/scene/dataparser_transforms.json`. These external sources and assets remain subject to their authors' terms. The two small trained pose-network state dictionaries are included in [experiment/weights](../experiment/weights).

Check the external file hashes and run both variants sequentially. Start with a fresh `runs/` directory. The runner keeps new logs separate from the archived data.

```sh
python3 experiment/check_inputs.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CROWN_RAY_BATCH=32
python3 experiment/run.py --renderer analytic --stage fixed
python3 experiment/run.py --renderer concrete --stage fixed
python3 analyse.py --runs runs
```

The optional radius search uses the preceding fixed trials and has its own budget.

```sh
python3 experiment/run.py --renderer analytic --stage radius
python3 experiment/run.py --renderer concrete --stage radius
```

## Implementation

- [compact.py](../experiment/compact.py) implements the colour and transmittance composition tree with bounded remainders.
- [interval.py](../experiment/interval.py) and [batched.py](../experiment/batched.py) select scene elements and bound their projections.
- [benchmark.py](../experiment/benchmark.py) and [prefix_fast.py](../experiment/prefix_fast.py) implement the optimised comparison and the GateNet error bounds.
- [ablations.py](../experiment/ablations.py) controls degree and colour centring.
- [run.py](../experiment/run.py) schedules trials and records charges. Paths and file organisation have been adapted for this repository. The recorded data comes from the original experiment.
