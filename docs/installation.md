# Installation

Use Python 3.10 or newer. The automated CPU configuration targets Python 3.10.20 on Linux x86-64. A separate macOS arm64 run used Python 3.12.2 and the native PyTorch wheel. Install in a fresh virtual environment and run commands from the checkout containing `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For Linux CPU use the [reproducible recipe below](#reproduce-the-cpu-inference-checks). On macOS use `python -m pip install -e '.[refiner]'`. For CUDA install the wheel matching the driver from [PyTorch](https://pytorch.org/get-started/locally/) before installing MolLift. Use `--device cpu` for the portable CPU path.

## Optional dependencies

```bash
python -m pip install -e '.[refiner,train,evaluate,validity]'
```

| Extra | What it provides |
|---|---|
| `refiner` | Open Babel for GSR and GR. The wheel version is 3.1.1.22. The library can report 3.1.0. |
| `train` | Cache preparation, Parquet and mmCIF readers, reference training |
| `evaluate` | Graph correspondence and coordinate scoring |
| `validity` | PoseBusters 0.6.5 for optional local geometry checks |
| `so3` | e3nn for the QM9-Single SO(3) model |
| `annotator` | PySide6 Essentials and Pillow for the [desktop tool](annotator.md) |
| `dev` | Test and build tools, used alongside `refiner,train,evaluate` |

Use PyArrow 24.0.0 for the deposited Parquet manifests. The tests use NumPy 2.2.6 and RDKit 2025.9.6. RDKit versions affect atom ordering and generated structures. The optional SO(3) and GUI paths were checked with e3nn 0.6.0 and PySide6 Essentials 6.12.1.

## Reproduce the CPU inference checks

The following commands match [the workflow](../.github/workflows/ci.yml) on Linux x86-64. The [constraints](../configs/cpu-ci-constraints.txt) pin direct dependencies, including the CPU wheel of PyTorch. Other platforms need their own native wheels.

```bash
python -m pip install pip==25.3
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -c configs/cpu-ci-constraints.txt -e '.[refiner,train,evaluate,dev]'
python -m pip check
python -m mollift models --check
python -m pytest -q -rs
```

CI verifies the six checkpoint hashes and runs all four pipelines with each model. It also exercises selection failures, input validation, geometry and stereochemistry, training on small test fixtures, checkpoint resume and paired statistics. A full training run, external datasets, optional geometry dependencies, the desktop UI and GPU execution are outside the CPU test suite.

A wheel installs the Python modules. Model files, configurations and example inputs live beside the source code. When running from another directory, point `MOLLIFT_CHECKPOINT_DIR` at the absolute path to `checkpoints`, or supply `--checkpoint-dir`. A custom model path goes in `--checkpoint`.
