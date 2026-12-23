# MolLift

MolLift generates 3D molecular conformations from a molecular graph and a complete or partial set of atom-matched planar coordinates. A visible atom needs an index and an x,y position. The optional desktop annotator helps a person identify these positions in an image.

The default workflow generates ten candidates and optimizes each with the Solver. It selects the eligible candidate with the lowest Solver objective and refines it once. Candidate selection requires no 3D reference. A single view can be compatible with more than one conformation.

## Run a prediction

From the project root in a fresh Python 3.10 environment, run the following commands. The CPU recipe is tested on Linux. See [installation](docs/installation.md) for macOS, CUDA, the desktop tool and other options.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[refiner]'
python -m mollift models --check
python -m mollift predict --model mollift-drugs --input examples/small_molecule.json \
  --device cpu --output outputs/molecule
```

Read `outputs/molecule/selected.sdf` for the returned structure and `run.json` for the selected index and diagnostics. Choose a new output directory for every run. If no candidate passes all required checks, the run reports a failure and leaves no selected structure.

To run the Solver on saved coordinates or external conformers, see [Using previously generated starts](docs/inference.md#use-previously-generated-starts). The command `python -m mollift solve` supports both oriented starts and graph-only conformers.

For a peptide with measured pixel coordinates and a known scale, use the following command.

```bash
python -m mollift predict --model mollift-peptide \
  --annotation examples/peptide_annotation.json --pixels-per-angstrom 40 \
  --device cpu --output outputs/peptide
```

Both inputs are [synthetic interface examples](examples/README.md). The six bundled checkpoints cover GEOM-QM9, GEOM-Drugs and PDB-Pep, each with Full and Mixed training. For partial inputs, use a Mixed model. The model names and CLI options are listed in the [model guide](docs/models.md).

## Working with the study data

The [code repository](https://github.com/wangy9711/MolLift-release) includes training configurations, inference, data preparation, scoring, paired statistics, tests and the annotation tool. The accompanying dataset is organized into separate ZIP archives. Use the matching release identifiers when citing results.

| Resource | Identifier |
|---|---|
| Software release | https://github.com/wangy9711/MolLift-release/releases/tag/v2.0 |
| Release tag | `v2.0` |
| Dataset version DOI | [10.5281/zenodo.25555992](https://doi.org/10.5281/zenodo.25555992) |

The data record identifies the full commit for this tag. To check the commit in a Git checkout, run `git rev-parse HEAD`.

The evaluation commands read the deposited predictions directly. Use the data record's `figures-tables.zip` for source values and the panel index. The source data requirements differ across analyses.

| Goal | Guide |
|---|---|
| Install pinned CPU dependencies and run tests | [Installation](docs/installation.md) |
| Choose weights and optional model controls | [Models](docs/models.md) |
| Supply atom order, units and visibility or interpret failures | [Inference](docs/inference.md) |
| Mark atoms in an image | [Desktop annotation](docs/annotator.md) |
| Rebuild GEOM inputs or train from a configuration | [Data preparation and training](docs/training.md) |
| Inspect a peptide, verify its source or build the graph cache | [PDB-Pep](docs/pdb_data.md) |
| Recalculate scores, intervals and paired tests | [Evaluation](docs/evaluation.md) |

Source code is distributed under the [MIT license](LICENSE). Follow the terms of each upstream data source for its own materials.
