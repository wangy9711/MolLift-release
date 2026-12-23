# Data preparation and reference training

Install `.[train]` in the [project environment](installation.md). All paths below are relative to the checkout. Use the matching software and data versions in the [release record](../README.md#working-with-the-study-data). Verify the package checksums before extraction.

## GEOM inputs

1. Extract `small-molecule-inputs.zip` into `data/indices`. The index contains split and molecule identifiers, order checks, observation masks and generation settings. Its README describes upstream files and the separate QM9-Single collection.
2. Obtain `rdkit_folder` from [GEOM](https://doi.org/10.7910/DVN/JNGTDF) for training, replay and the additional perturbation targets. Keep the dataset directories and `summary_qm9.json` and `summary_drugs.json` together.
3. Obtain each benchmark `test_mols.pkl` from the [DiT-MC archive](https://doi.org/10.5281/zenodo.15489212). Put these original 1,000-molecule files in `data/references/qm9/` and `data/references/drugs/`. The matching rows in `upstream_sha256.csv` are named `test_mols_official_1000.pkl`. No manual editing or filtering is needed.

GEOM reference coordinates and projections come from upstream sources. To verify the official file and the ordered conformer contents on the 998 supported molecules, run the following command. Set `ds=drugs` for the second dataset.

```bash
ds=qm9
python -m mollift preprocess references --inputs data/indices/$ds \
  --reference data/references/$ds/test_mols.pkl
```

To recover one indexed view from `workflow_views.csv`, select a `query_id` and its observation fraction. The script aligns the reference atoms to the recorded SMILES, adds hydrogens, recreates the centered rotation and applies the visibility mask. The extra test-pool queries identified in `noise_queries.json` need `--source data/rdkit_folder`.

```bash
python -m mollift preprocess view --inputs data/indices/qm9 \
  --reference data/references/qm9/test_mols.pkl \
  --query 'qm9:00599e31574a77d5be3fd8ecf0539a9c51fc014661087f785f02bfac60c2beae:ref=3' \
  --ratio 0.6 --output outputs/qm9-view.json
```

## Build GEOM caches and train

Upstream GEOM records contain pickled Python objects. Only use trusted, verified files. The converter verifies the dataset summary, reads the indexed paths and checks molecule identity, size and conformer count against `molecules.csv`. It preserves the indexed GeoMol split0 partitions. Each molecule gets a tensor cache and one row in `index.sqlite`. Use a separate output directory for each dataset.

```bash
python -m mollift preprocess geom --inputs data/indices/qm9 --source data/rdkit_folder \
  --trusted-source --split train valid --output data/geom_qm9
python -m mollift train --config configs/mollift-qm9.yaml
```

For GEOM-Drugs use `data/indices/drugs`, `data/geom_drugs` and `configs/mollift-drugs.yaml`. Use `configs/mollift-qm9-full.yaml` or `configs/mollift-drugs-full.yaml` for complete-projection training. The default settings assume GPU capacity for the specified batch sizes. Training logs and checkpoints go to `logs/` and `checkpoints/training/`. Use a unique `run_name` per experiment. To resume from a trusted local `_latest.pt`, enable `train.resume` and keep the schedule, world size and batch configuration unchanged.

The optional `revision-models.zip` includes `configs/geom-qm9-mixed-drop10.yaml` for GEOM-QM9. Sampling uniformly over the configuration's repeated fraction list gives a probability of 0.10 for zero observations and 0.225 for each positive fraction. A zero mask disables both atom and pair observation features and the projection losses.

## Adapt a GEOM-Drugs model to PDB-Pep

Prepare [the training and validation peptide caches](pdb_data.md) and the indexed GEOM-Drugs training and validation sets. The reference trainer mixes peptide fragments with GEOM-Drugs replay. The replay pool is indexed in `drugs/replay_pool.txt`. The peptide configuration specifies the length curriculum, sampling fraction, batch buckets and retention criterion.

```bash
python -m mollift train --config configs/mollift-peptide.yaml
```

Use `configs/mollift-peptide-full.yaml` for Full training. Each initializes from the matching GEOM-Drugs EMA export. This trainer uses one process. The `_best.pt` checkpoint meets the GEOM-Drugs retention criterion. The `_best_pdb.pt` checkpoint tracks peptide validation alone. The retained model is the one used in the study.

## Export inference weights

```bash
python scripts/export_checkpoint.py --source checkpoints/training/mollift-qm9_best.pt \
  --output outputs/trained-qm9.pt --model-name trained-qm9 --trusted-source
```

Only export checkpoints that you created or trust. The exporter verifies strict weight loading and the reloaded EMA tensors. Supply the resulting path to `predict --checkpoint`. The named models in this repository are fixed inference exports and contain no training state for resuming optimization.

## QM9-Single inputs

The architecture and stereo controls use the separate [QM9 collection](https://doi.org/10.1038/sdata.2014.22). Extract the original GDB-9 XYZ files into `data/qm9-xyz`. The `index` column in `qm9-single/test.csv` is the source GDB-9 number. For a complete projection of a selected record, run the following command.

```bash
python -m mollift preprocess single --inputs data/indices/qm9-single --source data/qm9-xyz \
  --split test --id 11 --output outputs/single.json
```

Use the resulting JSON with a [QM9-Single checkpoint](models.md#additional-models). The training configurations in the two optional model packages document their settings. The public reference trainer supports GEOM and PDB-Pep. It does not train QM9-Single models.
