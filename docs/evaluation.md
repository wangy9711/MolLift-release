# Evaluation

Start in the checkout and install `.[evaluate,refiner]`. Add the `validity` extra for PoseBusters. Place the downloaded prediction archives under `data/` and verify their checksums. The `--root` and `--peptides` options accept a ZIP or its extracted directory. Choose a new CSV path for each run. Distances are in Å. Empty measurements remain unscored. The output keeps failed requests so their frequency can be checked.

## Literature illustrations

```bash
python -m mollift evaluate cases --root data/literature-cases.zip --output scores/cases.csv --pb-core
python -m mollift evaluate cases --root data/literature-cases.zip --replay 8UHN --output scores/replay.csv
python -m mollift evaluate cases --root data/literature-cases.zip --repeats --output scores/repeats.csv
python -m mollift evaluate annotations --root data/literature-cases.zip --output scores/annotation-pairs.csv
```

The default `pdb_mixed` analysis covers the 19 original illustrations. Returned candidate slots are one-based here. The stored indices are zero-based. Each visibility region is scored after one global, symmetry-aware alignment with proper rotation. `projection_rmse` stays in the input frame and averages squared residuals over both x and y components of every observed atom.

`--method` selects a model or the ETKDGv3 comparator (`rdkit`). To score independent runs with the first one, two or five starts from the primary `pdb_mixed` batch, use `--budget 1`, `--budget 2` or `--budget 5`. `--replay` runs the Solver and one Refiner call on archived Generator coordinates. Its coordinate differences measure implementation agreement. The archived `rdkit` starts have already been oriented. To use their `raw` array with `solve`, add `--align-starts`. For a fresh prediction from the clicks, extract the archive and run the following commands.

```bash
python -m zipfile -e data/literature-cases.zip data/cases
python -m mollift predict --model mollift-peptide --annotation data/cases/8UHN/annotation.json \
  --sample-id 8UHN --samples 10 --seed 42 --steps 50 --device cpu --output outputs/8UHN
```

A fresh CPU draw can differ from the stored draw even with the same seed. To check the deposited results use the stored predictions. The A1 annotation uses the original clicks with a separate inference run. `--repeats` keeps the 114 runs separate from the original 19 predictions. `evaluate annotations` compares 285 pairs, each on the shared visible atoms for click displacement and on the whole graph for 3D outputs. Its click RMSD uses Euclidean distances between raw pixel positions and the case's A1 scale. Summary values average within each case first. The 19-case analysis includes 9DI4 using the deposited atom correspondence. The sensitivity calculation omits that case because the correspondence is ambiguous.

### Ranking by the initial projection

For the initialization comparison in Figure 5c, use the original, unaligned starts for both methods. For each finite start, hold the scale fixed and fit a proper rotation and in-plane translation to the visible atoms. Select the smallest fitted projection RMSE per xy component. Reference depths enter only the subsequent RMSD calculation.

```bash
python -m mollift evaluate cases --method pdb_mixed --projection-only \
  --root data/literature-cases.zip --output scores/mollift-starts.csv
python -m mollift evaluate cases --method rdkit --projection-only \
  --root data/literature-cases.zip --output scores/etkdg-starts.csv
```

Join the two outputs by `case`. For each of `projection_only`, `GS` and `GSR`, subtract the MolLift RMSD from the ETKDGv3 RMSD. The first column uses the fitted start identified by `projection_slot` (one-based). The next two columns follow the ordinary pipeline, with selection by the Solver objective.

## Peptide adaptation

```bash
python -m mollift evaluate peptides --root data/pdbpep-predictions.zip --output scores/peptides.csv
```

The file contains ten draw scores, the first draw and the minimum across ten draws for each model and fragment. The metric uses fixed atom correspondence and a least-squares proper rotation over experimental heavy atoms only. Cap sites enter neither the fit nor the error. See [PDB-Pep data](pdb_data.md) for input preparation.

### Backbone geometry

Install the training and evaluation extras. Extract `pdbpep-index.zip` and `pdbpep-test.zip` to one directory, here `data/fragments`. Obtain the six `rama8000-*.data` files from [rotarama_data at revision 76aae74](https://github.com/rlabduke/rotarama_data/tree/76aae74c6e1f834775f8df4700c79602c6a8b9ec) under the upstream terms. Put the original files in `data/rotarama_data`. The reader checks the SHA-256 digest of each file.

```bash
python -m mollift evaluate backbone --root data/workflow-predictions.zip \
  --peptides data/pdbpep-predictions.zip --fragments data/fragments \
  --rotarama data/rotarama_data --output scores/backbone.csv
```

This command uses the Full model with complete projections. `GS` and `GSR` refer to the same selected slot before and after relaxation. `reference` uses experimental coordinates. For each stage, sum the columns across fragments before dividing `omega_twisted` by `omega_n` and `rama_outlier` by `rama_n`. Cap atoms are excluded. Residues without an applicable grid do not enter the Ramachandran denominator.

## GEOM target recovery and ensembles

Prepare the [official references and index](training.md#geom-inputs) before scoring. The example below uses GEOM-QM9. Change `ds` to `drugs` for GEOM-Drugs.

```bash
ds=qm9
python -m mollift evaluate geom --root data/geom-$ds-predictions.zip \
  --inputs data/indices/$ds --reference data/references/$ds/test_mols.pkl \
  --method mollift_full_proj --output scores/$ds-target.csv
python -m mollift evaluate geom --root data/geom-$ds-predictions.zip \
  --inputs data/indices/$ds --reference data/references/$ds/test_mols.pkl \
  --method rdkit --output scores/$ds-rdkit.csv
python -m mollift evaluate geom --root data/geom-$ds-predictions.zip \
  --inputs data/indices/$ds --reference data/references/$ds/test_mols.pkl \
  --method mollift_full_proj --ensemble --output scores/$ds-ensemble.csv
```

The method names match the archive directories. Use `--index` for a single zero-based molecule index. The projected target analysis scores the prefixes K = 1, 2, 5, 10 with heavy-atom correspondence and proper alignment. Each K uses its own first K draws for that reference. Graph-only baselines use the first generated conformer for every reference. A graph mismatch leaves an unscored target and contributes zero to fixed-denominator recovery. Only finite RMSDs enter the mean and median.

`--ensemble` uses the separate pool of twice as many candidates as references. The recall direction takes the nearest prediction for each reference. Precision reverses the direction. Coverage uses a strict threshold of 0.5 Å for QM9 and 0.75 Å for Drugs. Matching reports mean nearest-neighbor RMSD. An unscored molecule contributes zero coverage and no matching value. Full pairwise matching on Drugs can take substantial CPU time.

## Workflow and perturbation archives

```bash
ds=qm9
python -m mollift evaluate workflow --root data/workflow-predictions.zip --dataset "$ds" \
  --inputs data/indices/$ds --reference data/references/$ds/test_mols.pkl \
  --output scores/$ds-workflow.csv
python -m mollift evaluate workflow --root data/workflow-predictions.zip --dataset pdb \
  --peptides data/pdbpep-predictions.zip --output scores/pdb-workflow.csv
python -m mollift evaluate sensitivity --root data/projection-sensitivity.zip --dataset "$ds" \
  --inputs data/indices/$ds --reference data/references/$ds/test_mols.pkl \
  --source data/rdkit_folder --output scores/$ds-sensitivity.csv
python -m mollift evaluate sensitivity --root data/projection-sensitivity.zip --dataset pdb \
  --peptides data/pdbpep-predictions.zip --output scores/pdb-sensitivity.csv
```

Use `--method` and `--ratio` together or individually to restrict a workflow run. The workflow scores include the first initialization, lowest finite error, lowest eligible error, the selected Solver output and the delivered structure. An eligible oracle minimum over separately refined candidates is an offline diagnostic. The prediction code refines only the chosen Solver candidate. The fixed-xy comparator restores masked fixed coordinates from the same reference view before scoring. For sensitivity, the 11 additional GEOM targets per dataset require upstream molecular records. The archived perturbation field and condition parameters reconstruct each observation.

For `cases` and `workflow` add `--pb-core` to check the returned structure. With an explicit argument (`first`, `GS`, `GR` or `reference`) this checks another stage when available. The calculation uses PoseBusters 0.6.5 `mol` settings without the energy and protein checks, with vectorized heavy-atom distance tests. No geometry is minimized. Counts distinguish inactive site types from measured passes. Amide planarity and stereochemical assignments are diagnostic fields. The independent E/Z audit treats absolute dihedral cosines below 10⁻⁹ as unresolved. The inference gate checks the direction of the substituents. `joint` requires a PB-core pass and an RMSD at or below 1 Å for GEOM or 2 Å for peptides and illustrations. A missing prediction fails the joint criterion.

The reference PB-core calculation uses NumPy 2.2.6 with OpenBLAS. In PoseBusters 0.6.5, ring flatness uses the largest signed displacement along a plane normal from a singular value decomposition. A different linear algebra library can reverse the normal, changing some flatness flags even at identical coordinates. Use the [Linux CPU environment](installation.md#reproduce-the-cpu-inference-checks) and install the `validity` extra for direct comparisons.

## Replay a stored batch

`evaluate workflow` uses ten starts by default. For the shorter batches available in `workflow/budgets/index.csv`, use `--budget 1`, `--budget 2` or `--budget 5`. The reported objective and selection come from the corresponding optimization run at that budget.

To rerun the postprocessing for one target, choose the `query` identifier from `workflow/index.csv` or the zero-based `position` from the perturbation package's `index.csv`. The following examples use one GEOM-QM9 view and a peptide perturbation. The first requires the GEOM inputs described above.

```bash
python -m mollift evaluate workflow --dataset qm9 --method mixed --ratio 0.6 \
  --root data/workflow-predictions.zip --inputs data/indices/qm9 \
  --reference data/references/qm9/test_mols.pkl \
  --replay 'qm9:00599e31574a77d5be3fd8ecf0539a9c51fc014661087f785f02bfac60c2beae:ref=3' \
  --output scores/qm9-replay.csv
python -m mollift evaluate sensitivity --dataset pdb --peptides data/pdbpep-predictions.zip \
  --root data/projection-sensitivity.zip --replay 0 --condition 1 \
  --output scores/pdb-replay.csv
```

Workflow replay aligns the graph-only `rdkit` and `ditmc` starts. It preserves the orientation of MolLift draws. The fixed-xy baseline is scored separately and has no Solver replay. Perturbation replay uses all conditions unless `--condition` supplies an index in `conditions.json`. It applies the noise and scale in double precision, then rounds the observed positions to the single precision used for model input.

The archived scores are always computed from the deposited arrays. For `cases`, `workflow` and `sensitivity`, replay adds a second set of columns for the selected slots (one-based), changed eligibility flags, finite masks and maximum absolute differences in the objective and coordinates. `max_delta_R` is empty when either run has no delivered structure. Empty slots never trigger a new sample. Small arithmetic differences across systems can change which step or candidate wins.

## Paired estimates and uncertainty

Use one invocation for each Holm family. The first example compares three branches across both the case and source-article groupings. The second compares first and oracle draws for two model pairs using source chains as sampling units.

```bash
python -m mollift evaluate paired --input scores/cases.csv --unit case \
  --cluster case --cluster article --all-pairs G GR GSR --output scores/case-contrasts.csv
python -m mollift evaluate paired --input scores/peptides.csv --unit query --cluster chain \
  --arm model --metric first --metric oracle --compare drugs_full pdb_full \
  --compare drugs_mixed pdb_mixed --output scores/adaptation-contrasts.csv
```

For a wide CSV use the score column names. For long data specify `--arm` and one or more `--metric` columns. Use `--where COLUMN VALUE` to select one condition, repeating it as needed. If the unit column has repeated observations per arm, use `--average-repeats` only when the intended unit is their mean. A missing replicate score makes that unit unscored. Each contrast records the original and paired counts, each arm's paired mean and the left-minus-right difference.

Each paired target receives equal weight. Entire clusters are resampled for percentile intervals. At most 19 clusters use 100,000 bootstrap samples and all label exchanges. Larger sets use 10,000 bootstrap samples and 19,999 random exchanges plus the observed assignment. The default seed is 42. With fewer than two independent groups the result is descriptive. The adjustment covers all tested pairs, metrics and cluster definitions supplied together.
