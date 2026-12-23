# Inference

Run commands from the project root after [installation](installation.md). `python -m mollift predict --help` lists the options. Supply one molecular graph and either calibrated coordinates (`--input`) or recorded clicks (`--annotation`). Inference never uses the reference structure.

## Calibrated input

The two [example JSON files](../examples/README.md) illustrate both atom representations. All atom indices start at zero.

| Field | Meaning |
|---|---|
| `smiles` | Isomeric SMILES of one connected molecule. Retain its order and stereochemical tags. |
| `units` | `angstrom` |
| `atom_representation` | `heavy` uses the atoms of `Chem.MolFromSmiles(smiles)`. `explicit_h` uses `Chem.AddHs` on that molecule. |
| `atomic_numbers` | Atomic numbers in precisely that atom order, including any added H atoms. |
| `coords_2d` | An N × 2 array with one x,y pair per modeled atom. Missing rows are zeroed internally. |
| `observed_mask` | An N-element array of JSON booleans. Only `true` rows provide observations. |
| `centering` | `provided` preserves the supplied origin. `observed` subtracts the mean over visible atoms. |

Canonicalizing a SMILES can change atom order. Remap all arrays together when reordering. Matching elements alone cannot detect an exchange of two atoms of the same element. Specify stereochemistry in the graph when known. The Solver and Refiner screen the configurations specified there.

For GEOM-style inputs, include projected H atoms where observed. Peptide and literature inputs use heavy atoms. If the original centered projection is available, choose `provided`, including when some rows have since been masked. For calibrated measurements without an origin, choose `observed`.

## Pixel annotations

The [annotator](annotator.md) exports image-space measurements. The loader subtracts the visible centroid, reverses the image y-axis and divides by the pixel scale. With a known scale, pass `--pixels-per-angstrom`. Otherwise the estimated scale is the median of the ratios of pixel separation to target bond length over visible bonded pairs. Foreshortening can bias this estimate. Provide a known scale when no bonded pair is visible.

```bash
python -m mollift preprocess annotation --annotation examples/peptide_annotation.json \
  --pixels-per-angstrom 40 --output outputs/calibrated.json
python -m mollift predict --model mollift-peptide --input outputs/calibrated.json \
  --output outputs/peptide-calibrated
```

The same conversion runs inside `predict --annotation`. Pixel positions should come from a spatial depiction of a conformation. A conventional flat connectivity diagram lacks the required view information.

## Sampling and selection

The defaults are `--pipeline GSR --samples 10 --steps 50 --seed 42 --solver-steps 600`. Use `--device cpu` or `--device cuda:0` for the Generator and `--solver-device cpu` for the Solver. The Refiner runs on the CPU. Reduce `--batch-size` to lower the Generator's peak memory use.

| Pipeline | How the output is chosen |
|---|---|
| `G` | Return the first draw, with stereo diagnostics. Use `--no-projection` with this pipeline to mask every atom. |
| `GS` | Optimize every draw and choose the eligible one with minimum Solver objective. Break ties by original index. |
| `GSR` | Use the GS choice, refine it once and check the result. This is the default. |
| `GR` | Refine each draw without the Solver. Among accepted results within 0.10 Å of the best per-component projection RMSE, prefer MMFF94s, then MMFF94, then UFF. Minimize energy within that force field. |

The Solver uses the Generator coordinates directly in the observation frame. A single Adam run for each start balances the observed x,y coordinates against geometric and stereochemical restraints. The default schedule allows up to 600 steps. It reduces the projection weight for the first 180 steps. At every step the Solver evaluates the full-weight objective and retains its lowest value for each start. The terms include bond lengths, angles, torsions, planarity, nonbonded separation, tetrahedral orientation, double-bond orientation and graph-derived distance bounds. See [weights and schedule](../mollift_solver/types.py) and [geometric penalties](../mollift_solver/geometry.py).

The program checks the retained geometries once the optimization ends. Solver selection requires finite coordinates and objective, resolved specified tetrahedral centers and agreement with the specified double-bond configurations. After refinement, the program checks the force-field result and stereochemistry again. If refinement fails, GSR reports failure without switching to another candidate. Unusual bond angles or short contacts can remain in a returned geometry.

Random draws normally use consecutive seeds beginning at `--seed`. For a literature target, use `--sample-id` with its PDB ID to recover the archived seed sequence. The random stream, matrix decompositions and arithmetic can vary by hardware, software and batching. Use the [prediction archives](evaluation.md) for numerical comparisons to specific draws.

## Use previously generated starts

The `solve` command skips the neural network. Supply a numeric batch of shape (K, N, 3) in Å as a NumPy NPZ file. Each conformer must use the same graph and atom order as the calibrated input. To rerun the Solver and Refiner on an existing prediction, use its exported input and the `G` array.

```bash
python -m mollift solve --input outputs/molecule/input.json \
  --starts outputs/molecule/candidates.npz --array G --output outputs/solved
```

The default keeps the input orientation. For graph-only conformers with an arbitrary orientation, add `--align-starts`. This estimates a rigid orientation from the projection before optimization. For a partial projection, RDKit supplies provisional coordinates for missing rows during orientation. Only observed atoms contribute to the projection loss. Skip this option for MolLift draws or previously oriented conformers.

Use `--samples K` to take the first K stored entries and `--pipeline GS` to stop after Solver selection. The default uses all entries and runs GSR. Invalid entries containing NaN or infinity retain their positions without being replaced. If no finite start exists the command fails. When available in the NPZ, the software compares `smiles`, `atomic_numbers`, `coords_2d` and `observed_mask` with the input JSON.

In Python, `mollift_solver.run_solver_stage` selects an eligible output from a `GeneratorOutput`. Use `run_pipeline` with an `OpenBabelRefiner` to refine that choice. The lower-level `solve_3d` exposes all per-start minima and their objectives. Its `best_start_idx` is the unconstrained objective minimum, which may fail the final checks. Use `choose_solver` or `refine_selected` from `mollift.selected_refinement` for screened selection.

## Outputs

- `run.json` records software versions, timing, selection and stereo diagnostics. The prediction command logs the seeds, generation device and checkpoint hash. The `solve` command logs the starts file hash and array name. Indices in files start at zero. The console prints both the one-based candidate number and its zero-based index.
- `candidates.npz` stores the candidate arrays by stage. The starts key is `G` for generation and `initial` for `solve`. An unrefined slot in GSR has nonfinite coordinates. At most one GSR slot has finite coordinates.
- `generator.sdf` and `solver.sdf` contain the finite geometries for the stages that ran. The `candidate_index` property preserves the original index.
- `selected.sdf` is written only on success. V3000 files retain eight decimal places and are read back to verify coordinate precision. The program also checks the selected stereochemistry after reading back GS, GR and GSR outputs. Use the NPZ arrays for full-precision comparisons.
- `solver_diagnostics.json` contains the actual number of steps, per-start objective trajectories, retained steps and individual loss terms.

An oracle best-of-10 error requires the target coordinates. It is calculated separately during evaluation.
