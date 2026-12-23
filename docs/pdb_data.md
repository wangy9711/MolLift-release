# PDB-Pep preparation

Install the `train` extra. Verify the downloaded checksums and extract the archives you need into the same directory, `data/pdb_fragments`. Each supplies its own detailed guide under `docs/`. A single prediction needs the index and a shard archive. It does not require a graph cache.

| Archive | Contents |
|---|---|
| `pdbpep-index.zip` | Fragment, chain and source metadata, split identifiers, selection records, construction settings and cohorts |
| `pdbpep-test.zip` | 14,975 test fragments in 61 shards |
| `pdbpep-train-valid.zip` | 174,063 training and 22,209 validation fragments in 787 shards |
| `pdbpep-structures.zip` | 211,247 mmCIF files with experimental heavy atoms only |
| `pdbpep-predictions.zip` | Stored prediction draws, graph permutations and experimental scoring masks for the 1,000-fragment evaluation cohort |

Use `cohorts/strict1000.csv` for the revised evaluation, `cohorts/original1000.csv` for the original sample and `cohorts/validation30.csv` for the independent calibration cohort. Source chains and fragment identities are distinct. Use the supplied fragment IDs to join tables. Keep identifiers as strings. The index guide documents chain filtering, split assignment, the fragment screen and deterministic selection across length and secondary structure strata.

## Inspect and project a fragment

```bash
id=f9a76a00c3b875ff86a1a5965d995403be172785b6dd07931e551a3ce3750b7c
python -m mollift preprocess fragment --root data/pdb_fragments --id "$id" \
  --seed 42 --output outputs/fragment.json
python -m mollift predict --input outputs/fragment.json --model mollift-peptide-full \
  --device cpu --output outputs/fragment
```

For an independent coordinate check, append `--structure "data/pdb_fragments/structures/test/$id.cif"` to the preparation command. With a matching complete PDB entry, `--cif path/to/7y8s.cif.gz` checks the experimental coordinates and the atoms used to construct both caps. The [PDB archive](https://www.rcsb.org/) serves current files. Use `manifests/source_versions.csv` to check which revision was used.

## Data layout and correspondence

Each row of `manifests/fragments.parquet` gives a shard and zero-based `shard_index`. The corresponding PyTorch record contains `fragment_id`, `sequence`, `smiles`, `coordinates` in Å, `atomic_numbers`, `atom_features`, `bond_index`, `bond_type`, `atom_mapping`, `experimental_atom_mask` and `cap_atom_mask`. The two masks are disjoint and cover the whole graph.

The preprocessing code constructs a peptide template from the indexed sequence, adds acetyl and N-methylamide caps, checks the elements, bonds and atom keys, and recovers the row permutation to the canonical SMILES. Source atoms are matched by chain, sequence position, residue and PDB atom name. Alternate coordinates must describe a complete compatible residue at sufficient occupancy. The processed graph represents selenomethionine by methionine. The source structure retains the experimental element and name.

The five cap sites use coordinates from the two flanking residues. They contribute to modeling and, when observed, the projection. They are excluded from experimental-atom RMSD and from the individual structure files. Use the processed shards or the complete original PDB entry to obtain the cap coordinates. The files in `structures/` alone contain no caps.

With seed 42 the projection command creates a full view and exports only graph information and planar observations. To compare to a specific partial view, apply the corresponding observation mask in `workflow-predictions.zip` in SMILES order. The [evaluation commands](evaluation.md) use the deposited references and masks directly.

## Prepare a training cache

```bash
python -m mollift preprocess peptides --root data/pdb_fragments --split train valid
```

Graph features are generated locally in `derived_cache/graph_v1`. They include shortest path distances and a Laplacian basis for sampling. Dense matrices require substantial disk space. Reuse completed shards on restart or pass `--rebuild`. With the structure archive present, add `--verify-structures` to compare every requested fragment to its mmCIF. Add `test` to `--split` only if you want a cache for the full test partition.

For [reference peptide adaptation](training.md), also prepare a GEOM-Drugs replay cache. The deposited EMA weights are the trained models used for the reported predictions. New training uses the released records and can produce different weights.
