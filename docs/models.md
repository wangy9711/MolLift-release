# Model guide

The six primary models are bundled in the software ZIP under `checkpoints/`. The names without a suffix select Mixed training. The original `mollift-drugs` and `mollift-peptide` commands remain valid.

| Training set | Full | Mixed | Representation in training | Maximum trained size |
|---|---|---|---|---:|
| GEOM-QM9 | `mollift-qm9-full` | `mollift-qm9` | Explicit H | 29 |
| GEOM-Drugs | `mollift-drugs-full` | `mollift-drugs` | Explicit H | 181 |
| PDB-Pep | `mollift-peptide-full` | `mollift-peptide` | Heavy atoms with caps | 500 |

Full uses complete atom projections in training. Mixed samples the fractions 0.3, 0.5, 0.8 and 1.0. The peptide models start from the corresponding GEOM-Drugs model. For literature illustrations, the primary model is `mollift-peptide`. Predictions above a model's training size trigger a warning. The implementation accepts at most 500 modeled atoms.

```bash
python -m mollift models --check
python -m mollift predict --model mollift-peptide --input examples/peptide.json \
  --samples 10 --steps 50 --seed 42 --device cpu --output outputs/peptide-json
```

[models.json](../mollift/models.json) lists the dataset, observation regime, selected epoch, SHA-256 checksums and companion configurations. Named predictions verify the checkpoint file hash. The `.pt` files contain exponential moving average weights for inference, including the learned model's time-embedding frequencies. They omit the optimizer state.

## Additional models

The optional `qm9-ablation-models.zip` contains the eight QM9-Single variants. `revision-models.zip` contains two QM9-Single stereo controls and a GEOM-QM9 model trained with whole-projection dropout. Extract the required ZIP into a separate folder such as `controls/`. Verify the checksums from that archive before use.

```bash
python -m mollift predict --checkpoint controls/checkpoints/geom-qm9-mixed-drop10.pt \
  --input outputs/qm9-view.json --pipeline G --no-projection --output outputs/graph-only
python -m mollift predict --checkpoint controls/checkpoints/qm9-single-ape-full.pt \
  --input outputs/single.json --pipeline G --output outputs/qm9-single
```

Prepare the input files as in [data preparation](training.md). The two QM9 datasets have different graph feature widths and use different split indices. For `qm9-single-so3.pt`, install `.[so3]`. In the stereo controls, input features come from the graph's tetrahedral tags. A graph with unspecified stereochemistry cannot supply known labels. The controlled training study used labels derived from benchmark coordinates. The signed-volume loss applies during training only.

For a custom model, use the [checkpoint exporter](training.md#export-inference-weights) on a trusted training checkpoint. Do not replace a named file with a different model.
