# Interface examples

These synthetic inputs illustrate the prediction interface. They were generated with RDKit ETKDG and MMFF using seed 42. They contain no experimental or published image data.

| File | Content |
|---|---|
| `small_molecule.json` | Ethyl benzoate with explicit H atoms and a partial projection |
| `peptide.json` | Capped five-residue peptide, heavy atoms only, with a partial projection |
| `peptide_annotation.json` | Visible pixels for the same synthetic peptide |
| `peptide_projection.png` | Synthetic projection image with atom indices |

The annotation uses 40 pixels per Å. The pixel path centers the observed subset. The calibrated JSON retains the whole-molecule origin. These inputs illustrate different centering conventions. Prediction never reads the 3D coordinates used to generate them.

To regenerate the files in a separate checkout, install Pillow and run `python scripts/make_examples.py` after installing MolLift.
