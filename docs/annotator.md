# Desktop atom annotation

Install the optional graphical dependencies in an environment with a display. To inspect the synthetic peptide projection supplied in this project, run the following commands from the project root.

```bash
python -m pip install -e '.[annotator]'
smiles=$(python -c 'import json; print(json.load(open("examples/peptide_annotation.json"))["smiles"])')
mollift-annotator --smiles "$smiles" --image examples/peptide_projection.png --output annotation.json
```

Use the exact isomeric SMILES of the molecule depicted. The right panel shows the graph and atom indices. The left panel shows the image. Click a visible point and its graph atom, or select the atom first and then click its location in the image. Leave occluded atoms unannotated or mark them as skipped. Save the record as JSON. Use **Load** to resume a previous annotation.

The mouse wheel zooms. Drag with the middle mouse button or hold Space and drag with the left button to pan. The toolbar also offers zoom, fit and 100% views.

The record stores the original image dimensions, the graph, a visibility mask, skipped atoms and observed pixel positions. Each observation records `atom_index`, `symbol` and `pixel`. Image coordinates use the top-left origin. The prediction command reads the JSON without opening the image.

```bash
python -m mollift predict --model mollift-peptide --annotation annotation.json \
  --pixels-per-angstrom 40 --output outputs/annotated
```

The supplied synthetic image uses 40 pixels per Å. For other images use the measured scale or rely on the [bond-based estimate](inference.md#pixel-annotations). For the literature cases use the recorded annotations from the data release. No published crop is required for that calculation.
