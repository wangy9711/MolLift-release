"""Evaluate published coordinates without rerunning the neural network."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mollift.evaluation import paired
from mollift.evaluation.io import Archive


def add_parser(sub):
    group = sub.add_parser("evaluate", help="Recompute scores from a prediction package")
    kinds = group.add_subparsers(dest="kind", required=True)
    paired.add_parser(kinds)
    annotations = kinds.add_parser("annotations", help="Paired click and output differences across sessions")
    cases = kinds.add_parser("cases", help="Literature illustrations or repeated annotations")
    cases.add_argument(
        "--method",
        default="pdb_mixed",
        choices=("pdb_mixed", "pdb_full", "drugs_mixed", "drugs_full", "qm9_mixed", "qm9_full", "rdkit"),
    )
    cases.add_argument(
        "--budget", type=int, choices=(1, 2, 5, 10), default=10, help="Candidate count for pdb_mixed"
    )
    cases.add_argument("--projection-only", action="store_true", help="Also rank raw starts by fitted xy error")
    cases.add_argument("--repeats", action="store_true")
    cases.add_argument("--replay", metavar="ID", help="Rerun S and R on the archived G coordinates of one case")
    backbone = kinds.add_parser("backbone", help="Backbone checks for complete PDB-Pep projections")
    backbone.add_argument("--peptides", type=Path, required=True, help="PDB-Pep prediction archive")
    backbone.add_argument("--fragments", type=Path, required=True, help="Extracted PDB-Pep index and test shards")
    backbone.add_argument("--rotarama", type=Path, required=True, help="Top8000 grid folder, revision 76aae74")
    peptides = kinds.add_parser("peptides", help="Peptide adaptation, first and oracle draws")
    geom = kinds.add_parser("geom", help="GEOM first-sample, oracle or ensemble recovery")
    geom.add_argument("--method", default="mollift_full_proj", help="Folder name in the predictions archive")
    geom.add_argument("--ensemble", action="store_true", help="Score the independent 2R ensemble stream")
    geom.add_argument("--index", type=int, help="Optional zero-based molecule index")
    workflow = kinds.add_parser("workflow", help="Selected outputs, failures, and oracle pools")
    workflow.add_argument(
        "--budget", type=int, choices=(1, 2, 5, 10), default=10, help="Candidate count (where available)"
    )
    workflow.add_argument("--method", choices=("full", "mixed", "rdkit", "ditmc", "xy"))
    workflow.add_argument("--ratio", type=float, choices=(0.6, 0.8, 1.0))
    sensitivity = kinds.add_parser("sensitivity", help="Projection noise and scale conditions")
    workflow.add_argument("--replay", metavar="QUERY", help="Recompute S and R for this exact query ID")
    sensitivity.add_argument(
        "--replay", metavar="POSITION", type=int, help="Recompute S and R at this zero-based position"
    )
    sensitivity.add_argument("--condition", type=int, help="Keep only this zero-based perturbation condition")
    for parser in (workflow, sensitivity):
        parser.add_argument("--dataset", required=True, choices=("qm9", "drugs", "pdb"))
        parser.add_argument("--peptides", type=Path, help="PDB-Pep prediction archive or extracted directory")
        parser.add_argument("--source", type=Path, help="rdkit_folder for additional test-pool targets")
    for parser in (geom, workflow, sensitivity):
        parser.add_argument(
            "--inputs", type=Path, required=parser is geom, help="Extracted GEOM dataset subdirectory"
        )
        parser.add_argument(
            "--reference", type=Path, required=parser is geom, help="Official GEOM test_mols.pkl"
        )
    for parser in (cases, workflow):
        parser.add_argument(
            "--pb-core",
            nargs="?",
            const="selected",
            choices=("selected", "first", "GS", "GR", "reference"),
            help="Include geometry and stereochemistry checks for this stage (default selected)",
        )
    for parser in (cases, annotations, peptides, backbone, geom, workflow, sensitivity):
        parser.add_argument("--root", type=Path, required=True, help="ZIP file or its extracted directory")
        parser.add_argument("--output", type=Path, required=True, help="New per-target CSV")


def run(args):
    if args.kind == "paired":
        return paired.run(args)
    from mollift.evaluation.backbone import score_backbone
    from mollift.evaluation.cases import score_annotations, score_cases
    from mollift.evaluation.geom import score_geom
    from mollift.evaluation.workflows import (
        score_peptides,
        score_sensitivity,
        score_workflow,
    )

    modes = {
        "cases": (score_cases, ("model",), "GSR"),
        "annotations": (score_annotations, ("relation",), "output_rmsd"),
        "backbone": (score_backbone, ("stage",), "rama_outlier"),
        "peptides": (score_peptides, ("model",), "first"),
        "geom": (
            score_geom,
            ("method",) if getattr(args, "ensemble", False) else ("method", "k"),
            "cov_r" if getattr(args, "ensemble", False) else "rmsd",
        ),
        "workflow": (score_workflow, ("dataset", "model", "ratio"), "selected"),
        "sensitivity": (score_sensitivity, ("dataset", "condition"), "GSR"),
    }
    score, by, metric = modes[args.kind]
    if args.kind == "cases" and args.repeats and args.method != "pdb_mixed":
        raise ValueError("Repeated annotations use pdb_mixed")
    if args.kind == "cases" and args.budget != 10 and (args.method != "pdb_mixed" or args.repeats):
        raise ValueError("Smaller budgets apply to the primary pdb_mixed annotations")
    if args.kind == "workflow" and args.replay and args.method == "xy":
        raise ValueError("The fixed-xy baseline does not run the Solver")
    by_case = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(list)
    scored = defaultdict(int)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    if args.output.exists():
        raise FileExistsError(args.output)
    with Archive(args.root) as archive, temporary.open("w", newline="") as stream:
        writer = None
        for row in score(args, archive):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            row = {
                k: (None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
                for k, v in row.items()
            }
            writer.writerow(row)
            key = tuple(row[k] for k in by)
            if args.kind == "annotations" or (args.kind == "cases" and args.repeats):
                by_case[key][row["case"]].append(row[metric])
            groups[key].append(row[metric])
            scored[key] += int(row["status"] == "scored" if metric == "cov_r" else row[metric] is not None)
        if writer is None:
            raise ValueError("No matching dataset, model or target in this archive")
    temporary.replace(args.output)
    if by_case:
        for key, cases in by_case.items():
            for cohort in ("all19", "exclude_9DI4"):
                means = [np.mean(v) for case, v in cases.items() if case != "9DI4" or cohort == "all19"]
                if means:
                    print(
                        json.dumps(
                            {
                                **dict(zip(by, key)),
                                "cohort": cohort,
                                "cases": len(means),
                                "metric": metric,
                                "mean": np.mean(means),
                                "median": np.median(means),
                            }
                        )
                    )
        return
    for key, group in groups.items():
        values = [float(v) for v in group if v is not None]
        print(
            json.dumps(
                {
                    **dict(zip(by, key)),
                    "total": len(group),
                    "scored": scored[key],
                    "metric": metric,
                    "mean": np.mean(values) if values else None,
                    "median": np.median(values) if values else None,
                }
            )
        )
