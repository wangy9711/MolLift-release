"""Score literature cases and, optionally, replay the postprocessing of a frozen G batch."""

from __future__ import annotations

import csv
import io
from itertools import combinations

import numpy as np
from rdkit.Chem import rdMolAlign

from mollift.evaluation.metrics import (
    best,
    graph_for,
    projection_rmse,
    solver_index,
    symmetry_rmsd,
    validity,
)
from mollift.evaluation.replay import replay
from mollift.geom import with_coords


def region_errors(predicted, reference, graph, observed):
    """One global fit followed by separate errors for visible and occluded atoms."""
    _, _, pairs = rdMolAlign.GetBestAlignmentTransform(
        with_coords(graph, reference), with_coords(graph, predicted), reflect=False, numThreads=1
    )
    a, b = np.asarray(pairs).T
    x, y = predicted[b].astype(float), reference[a].astype(float)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    squared = np.sum((x @ (u @ vt) - y) ** 2, axis=1)
    return {
        name: float(np.sqrt(squared[region].mean())) if region.any() else None
        for name, region in (("seen", observed[a]), ("hidden", ~observed[a]))
    }


def _sources(package):
    rows = csv.DictReader(io.StringIO(package.read("case_sources.tsv").decode("utf-8-sig")), delimiter="\t")
    return {x["pdb_id"]: x["source_article_doi"] for x in rows}


def score_annotations(args, package):
    """Compare measured clicks and fitted 3D outputs separately for each pair of sessions."""
    articles = _sources(package)
    scale = {(r["case"], r["group"]): float(r["pixels_per_A"]) for r in package.rows("annotations.csv")}
    for case, article in articles.items():
        sessions = {}
        with package.arrays(f"{case}/structures.npz") as original:
            graph = graph_for(package.json(f"{case}/input.json")["smiles"], original["atomic_numbers"])
            truth = original["reference"]
        for tag in ("A1", "A2", "A3", "B1", "B2", "B3"):
            root = f"{case}/annotations/{tag}"
            with (
                package.arrays(f"{root}/clicks.npz") as clicks,
                package.arrays(f"{root}/predictions.npz") as pred,
            ):
                xyz = pred["selected_xyz"]
                sessions[tag] = clicks["pixels"], clicks["mask"], xyz, float(symmetry_rmsd(xyz, truth, graph))
        for first, second in combinations(sessions, 2):
            x, a, u, ru = sessions[first]
            y, b, v, rv = sessions[second]
            common = a & b
            if not common.any():
                raise ValueError(f"No shared annotations for {case} {first} {second}")
            distance = np.linalg.norm(x[common] - y[common], axis=1)
            rms = np.sqrt(np.mean(distance**2))
            s, t = scale[case, first], scale[case, second]
            relation = "within_" + first[0] if first[0] == second[0] else "between_AB"
            yield dict(
                case=case,
                article=article,
                first=first,
                second=second,
                relation=relation,
                common_visible=common.sum(),
                union_visible=(a | b).sum(),
                visibility_iou=common.sum() / (a | b).sum(),
                rms_xy_px=rms,
                rms_xy_A_at_A1_scale=rms / scale[case, "A1"],
                abs_scale_diff_pct_of_pair_mean=200 * abs(s - t) / (s + t),
                output_rmsd=float(symmetry_rmsd(v, u, graph)),
                target_gap=abs(ru - rv),
            )


def score_cases(args, package):
    doi = _sources(package)
    for row in package.rows("outputs.csv"):
        case, method, tag = row["case"], row["model"], row["annotation"]
        if args.repeats != (tag != "image") or method != args.method:
            continue
        if args.replay and case != args.replay:
            continue
        with package.arrays(f"{case}/structures.npz") as structures:
            ref, xy, visible = structures["reference"], structures["xy"], structures["observed"]
            numbers = structures["atomic_numbers"]
            archived = structures["prediction"]
        if args.repeats:
            with package.arrays(f"{case}/annotations/{tag}/clicks.npz") as clicks:
                xy, visible = clicks["xy"], clicks["mask"]
                if not np.array_equal(clicks["atomic_numbers"], numbers):
                    raise ValueError(f"Different graph order at {case}/{tag}")
        smiles = package.json(f"{case}/input.json")["smiles"]
        graph = graph_for(smiles, numbers)
        with package.arrays(row["path"]) as batch:
            initial = batch["G"][: args.budget]
        path = row["path"] if args.budget == 10 else f"{case}/budgets/K{args.budget}.npz"
        with package.arrays(path) as data:
            solved, selected = data["GS"], data["selected_xyz"]
            if len(solved) != len(initial):
                raise ValueError(f"Candidate budget mismatch at {case}/{tag}")
            gi = int(data["gr_idx0"]) if "gr_idx0" in data else -1
            si = solver_index(data["objectives"], data["eligible"])
            ri = int(data["idx0"])
            if ri != (si if si >= 0 and data["refinement_ok"][si] else -1):
                raise ValueError(f"Selection does not match eligible Solver minimum at {case}/{tag}")
            if (
                method == "pdb_mixed"
                and args.budget == 10
                and not args.repeats
                and not np.allclose(selected, archived, rtol=0, atol=1e-6, equal_nan=True)
            ):
                raise ValueError(f"Selected coordinates disagree at {case}")
            first = float(symmetry_rmsd(initial[0], ref, graph))
            gr = float(symmetry_rmsd(data["GR"][gi], ref, graph)) if gi >= 0 and "GR" in data else None
            gs = symmetry_rmsd(solved, ref, graph)
            d = float(symmetry_rmsd(selected, ref, graph)) if ri >= 0 else None
            pool = symmetry_rmsd(data["offline_R"], ref, graph)
            result = dict(
                case=case,
                article=doi[case],
                model=method,
                annotation=tag,
                visible=int(visible.sum()),
                n_atoms=len(numbers),
                slot=ri + 1 if ri >= 0 else None,
                budget=args.budget,
                G=first,
                GR=gr,
                GS=gs[si] if si >= 0 else None,
                GSR=d,
                G_oracle=best(symmetry_rmsd(initial, ref, graph)),
                GS_oracle=best(gs, data["eligible"]),
                GR_projection_rmse=float(projection_rmse(data["GR"][gi], xy, visible))
                if gr is not None
                else None,
                offline_GSR_oracle=best(pool, data["eligible"] & data["refinement_ok"]),
                projection_rmse=float(projection_rmse(selected, xy, visible)) if ri >= 0 else None,
                **(region_errors(selected, ref, graph, visible) if ri >= 0 else dict(seen=None, hidden=None)),
            )
            if getattr(args, "projection_only", False):
                from mollift.evaluation.orientation import rank_starts

                raw = data["raw"] if method == "rdkit" else initial
                rank, residual = rank_starts(raw, xy, visible)
                result.update(
                    projection_slot=rank + 1 if rank is not None else None,
                    fitted_rmse=residual,
                    projection_only=float(symmetry_rmsd(raw[rank], ref, graph)) if rank is not None else None,
                )
            if args.pb_core:
                stages = {
                    "first": (initial[0], first),
                    "GS": (solved[si], gs[si]) if si >= 0 else (None, None),
                    "selected": (selected, d),
                    "GR": (data["GR"][gi] if gr is not None else None, gr),
                    "reference": (ref, 0.0),
                }
                xyz, rmsd = stages[args.pb_core]
                result.update(checked_stage=args.pb_core, **validity(graph, xyz, 2.0, rmsd))
            if args.replay:
                result.update(
                    replay(
                        smiles,
                        xy,
                        visible,
                        numbers,
                        initial,
                        solved=solved,
                        objectives=data["objectives"],
                        eligible=data["eligible"],
                        selected=selected,
                        selected_index=ri,
                    )
                )
            yield result
