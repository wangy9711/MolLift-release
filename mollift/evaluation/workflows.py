"""Stage, adaptation and perturbation measurements on fixed prediction archives."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from rdkit import Chem

from mollift.evaluation.io import Archive
from mollift.evaluation.metrics import (
    best,
    graph_for,
    projection_rmse,
    proper_rmsd,
    solver_index,
    symmetry_rmsd,
    validity,
)
from mollift.evaluation.replay import replay
from mollift.geom import References


def score_peptides(args, package):
    """Fixed correspondence and a proper fit of experimental heavy atoms only."""
    for row in package.rows("adaptation/index.csv"):
        with package.arrays(row["filename"]) as data:
            if str(data["fragment_id"]) != row["fragment_id"]:
                raise ValueError(f"Fragment identity mismatch at {row['filename']}")
            mask, truth = data["experimental_atom_mask"], data["reference"]
            for method in ("drugs_full", "pdb_full", "drugs_mixed", "pdb_mixed"):
                distances = proper_rmsd(data[method], truth, mask)
                yield dict(
                    query=row["query"],
                    chain=row["chain"],
                    length=row["length"],
                    model=method,
                    first=distances[0],
                    oracle=best(distances),
                    **{f"draw_{i}": x for i, x in enumerate(distances, start=1)},
                )


@contextmanager
def _targets(args):
    if args.dataset == "pdb":
        if not args.peptides:
            raise ValueError("Supply --peptides pointing to the PDB-Pep prediction package")
        with Archive(args.peptides) as pep:
            index = {row["query"]: row for row in pep.rows("adaptation/index.csv")}

            def lookup(query):
                with pep.arrays(index[query]["filename"]) as item:
                    return (
                        item["reference"],
                        item["experimental_atom_mask"],
                        item["order"],
                        index[query]["chain"],
                    )

            yield lookup
    else:
        if not args.inputs or not args.reference:
            raise ValueError("GEOM scoring requires --inputs and --reference")
        refs = References(args.inputs, args.reference)
        if refs.dataset != args.dataset:
            raise ValueError("Dataset and GEOM index disagree")
        yield lambda query: (refs.view(query, args.source), None, None, refs.queries[query]["molecule_id"])


def _restore(values, xy, visible):
    """Fill fixed input xy components from the verified reference projection."""
    xyz = values.astype(np.float64)
    xyz[..., visible, :2] = xy[visible]
    return xyz


def _at(values, index):
    return float(values[index]) if index >= 0 else None


def _pool(title, values, eligible):
    return {title + "_finite": best(values), title + "_eligible": best(values, eligible)}


def _scores(smiles, ref_xyz, mask):
    if mask is not None:
        return lambda x: proper_rmsd(x, ref_xyz, mask)
    graph = Chem.MolFromSmiles(str(smiles))
    return lambda x: symmetry_rmsd(x, ref_xyz, graph)


def score_workflow(args, package):
    with _targets(args) as lookup:
        index = "workflow/index.csv" if args.budget == 10 else "workflow/budgets/index.csv"
        for row in package.rows(index):
            if int(row.get("K", 10)) != args.budget:
                continue
            if row["dataset"] != args.dataset or (args.method and args.method != row["model"]):
                continue
            if args.ratio and float(row["ratio"]) != args.ratio:
                continue
            if args.replay and (row["query"] != args.replay or row["model"] == "xy"):
                continue
            truth, experimental, _, cluster = lookup(row["query"])
            with package.arrays(row["filename"]) as data:
                ix = data["metric_indices"]
                mask = data["mask"].astype(bool)
                xy = truth[:, :2]
                if experimental is not None and not np.array_equal(
                    experimental, data["experimental_atom_mask"]
                ):
                    raise ValueError("Wrong experimental-atom mask")
                scorer = _scores(data["smiles"], truth[ix], experimental)
                selected, i, j = data["selected"], int(data["solver_index"]), int(data["selected_index"])
                initial = data["initial"]
                result = dict(
                    query=row["query"],
                    dataset=args.dataset,
                    model=row["model"],
                    ratio=row["ratio"],
                    budget=args.budget,
                    cluster=cluster,
                    status=row["status"],
                    n_initial=row["n_initial"],
                    solver_idx0=i,
                    idx0=j,
                    GS=None,
                    GR=None,
                    S_finite=None,
                    S_eligible=None,
                )
                if row["model"] == "xy":
                    initial, final, selected = (
                        _restore(x, xy, mask) for x in (initial, data["optimized"], selected)
                    )
                    eligible = data["eligible_xy"]
                    chosen = solver_index(data["xy_energy"], eligible)
                    if j != chosen:
                        raise ValueError("Stored index differs from minimum eligible energy")
                else:
                    if i != solver_index(data["objectives"], data["eligible_S"]):
                        raise ValueError("Stored index differs from minimum eligible Solver objective")
                    solved, final = data["solved"], data["offline_R"]
                    eligible = data["eligible_S"] & data["eligible_R"]
                    if j != (i if i >= 0 and eligible[i] else -1):
                        raise ValueError("Refiner changed the selected candidate index")
                    if args.replay:
                        result.update(
                            replay(
                                data["smiles"],
                                xy,
                                mask,
                                data["atomic_numbers"],
                                initial,
                                solved=solved,
                                objectives=data["objectives"],
                                eligible=data["eligible_S"],
                                selected=selected,
                                selected_index=j,
                                align_starts=row["model"] in ("rdkit", "ditmc"),
                            )
                        )
                    gs = scorer(solved[:, ix])
                    result.update(GS=_at(gs, i), **_pool("S", gs, data["eligible_S"]))
                    if "GR" in data:
                        gi = int(data["gr_index"])
                        if gi >= 0:
                            result.update(GR=float(scorer(data["GR"][gi, ix])))
                first = scorer(initial[:, ix])
                refined = scorer(final[:, ix])
                if j >= 0 and not np.allclose(final[j], selected, rtol=0, atol=1e-5):
                    raise ValueError("Selected structure differs from its archived candidate")
                value = _at(refined, j)
                result.update(
                    first=_at(first, 0),
                    initial_oracle=best(first),
                    selected=value,
                    projection_rmse=float(projection_rmse(selected, xy, mask)) if j >= 0 else None,
                    **_pool("final", refined, eligible),
                )
                if args.pb_core:
                    graph = graph_for(data["smiles"], data["atomic_numbers"])
                    stages = {
                        "first": (initial[0], first[0]),
                        "selected": (selected, value),
                        "reference": (truth, 0.0),
                        "GS": (None, None),
                        "GR": (None, None),
                    }
                    if result["GS"] is not None:
                        stages["GS"] = (solved[i], result["GS"])
                    if result["GR"] is not None:
                        stages["GR"] = (data["GR"][gi], result["GR"])
                    xyz, rmsd = stages[args.pb_core]
                    result.update(
                        checked_stage=args.pb_core,
                        **validity(graph, xyz, 2.0 if experimental is not None else 1.0, rmsd),
                    )
                yield result


def score_sensitivity(args, package):
    conditions = package.json("conditions.json")
    with _targets(args) as lookup:
        for row in package.rows("index.csv"):
            if row["dataset"] != args.dataset:
                continue
            if args.replay is not None and int(row["position"]) != args.replay:
                continue
            truth, experimental, order, cluster = lookup(row["query"])
            with package.arrays(row["path"]) as data:
                ix = data["source_order"]
                if order is not None:
                    if not np.array_equal(order, ix) or not np.array_equal(experimental, data["mask"]):
                        raise ValueError("Perturbation and fragment atom orders do not agree")
                else:
                    truth = truth[ix]
                keep = data["mask"].astype(bool)
                score = _scores(
                    row["smiles"], truth[keep], None if experimental is None else np.ones(keep.sum(), bool)
                )
                initial, solved, final = data["G"], data["GS"], data["selected_xyz"]
                if len(final) != len(conditions):
                    raise ValueError("Unexpected number of conditions")
                eligible, costs, returned = data["eligible"], data["objectives"], data["idx0"]
                field = data["noise_field"]
                for k, condition in enumerate(conditions):
                    if args.condition is not None and k != args.condition:
                        continue
                    i, j = solver_index(costs[k], eligible[k]), int(returned[k])
                    if j >= 0 and j != i:
                        raise ValueError("Selected slot changed after refinement")
                    g = score(initial[k][:, keep])
                    gs = score(solved[k][:, keep])
                    xy = truth[:, :2].astype(float) * condition.get("xy_multiplier", 1) + field * condition.get(
                        "sigma_angstrom", 0
                    )
                    # Apply the perturbation in double precision before casting to model inputs.
                    xy = xy.astype(np.float32).astype(np.float64)
                    replayed = {}
                    if args.replay is not None:
                        replayed = replay(
                            row["smiles"],
                            xy,
                            np.ones(len(xy), bool),
                            data["atomic_numbers"],
                            initial[k],
                            solved=solved[k],
                            objectives=costs[k],
                            eligible=eligible[k],
                            selected=final[k],
                            selected_index=j,
                        )
                    value = float(score(final[k, keep])) if j >= 0 else None
                    yield dict(
                        dataset=args.dataset,
                        query=row["query"],
                        cluster=cluster,
                        k=k,
                        condition=condition["name"],
                        G_first=g[0],
                        G_oracle=best(g),
                        GS=_at(gs, i),
                        GS_oracle=best(gs, eligible[k]),
                        GSR=value,
                        solver_idx0=i,
                        idx0=j,
                        residual=float(projection_rmse(final[k], xy, np.ones(len(xy), bool)))
                        if j >= 0
                        else None,
                        **replayed,
                    )
