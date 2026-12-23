"""Paired mean differences with whole-cluster uncertainty and label exchange."""

from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np


def add_parser(kinds):
    parser = kinds.add_parser("paired", help="Compare columns or methods in a score CSV")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--unit", required=True, help="Unique target ID column")
    parser.add_argument(
        "--cluster",
        action="append",
        help="Independent unit (defaults to --unit). Repeat for several groupings in one family.",
    )
    parser.add_argument("--arm", help="Method column in long-format data")
    parser.add_argument("--metric", action="append", help="Score column for --arm. Repeat within one test family.")
    parser.add_argument(
        "--compare",
        action="append",
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="Repeat for all contrasts in one Holm family",
    )
    parser.add_argument("--all-pairs", nargs="+", help="All pairwise contrasts between these arms")
    parser.add_argument("--where", nargs=2, action="append", metavar=("COLUMN", "VALUE"))
    parser.add_argument(
        "--average-repeats", action="store_true", help="Average scores within target before pairing"
    )
    parser.add_argument("--seed", type=int, default=42)


def _samples(args, arms, cluster, metric):
    if bool(args.arm) != bool(metric):
        raise ValueError("Use --arm and --metric together for long-format scores")
    groups = {}
    values = defaultdict(lambda: defaultdict(list))
    with args.input.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = {args.unit, cluster, *(key for key, _ in args.where or [])}
        fields.update([args.arm, metric] if args.arm else arms)
        missing = fields.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Unknown column(s): {sorted(missing)}")
        for row in reader:
            if any(row[key] != expected for key, expected in args.where or []):
                continue
            current = [row[args.arm]] if args.arm else arms
            if args.arm and current[0] not in arms:
                continue
            unit, group = row[args.unit], row[cluster]
            if not unit or not group or groups.setdefault(unit, group) != group:
                raise ValueError(f"Missing or inconsistent ID or cluster for {unit}")
            for name in current:
                scores = values[name][unit]
                if scores and not args.average_repeats:
                    raise ValueError(
                        f"Duplicate {name} score for {unit}. Filter the data or use --average-repeats."
                    )
                raw = row[metric or name].strip()
                scores.append(float(raw) if raw.lower() not in {"", "na", "nan", "null", "none"} else np.nan)
    if not groups:
        raise ValueError("No matching scores")
    means = {}
    for arm in arms:
        if not values[arm]:
            raise ValueError(f"No records for arm {arm}")
        # Incomplete replicate sets stay unscored. Zero is a valid score.
        means[arm] = {u: np.mean(xs) for u, xs in values[arm].items() if np.isfinite(xs).all()}
    return groups, means


def _interval(sums, counts, seed):
    """Resample independent groups and weight the resulting mean by group size."""
    rng = np.random.default_rng(seed)
    n = len(sums)
    draws = 100_000 if n <= 19 else 10_000
    means = np.empty((draws, sums.shape[1]))
    chunk = min(256, max(1, 2_000_000 // n))
    for start in range(0, draws, chunk):
        count = min(chunk, draws - start)
        ids = rng.integers(n, size=(count, n), dtype=np.int32)
        means[start : start + count] = sums[ids].sum(1) / counts[ids].sum(1)[:, None]
    return draws, *np.quantile(means, [0.025, 0.975], axis=0)


def _exchange(sums, seed):
    """Two-sided test. Each group retains its internal dependence and size."""
    n = len(sums)
    exact = n <= 19
    threshold = abs(sums.sum()) - 1e-12 * max(1, np.abs(sums).sum())
    rng = np.random.default_rng(seed)
    swaps = 2**n if exact else 19_999
    hits = 0
    chunk = 2048 if exact else min(256, max(1, 2_000_000 // n))
    for start in range(0, swaps, chunk):
        count = min(chunk, swaps - start)
        if exact:
            patterns = np.arange(start, start + count)[:, None]
            signs = 1 - 2 * ((patterns >> np.arange(n)) & 1)
        else:
            signs = 2 * rng.integers(0, 2, size=(count, n), dtype=np.int8) - 1
        hits += np.count_nonzero(np.abs(np.einsum("ij,j->i", signs, sums)) >= threshold)
    p = hits / swaps if exact else (hits + 1) / (swaps + 1)
    return swaps, "exact" if exact else "Monte Carlo (+1)", p


def contrast(left, right, groups, seed=42):
    units = sorted(left.keys() & right.keys())
    labels = [groups[u] for u in units]
    unique, ids = np.unique(labels, return_inverse=True)
    x = np.array([left[u] for u in units])
    y = np.array([right[u] for u in units])
    result = dict(
        n_total=len(groups),
        n_left=len(left),
        n_right=len(right),
        n_paired=len(units),
        clusters=len(unique),
        mean_left=x.mean() if units else None,
        mean_right=y.mean() if units else None,
        difference=(x - y).mean() if units else None,
        ci_low=None,
        ci_high=None,
        left_low=None,
        left_high=None,
        right_low=None,
        right_high=None,
        bootstrap_draws=0,
        exchanges=0,
        test="descriptive",
        seed=seed,
        p_two_sided=None,
        p_holm=None,
    )
    if len(unique) >= 2:
        sums = np.column_stack([np.bincount(ids, weights=v) for v in (x, y, x - y)])
        draws, lo, hi = _interval(sums, np.bincount(ids), seed)
        swaps, method, p = _exchange(sums[:, 2], seed)
        result.update(
            left_low=lo[0],
            left_high=hi[0],
            right_low=lo[1],
            right_high=hi[1],
            ci_low=lo[2],
            ci_high=hi[2],
            bootstrap_draws=draws,
            exchanges=swaps,
            test=method,
            p_two_sided=p,
        )
    return result


def run(args):
    pairs = list(args.compare or []) + list(itertools.combinations(args.all_pairs or [], 2))
    if not pairs or any(a == b for a, b in pairs) or len({frozenset(r) for r in pairs}) != len(pairs):
        raise ValueError("Provide distinct arm pairs using --compare or --all-pairs")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = []
    for metric, cluster in itertools.product(
        dict.fromkeys(args.metric or [None]), dict.fromkeys(args.cluster or [args.unit])
    ):
        groups, values = _samples(args, {name for pair in pairs for name in pair}, cluster, metric)
        for a, b in pairs:
            rows.append(
                dict(
                    left=a,
                    right=b,
                    unit=args.unit,
                    cluster=cluster,
                    metric=metric,
                    **contrast(values[a], values[b], groups, args.seed),
                )
            )
    tests = sorted((r for r in rows if r["p_two_sided"] is not None), key=lambda r: r["p_two_sided"])
    adjusted = 0.0
    for i, row in enumerate(tests):
        adjusted = max(adjusted, min(1.0, (len(tests) - i) * row["p_two_sided"]))
        row["p_holm"] = adjusted
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], "family_size"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "family_size": len(tests)})
