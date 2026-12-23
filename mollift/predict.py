"""Generator / Solver / constrained Refiner execution without reference data."""

from __future__ import annotations

import hashlib
import time
import warnings
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from mollift.io import (
    load_annotation,
    load_input,
    load_starts,
    sha256_file,
    write_json,
    write_sdf,
)
from mollift.selection import select_candidate
from mollift_generator.data.collate import collate_molecules
from mollift_generator.data.featurize import featurize_mol
from mollift_generator.data.proj_mask import apply_proj_mask_to_batch
from mollift_generator.models.checkpoint import load_model_from_checkpoint
from mollift_generator.training.flow_utils import sample_initial_coords
from mollift_generator.training.sampler import euler_sample
from mollift_generator.utils.chirality import (
    chirality_correct,
    chirality_onehot_from_mol,
)


def candidate_seed(seed: int, sample_id: str | None, index: int) -> int:
    """Key seeds by target ID for batch studies, or simply offset the base seed."""
    if sample_id is None:
        return seed + index
    digest = hashlib.sha256(f"{seed}|{sample_id}|{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def generate(
    molecule, model, cfg, *, num_samples=10, steps=50, seed=42, batch_size=10, device="cpu", sample_id=None
):
    """Generate candidates using seeds independent of sample chunk size."""
    mol = molecule.to_rdkit_mol()
    n = mol.GetNumAtoms()
    if n > 500:
        raise ValueError("Inference supports up to 500 modeled atoms")
    if n > cfg["data"]["max_atoms"]:
        warnings.warn(
            f"{n} atoms exceed the training range of this checkpoint. This is an out-of-distribution prediction.",
            UserWarning,
        )
    features = "qm9" if cfg["data"]["dataset"] == "qm9" else "geom"
    feat = featurize_mol(mol, max_hop=cfg["data"]["max_hop"], dataset=features)
    if cfg["model"].get("use_chirality", False):
        feat["chirality_feat"] = chirality_onehot_from_mol(mol)
    sample = {
        **feat,
        "smiles": molecule.smiles,
        "n_atoms": n,
        "x3d": np.zeros((n, 3), dtype=np.float32),
        "pos_2d": molecule.coords_2d.astype(np.float32),
    }
    results, chirality = [], []
    prior_type = cfg.get("train", {}).get("prior_type", "harmonic")
    for start in range(0, num_samples, batch_size):
        count = min(batch_size, num_samples - start)
        batch = collate_molecules([sample] * count)
        mask = torch.from_numpy(np.repeat(molecule.coords_2d_mask[None, :], count, axis=0))
        batch = apply_proj_mask_to_batch(batch, mask)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        initial = []
        for index in range(start, start + count):
            torch.manual_seed(candidate_seed(seed, sample_id, index))
            initial.append(
                sample_initial_coords(
                    1,
                    n,
                    batch["node_mask"][:1],
                    batch["bond_features_dense"][:1],
                    prior_type=prior_type,
                    device=torch.device(device),
                )
            )
        coords = euler_sample(
            model,
            batch,
            num_steps=steps,
            prior_type=prior_type,
            projection_guidance_alpha=cfg.get("sample", {}).get("projection_guidance_alpha", 0.0),
            x_init=torch.cat(initial),
        )
        for xyz in coords.float().cpu().numpy():
            corrected, info = chirality_correct(xyz, mol)
            results.append(corrected)
            chirality.append(info)
    return np.asarray(results), chirality


def _prepare_generator(args, checkpoint, model_name):
    if args.samples < 1 or args.steps < 1 or args.batch_size < 1:
        raise ValueError("samples, steps and batch-size must be positive")
    if not (0 <= args.seed < 2**32 - args.samples):
        raise ValueError("seed must be nonnegative and seed+samples < 2**32")
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu")
    if args.no_projection and args.pipeline != "G":
        raise ValueError("Use --pipeline G for graph-only sampling")
    molecule = (
        load_input(args.input, allow_empty=args.no_projection)
        if args.input
        else load_annotation(args.annotation, args.pixels_per_angstrom)
    )
    if args.no_projection:
        molecule = replace(
            molecule,
            coords_2d=np.zeros_like(molecule.coords_2d),
            coords_2d_mask=np.zeros_like(molecule.coords_2d_mask),
        )
    checkpoint = checkpoint.resolve()
    model, cfg = load_model_from_checkpoint(checkpoint, torch.device(device))
    source = {
        "model": model_name,
        "checkpoint_file": checkpoint.name,
        "checkpoint_sha256": sha256_file(checkpoint),
        "steps": args.steps,
        "seed": args.seed,
        "sample_id": args.sample_id,
        "graph_only": args.no_projection,
        "candidate_seeds": [candidate_seed(args.seed, args.sample_id, i) for i in range(args.samples)],
        "device": str(device),
    }
    return molecule, model, cfg, source


def run(args, checkpoint: Path | None, model_name: str | None):
    if args.solver_steps < 43:
        raise ValueError("Solver needs at least 30 full-weight steps; use solver-steps >= 43")
    if "R" in args.pipeline:
        from mollift_refiner import OpenBabelRefiner, OpenBabelRefinerConfig
        from mollift_refiner.refiner import openbabel_version

        try:
            ob_version = openbabel_version()
        except ImportError as exc:
            raise ValueError("Refiner needs the extra: pip install -e '.[refiner]'") from exc
    else:
        ob_version = None
    replay = checkpoint is None
    if replay:
        molecule = load_input(args.input)
        coords = load_starts(args.starts, args.array, molecule, args.samples)
        count = len(coords)
        source = {
            "source": "saved_candidates",
            "start_array": args.array,
            "source_sha256": sha256_file(args.starts),
            "align_starts": args.align_starts,
        }
    else:
        molecule, model, cfg, source = _prepare_generator(args, checkpoint, model_name)
        device = source["device"]
        count = args.samples
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {
        "status": "running",
        **source,
        "pipeline": args.pipeline,
        "samples": count,
        "solver_device": args.solver_device,
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "rdkit": version("rdkit"),
            "openbabel": ob_version,
        },
        "input": dict(molecule.metadata),
        "selection_tolerance_component_angstrom": 0.10 if args.pipeline == "GR" else None,
        "timing_seconds": {},
    }
    write_json(
        out / "input.json",
        {
            "smiles": molecule.smiles,
            "units": "angstrom",
            "atom_representation": molecule.metadata["atom_representation"],
            "centering": "provided",
            "atomic_numbers": molecule.atomic_numbers,
            "coords_2d": molecule.coords_2d,
            "observed_mask": molecule.coords_2d_mask,
        },
    )
    arrays = {}
    try:
        if replay:
            arrays["initial"] = coords
            report["stereo_by_stage"] = {}
            report["finite_starts"] = int(np.isfinite(coords).all((1, 2)).sum())
            if not report["finite_starts"]:
                report.update(
                    solver_stereo_eligible=[False] * count,
                    solver_selected_index=None,
                    selection_status="no_finite_start",
                    refiner_calls=0,
                    selected_candidate_index=None,
                )
                raise RuntimeError("No finite initial conformer")
        else:
            write_json(out / "model_config.json", cfg)
            stage_start = time.perf_counter()
            print(f"Generating {count} candidates on {device}", flush=True)
            coords, chirality = generate(
                molecule,
                model,
                cfg,
                num_samples=count,
                steps=args.steps,
                seed=args.seed,
                batch_size=args.batch_size,
                device=device,
                sample_id=args.sample_id,
            )
            report["timing_seconds"]["G"] = time.perf_counter() - stage_start
            report["chirality"] = chirality  # each G output after its depth transform
            report["stereo_by_stage"] = {"G": chirality}
            arrays["G"] = coords
            write_sdf(out / "generator.sdf", molecule, coords)
            del model
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        objectives = np.zeros(count)
        if "S" in args.pipeline:
            from mollift.stages import solve_starts
            from mollift_solver import SolveConfig

            solver_cfg = SolveConfig(
                steps=args.solver_steps, device=args.solver_device, align_starts=replay and args.align_starts
            )
            report["solver_config"] = asdict(solver_cfg)
            stage_start = time.perf_counter()
            print("Running Solver", flush=True)
            solved = solve_starts(molecule, coords, solver_cfg)
            coords, objectives = solved.candidate_coords_3d, solved.candidate_final_losses
            report["timing_seconds"]["S"] = time.perf_counter() - stage_start
            report["solver"] = "MolLift"
            report["solver_objectives"] = objectives
            arrays["GS"] = coords
            write_json(out / "solver_diagnostics.json", solved.diagnostics)
            write_sdf(out / "solver.sdf", molecule, coords)
        rows = []
        if args.pipeline == "GSR":
            from mollift.stages import refine_once

            report["refiner_config"] = asdict(OpenBabelRefinerConfig(refine_top_m=1))
            stage_start = time.perf_counter()
            coords, selection = refine_once(molecule, coords, objectives)
            report.update(selection)
            duration = time.perf_counter() - stage_start
            # Preserve source slots in run.json and candidates.npz, including skipped slots.
            report["refiner"] = [
                dict(source_candidate_idx=j, status="not_run", accepted=False) for j in range(count)
            ]
            if selection["refiner_calls"]:
                report["refiner"][selection["solver_selected_index"]] = selection["refiner"][0]
                report["timing_seconds"]["R"] = selection["refiner"][0]["metadata"].get("runtime_seconds")
            else:
                report["timing_seconds"]["R"] = 0.0
            report["timing_seconds"]["selection_and_checks"] = duration - (report["timing_seconds"]["R"] or 0)
            arrays["GSR"] = coords
            if selection["selected_candidate_index"] is not None:
                write_sdf(out / "refined.sdf", molecule, coords, [selection["selected_candidate_index"]])
        elif args.pipeline == "GR":
            from mollift_solver.projection import Plane2DFrame

            refiner_cfg = OpenBabelRefinerConfig(refine_top_m=count)
            report["refiner_config"] = asdict(refiner_cfg)
            stage_start = time.perf_counter()
            print("Refining all candidates", flush=True)
            refined = OpenBabelRefiner(refiner_cfg).refine_all_candidates(
                molecule,
                coords,
                objectives,
                diagnostics={"frame": Plane2DFrame.default_xy_plane()},
            )
            coords = np.asarray(
                [r.coords_3d if r.accepted else np.full_like(coords[0], np.nan) for r in refined]
            )
            rows = [
                {
                    "accepted": r.accepted,
                    "status": r.status,
                    "failure_reason": r.failure_reason,
                    "energy": r.energy,
                    "force_field": r.metadata.get("force_field"),
                    "projection_rmse": r.metadata.get("projection_rmse_after"),
                    "metadata": r.metadata,
                }
                for r in refined
            ]
            report["refiner"] = rows
            report["timing_seconds"]["R"] = time.perf_counter() - stage_start
            arrays[args.pipeline] = coords
            write_sdf(out / "refined.sdf", molecule, coords)
        if args.pipeline == "GS":
            from mollift.selected_refinement import choose_solver

            index, flags = choose_solver(molecule, coords, objectives)
            report.update(solver_stereo_eligible=flags.tolist(), solver_selected_index=index, refiner_calls=0)
        elif args.pipeline == "GSR":
            index = report["selected_candidate_index"]
        else:
            index = select_candidate(args.pipeline, coords, objectives, rows)
        report["selected_candidate_index"] = index
        from mollift_solver.stereo import stereo_report

        graph = molecule.to_rdkit_mol()
        for stage, conformers in arrays.items():
            if stage != "G":
                report["stereo_by_stage"][stage] = [
                    stereo_report(graph, x) if np.isfinite(x).all() else None for x in conformers
                ]
        selected = None if index is None else report["stereo_by_stage"][args.pipeline][index]
        report["selected_stereo"] = selected
        if selected is not None and not selected["all_specified_pass"]:
            if args.pipeline != "G":
                raise RuntimeError("Selected coordinates failed the final stereochemical audit")
            report["stereochemistry_warning"] = (
                "The first Generator sample fails at least one specified stereo check. "
                "Use GSR for stereochemically screened output."
            )
            print(report["stereochemistry_warning"], flush=True)
        report["candidate_projection_component_rmse"] = (
            np.sqrt(
                np.mean(
                    (coords[:, molecule.coords_2d_mask, :2] - molecule.coords_2d[molecule.coords_2d_mask]) ** 2,
                    axis=(1, 2),
                )
            )
            if molecule.coords_2d_mask.any()
            else None
        )
        if index is None:
            raise RuntimeError("No eligible candidate; see diagnostics. No fallback structure was selected.")
        write_sdf(out / "selected.sdf", molecule, coords, [index], screened=args.pipeline != "G")
        report["status"] = "success"
        print(f"Selected candidate {index + 1} (index {index}). Wrote {out / 'selected.sdf'}", flush=True)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if arrays:
            np.savez_compressed(
                out / "candidates.npz",
                **arrays,
                smiles=np.asarray(molecule.smiles),
                coords_2d=molecule.coords_2d,
                observed_mask=molecule.coords_2d_mask,
                atomic_numbers=np.asarray(molecule.atomic_numbers),
            )
        report["timing_seconds"]["total"] = time.perf_counter() - started
        write_json(out / "run.json", report)
