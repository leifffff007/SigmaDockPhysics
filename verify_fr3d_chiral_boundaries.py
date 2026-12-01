#!/usr/bin/env python3
"""Verify whether chiral inversion centers cross native SigmaDock FR3D fragment boundaries.

Supports two input modes:
1. --predictions_pt <path/to/predictions.pt> [--cases_csv <optional filter csv>]
   Automatically compares x0 vs x0_hat (R/S CIP label + signed tetrahedral volume)
   for every sample (or filtered complex IDs) and checks each flipped center against
   saved runtime `frag_metadata` when available. Without it, new stochastic
   fragmentation trials are reported separately, NOT as historical verification.
2. --cases_csv <path/to/cases.csv>
   CSV columns: complex_id, sdf_path[, atom_idx]
   Checks specified atom_idx (or all chiral centers in the SDF if atom_idx is omitted)
   against native `fragment_molecule`.

Usage examples:
  python verify_fr3d_chiral_boundaries.py \
      --predictions_pt results/posebusters/.../predictions.pt \
      --selection canonical --num_trials 10 --out_csv pb308_fr3d_check.csv

  python verify_fr3d_chiral_boundaries.py \
      --cases_csv flipped_cases.csv --selection canonical --seed 0
"""

from __future__ import annotations

import argparse
import csv
import random
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

import runtime_paths  # Locate unchanged upstream checkout.

from sigmadock.chem.fragmentation import (
    detect_torsional_bonds,
    fragment_molecule,
    get_fragment_map,
    get_fragments_as_mols,
)


def set_mol_coords(mol: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    """Return a copy of `mol` with heavy-atom coordinates replaced by `coords` [N, 3]."""
    mol_copy = deepcopy(mol)
    if mol_copy.GetNumConformers() == 0:
        conf = Chem.Conformer(mol_copy.GetNumAtoms())
        mol_copy.AddConformer(conf, assignId=True)
    conf = mol_copy.GetConformer()
    assert mol_copy.GetNumAtoms() == coords.shape[0], (
        f"Atom count mismatch: mol has {mol_copy.GetNumAtoms()}, coords has {coords.shape[0]}"
    )
    for idx, (x, y, z) in enumerate(coords.tolist()):
        conf.SetAtomPosition(idx, Point3D(float(x), float(y), float(z)))
    return mol_copy


def get_chiral_cip_map(mol: Chem.Mol) -> dict[int, str]:
    """Assign 3D stereochemistry and return {atom_idx: 'R' | 'S' | '?'}."""
    m = deepcopy(mol)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    centers = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
    return {int(idx): str(label) for idx, label in centers}


def signed_volumes_at_center(mol: Chem.Mol, center_idx: int) -> list[tuple[tuple[int, int, int], float]]:
    """Compute signed volumes for all heavy-atom neighbor triplets around `center_idx`."""
    conf = mol.GetConformer()
    pos = conf.GetPositions()
    atom = mol.GetAtomWithIdx(center_idx)
    nbrs = sorted(n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1)
    if len(nbrs) < 3:
        return []
    r_c = pos[center_idx]
    vols = []
    for i, j, k in combinations(nbrs, 3):
        v = float(np.dot(pos[i] - r_c, np.cross(pos[j] - r_c, pos[k] - r_c)))
        vols.append(((i, j, k), v))
    return vols


def detect_flipped_centers(mol_x0: Chem.Mol, mol_hat: Chem.Mol) -> list[dict[str, Any]]:
    """Find chiral centers whose CIP R/S label or signed volume sign flipped from x0 to x0_hat."""
    cip_0 = get_chiral_cip_map(mol_x0)
    cip_hat = get_chiral_cip_map(mol_hat)
    flipped = []
    for idx, label_0 in cip_0.items():
        label_hat = cip_hat.get(idx, "?")
        rs_flipped = (label_0 in ("R", "S")) and (label_hat in ("R", "S")) and (label_0 != label_hat)

        vols_0 = dict(signed_volumes_at_center(mol_x0, idx))
        vols_hat = dict(signed_volumes_at_center(mol_hat, idx))
        vol_sign_flipped = any(
            (vols_0[tri] * vols_hat[tri] < 0.0) and (abs(vols_0[tri]) > 1e-3)
            for tri in vols_0
            if tri in vols_hat
        )
        if rs_flipped or vol_sign_flipped:
            flipped.append(
                {
                    "atom_idx": idx,
                    "cip_x0": label_0,
                    "cip_hat": label_hat,
                    "rs_flipped": rs_flipped,
                    "vol_sign_flipped": vol_sign_flipped,
                }
            )
    return flipped


def inspect_fr3d_boundary(
    mol: Chem.Mol,
    center_idx: int,
    selection: str = "canonical",
    ignore_conjugated: bool = False,
    seed: int = 0,
    num_trials: int = 1,
) -> dict[str, Any]:
    """Run native SigmaDock FR3D fragmentation and test if `center_idx` sits on a fragment boundary."""
    mol_no_h = Chem.RemoveHs(deepcopy(mol))
    n_heavy = mol_no_h.GetNumAtoms()
    assert 0 <= center_idx < n_heavy, f"center_idx {center_idx} out of range [0, {n_heavy})"

    atom = mol_no_h.GetAtomWithIdx(center_idx)
    heavy_nbrs = sorted(n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1)
    incident_bond_idxs = {b.GetIdx() for b in atom.GetBonds()}

    # 1. Candidate rotatable bonds from native detector
    all_torsional_bonds = detect_torsional_bonds(mol_no_h, ignore_conjugated=ignore_conjugated)
    incident_torsional_bonds = sorted(incident_bond_idxs.intersection(all_torsional_bonds))

    # 2. Native FR3D fragmentation across `num_trials` draws
    trial_cross_flags: list[bool] = []
    first_trial_detail: dict[str, Any] = {}

    for t in range(num_trials):
        random.seed(seed + t)
        np.random.seed(seed + t)
        frag_mol = fragment_molecule(
            deepcopy(mol_no_h),
            selection=selection,
            ignore_conjugated=ignore_conjugated,
            verbose=False,
        )
        frag_map = get_fragment_map(frag_mol)
        cut_bond_pairs = [tuple(int(x) for x in b["bond"]) for b in frag_map["torsional_bonds"]]

        # Map each heavy atom index -> native FR3D fragment ID
        frag_atom_lists = get_fragments_as_mols(frag_mol, asMols=False)
        atom_to_frag: dict[int, int] = {}
        for fid, atom_list in enumerate(frag_atom_lists):
            for a_idx in atom_list:
                if frag_mol.GetAtomWithIdx(a_idx).GetAtomicNum() > 0:
                    atom_to_frag[int(a_idx)] = fid

        center_frag = atom_to_frag[center_idx]
        nbr_frags = {n: atom_to_frag[n] for n in heavy_nbrs}
        crosses = any(fid != center_frag for fid in nbr_frags.values())
        incident_cuts = [pair for pair in cut_bond_pairs if center_idx in pair]
        trial_cross_flags.append(crosses)

        if t == 0:
            first_trial_detail = {
                "num_frags": len(frag_atom_lists),
                "center_frag_id": center_frag,
                "neighbor_frag_ids": nbr_frags,
                "incident_cut_bonds": incident_cuts,
                "crosses_fr3d_first_trial": crosses,
            }

    return {
        "evidence_source": "new_fragmentation_trials_not_historical",
        "center_idx": center_idx,
        "has_incident_torsional_bond": len(incident_torsional_bonds) > 0,
        "num_incident_torsional_bonds": len(incident_torsional_bonds),
        "crosses_fr3d_rate": float(np.mean(trial_cross_flags)),
        "crosses_fr3d_any_trial": any(trial_cross_flags),
        "crosses_fr3d_all_trials": all(trial_cross_flags),
        **first_trial_detail,
    }


def inspect_saved_boundary(metadata: dict[str, Any], center_idx: int, mol: Chem.Mol) -> dict[str, Any]:
    """Use labels saved in the actual sampling run; never rerun fragmentation."""
    labels = metadata["frag_idx_map"]
    assert len(labels) == mol.GetNumAtoms(), "Saved fragment labels and original atom order differ"
    center_frag = int(labels[center_idx])
    nbrs = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(center_idx).GetNeighbors() if n.GetAtomicNum() > 1)
    neighbor_ids = {n: int(labels[n]) for n in nbrs}
    return dict(evidence_source="saved_runtime_frag_metadata", center_idx=center_idx,
                num_frags=int(metadata["num_fragments"]), center_frag_id=center_frag,
                neighbor_frag_ids=neighbor_ids,
                crosses_fr3d_saved=any(fid != center_frag for fid in neighbor_ids.values()),
                incident_cut_bonds=[pair for pair in metadata["cut_bonds"] if center_idx in pair])


def run_from_predictions_pt(
    pt_path: Path,
    selection: str,
    ignore_conjugated: bool,
    num_trials: int,
    filter_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    import torch

    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    results = payload["results"] if isinstance(payload, dict) and "results" in payload else payload

    rows: list[dict[str, Any]] = []
    for key, entries in results.items():
        if filter_ids and (key not in filter_ids) and (key.split("::")[0] not in filter_ids):
            continue
        for entry_idx, entry in enumerate(entries):
            lig_ref: Chem.Mol = Chem.RemoveHs(deepcopy(entry["lig_ref"]))
            x0 = np.asarray(entry["x0"], dtype=np.float64)
            x0_hat = np.asarray(entry["x0_hat"], dtype=np.float64)
            seed = int(entry.get("seed", 0))

            mol_x0 = set_mol_coords(lig_ref, x0)
            mol_hat = set_mol_coords(lig_ref, x0_hat)
            flipped = detect_flipped_centers(mol_x0, mol_hat)
            for fl in flipped:
                if entry.get("frag_metadata"):
                    info = inspect_saved_boundary(entry["frag_metadata"], fl["atom_idx"], lig_ref)
                else:
                    info = inspect_fr3d_boundary(
                        mol=mol_x0, center_idx=fl["atom_idx"], selection=selection,
                        ignore_conjugated=ignore_conjugated, seed=seed, num_trials=num_trials)
                rows.append(
                    {
                        "complex_id": key,
                        "entry_idx": entry_idx,
                        "seed": seed,
                        "cip_x0": fl["cip_x0"],
                        "cip_hat": fl["cip_hat"],
                        "rs_flipped": fl["rs_flipped"],
                        "vol_sign_flipped": fl["vol_sign_flipped"],
                        **info,
                    }
                )
    return rows


def run_from_cases_csv(
    csv_path: Path,
    selection: str,
    ignore_conjugated: bool,
    seed: int,
    num_trials: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["complex_id"].strip()
            sdf_path = Path(row["sdf_path"].strip())
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
            mol = next((m for m in suppl if m is not None), None)
            if mol is None:
                print(f"[WARN] Failed to read SDF for {cid}: {sdf_path}")
                continue
            raw_idx = (row.get("atom_idx") or "").strip()
            if raw_idx:
                centers = [int(x) for x in raw_idx.split(";")]
            else:
                centers = list(get_chiral_cip_map(mol).keys())
            for c_idx in centers:
                info = inspect_fr3d_boundary(
                    mol=mol,
                    center_idx=c_idx,
                    selection=selection,
                    ignore_conjugated=ignore_conjugated,
                    seed=seed,
                    num_trials=num_trials,
                )
                rows.append({"complex_id": cid, "sdf_path": str(sdf_path), **info})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify chiral centers against native SigmaDock FR3D boundaries.")
    parser.add_argument("--predictions_pt", type=Path, default=None, help="Path to predictions.pt from scripts/sample.py")
    parser.add_argument("--cases_csv", type=Path, default=None, help="CSV with complex_id,sdf_path[,atom_idx] (or complex_id filter)")
    parser.add_argument("--selection", type=str, default="canonical", choices=["canonical", "random", "smallest", "largest", "max"])
    parser.add_argument("--ignore_conjugated", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_trials", type=int, default=5, help="Number of stochastic FR3D draws per center")
    parser.add_argument("--out_csv", type=Path, default=None, help="Optional output CSV path")
    args = parser.parse_args()

    if args.predictions_pt is not None:
        filter_ids = None
        if args.cases_csv is not None:
            with open(args.cases_csv, newline="", encoding="utf-8-sig") as f:
                filter_ids = {r["complex_id"].strip() for r in csv.DictReader(f) if r.get("complex_id")}
        rows = run_from_predictions_pt(
            pt_path=args.predictions_pt,
            selection=args.selection,
            ignore_conjugated=args.ignore_conjugated,
            num_trials=args.num_trials,
            filter_ids=filter_ids,
        )
    elif args.cases_csv is not None:
        rows = run_from_cases_csv(
            csv_path=args.cases_csv,
            selection=args.selection,
            ignore_conjugated=args.ignore_conjugated,
            seed=args.seed,
            num_trials=args.num_trials,
        )
    else:
        raise ValueError("Please provide --predictions_pt or --cases_csv.")

    total = len(rows)
    saved = [r for r in rows if r["evidence_source"] == "saved_runtime_frag_metadata"]
    new_trials = [r for r in rows if r["evidence_source"] == "new_fragmentation_trials_not_historical"]
    print(f"Total checked centers: {total}")
    if saved:
        n = sum(r["crosses_fr3d_saved"] for r in saved)
        print(f"  Historical saved FR3D boundary: {n}/{len(saved)}")
    if new_trials:
        print(f"  New fragmentation trials ONLY (not historical labels): {len(new_trials)} centers")
        print(f"    Any trial crosses: {sum(r['crosses_fr3d_any_trial'] for r in new_trials)}/{len(new_trials)}")
        print(f"    All trials cross: {sum(r['crosses_fr3d_all_trials'] for r in new_trials)}/{len(new_trials)}")

    if args.out_csv is not None and rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved detailed results to {args.out_csv}")


if __name__ == "__main__":
    main()