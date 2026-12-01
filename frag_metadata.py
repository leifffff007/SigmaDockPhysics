"""Runtime FR3D fragmentation metadata extraction for SigmaDock batches.

Extracts the *actual* runtime `frag_idx_map`, cut bonds, atom-to-fragment mapping,
and chiral-center boundary flags directly from the live PyG `Batch` during sampling,
avoiding post-hoc re-fragmentation ambiguity.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import torch
from rdkit import Chem


def _safe_parse_fragmentation_mapping(frag_mol: Chem.Mol | None) -> dict[str, Any]:
    """Read the JSON `fragmentation_mapping` property attached by SigmaDock."""
    if frag_mol is None or not frag_mol.HasProp("fragmentation_mapping"):
        return {"torsional_bonds": [], "anchor_to_dummy": {}}
    raw = json.loads(frag_mol.GetProp("fragmentation_mapping"))
    raw["anchor_to_dummy"] = {int(k): [int(d) for d in v] for k, v in raw.get("anchor_to_dummy", {}).items()}
    return raw


def _extract_chiral_center_flags(
    orig_mol: Chem.Mol | None,
    atom_to_frag: dict[int, int],
    cut_bonds: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Identify tetrahedral chiral centers in `orig_mol` and check actual FR3D boundary crossing."""
    if orig_mol is None:
        return []
    mol = deepcopy(orig_mol)
    try:
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    except Exception:
        pass
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    out: list[dict[str, Any]] = []
    for atom_idx, cip_label in centers:
        idx = int(atom_idx)
        atom = mol.GetAtomWithIdx(idx)
        heavy_nbrs = sorted(n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1)
        center_frag = atom_to_frag.get(idx, -1)
        nbr_frags = {int(n): int(atom_to_frag.get(n, -1)) for n in heavy_nbrs}
        crosses = (center_frag >= 0) and any(fid >= 0 and fid != center_frag for fid in nbr_frags.values())
        incident_cuts = [(int(u), int(v)) for (u, v) in cut_bonds if u == idx or v == idx]
        out.append(
            {
                "atom_idx": idx,
                "cip_orig": str(cip_label),
                "frag_id": int(center_frag),
                "neighbor_frag_ids": nbr_frags,
                "crosses_fr3d_boundary": bool(crosses),
                "incident_cut_bonds": incident_cuts,
            }
        )
    return out


def extract_batch_frag_metadata(batch: Any) -> dict[int, dict[str, Any]]:
    """Extract per-molecule runtime fragmentation metadata from a PyG `Batch`.

    Returns:
        dict mapping molecule index `mi` in `[0, num_graphs)` to a serializable metadata dict:
          - `frag_idx_map`: list[int] aligned with `is_lig = (frag_idx_map != -1) & (node_entity <= 1)`
          - `heavy_mask`: list[bool] indicating `x[:, 0] > 1` within `is_lig`
          - `atom_to_frag`: dict[int, int] mapping local ligand atom index -> FR3D fragment ID
          - `num_fragments`: int
          - `cut_bonds`: list[tuple[int, int]] of cut bond atom pairs in original ligand index space
          - `cut_bond_dofs`: list[list[int]]
          - `anchor_to_dummy`: dict[int, list[int]]
          - `chiral_centers`: list[dict] with exact runtime `crosses_fr3d_boundary` flags
    """
    is_lig_all = (batch.frag_idx_map != -1) & (batch.node_entity <= 1)
    batch_idx_nodes = batch.batch[is_lig_all]
    frag_ids_all = batch.frag_idx_map[is_lig_all]
    atomic_nums_all = batch.x[is_lig_all, 0]

    mol_info = getattr(batch, "mol_info", None) or {}
    orig_mols = mol_info.get("original")
    frag_mols = mol_info.get("fragmented")

    unique_mols = torch.unique(batch_idx_nodes, sorted=True).tolist()
    metadata_by_mol: dict[int, dict[str, Any]] = {}

    for mi in unique_mols:
        mi_int = int(mi)
        sel = batch_idx_nodes == mi_int
        frag_ids_i = [int(x) for x in frag_ids_all[sel].detach().cpu().tolist()]
        heavy_mask_i = [bool(z > 1.0) for z in atomic_nums_all[sel].detach().cpu().tolist()]
        atom_to_frag_i = {idx: fid for idx, fid in enumerate(frag_ids_i)}
        num_frags_i = (max(frag_ids_i) + 1) if frag_ids_i else 0

        orig_mol_i = (
            orig_mols[mi_int]
            if orig_mols is not None and hasattr(orig_mols, "__getitem__")
            else orig_mols
        )
        frag_mol_i = (
            frag_mols[mi_int]
            if frag_mols is not None and hasattr(frag_mols, "__getitem__")
            else frag_mols
        )

        fmap = _safe_parse_fragmentation_mapping(frag_mol_i)
        cut_bonds_i = [tuple(int(x) for x in b["bond"]) for b in fmap.get("torsional_bonds", [])]
        cut_dofs_i = [[int(d) for d in b.get("dofs", [])] for b in fmap.get("torsional_bonds", [])]

        chiral_info_i = _extract_chiral_center_flags(
            orig_mol=orig_mol_i,
            atom_to_frag=atom_to_frag_i,
            cut_bonds=cut_bonds_i,
        )

        metadata_by_mol[mi_int] = {
            "frag_idx_map": frag_ids_i,
            "heavy_mask": heavy_mask_i,
            "atom_to_frag": atom_to_frag_i,
            "num_fragments": num_frags_i,
            "cut_bonds": cut_bonds_i,
            "cut_bond_dofs": cut_dofs_i,
            "anchor_to_dummy": fmap.get("anchor_to_dummy", {}),
            "chiral_centers": chiral_info_i,
        }

    return metadata_by_mol
