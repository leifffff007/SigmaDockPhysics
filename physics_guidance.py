"""Rigid-body Newton-Euler physics corrector for SigmaDock SE(3)^m reverse sampling.

Design invariants:
1. Strict heavy-atom masks:
   - Real ligand heavy atoms: (frag_idx_map >= 0) & (node_entity <= 1) & (x[:, 0] > 1)
   - Protein heavy atoms (including C-alpha `node_entity == 5`):
     ((node_entity == 4) | (node_entity == 5)) & (x[:, 0] > 1)
2. World-coordinate convention:
   `pos_world = pos_t * dimensional_scale + pocket_com` (dimensional_scale = 2.7 Å).
   `batch.ref_pos` is already in Å.
3. Unified native-pivot convention:
   - Pivot `T_t` (in Å: `T_t * 2.7 + pocket_com`), mass `M`, and inertia `I_t` are computed
     on the exact same native valid nodes `(frag_idx_map >= 0) & (node_entity != ligand_virtual) & mask`
     used by `SigmaDockDenoiser._apply_transformations`.
   - Physical energies act *only* on real ligand heavy atoms (zero force on dummies/virtuals/protein).
   - Single-heavy-atom fragments (`real_atoms_per_frag <= 1`) strictly have `delta_omega = 0`.
   - Regularized inertia `I_t + lambda * I_3` guarantees SPD inversion and first-order energy descent.
   - `pos_t`, `T_t`, and `R_t` are updated synchronously via the exact same rigid transform.
4. Inference-mode safety:
   - Both constraint-cache tensors and coordinates are detached/cloned inside
     `torch.inference_mode(False)` so autograd works even when Lightning runs under
     `inference_mode=True`.
5. Budget telemetry:
   - Tracks `num_grad_evals`, `num_corrector_calls`, cumulative translation/rotation magnitudes,
     wall time, and energy breakdown for controlled A/B/C comparisons.
"""

from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Any, Literal

import runtime_paths  # Locate unchanged upstream checkout.

import numpy as np
import torch

try:
    from rdkit import Chem
except ImportError:  # pragma: no cover - allows pure-tensor unit tests without RDKit
    Chem = None  # type: ignore[assignment]

try:
    from sigmadock.oracle import HPARAMS

    DEFAULT_DIMENSIONAL_SCALE = float(HPARAMS.general.dimensional_scale)
    NODE_LIGAND_ATOM = int(HPARAMS.get_node_idx("ligand_atom"))
    NODE_LIGAND_ANCHOR = int(HPARAMS.get_node_idx("ligand_anchor"))
    NODE_LIGAND_DUMMY = int(HPARAMS.get_node_idx("ligand_dummy"))
    NODE_LIGAND_VIRTUAL = int(HPARAMS.get_node_idx("ligand_virtual"))
    NODE_PROTEIN_ATOM = int(HPARAMS.get_node_idx("protein_atom"))
    NODE_PROTEIN_VIRTUAL = int(HPARAMS.get_node_idx("protein_virtual"))
except ImportError:  # pragma: no cover - fallback for standalone unit testing
    DEFAULT_DIMENSIONAL_SCALE = 2.7
    NODE_LIGAND_ATOM = 0
    NODE_LIGAND_ANCHOR = 1
    NODE_LIGAND_DUMMY = 2
    NODE_LIGAND_VIRTUAL = 3
    NODE_PROTEIN_ATOM = 4
    NODE_PROTEIN_VIRTUAL = 5


def _build_vdw_lookup(device: torch.device, dtype: torch.dtype, max_z: int = 119) -> torch.Tensor:
    """Build once per cache from the same RDKit periodic table used by PB."""
    periodic = Chem.GetPeriodicTable()
    return torch.tensor([0.0] + [periodic.GetRvdw(z) for z in range(1, max_z)],
                        device=device, dtype=dtype)


def _hat(v: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix [..., 3, 3] from vector [..., 3]."""
    zeros = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([zeros, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zeros, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rodrigues_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) exponential map exp(hat(rotvec)) via Rodrigues formula [..., 3, 3]."""
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)  # [..., 1]
    theta_sq = theta * theta
    K = _hat(rotvec)  # [..., 3, 3]
    I3 = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand_as(K)

    # Taylor expansion for small angles avoids 0/0 instability
    small = theta < 1e-4
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    A = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(safe_theta) / safe_theta,
    )
    B = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(safe_theta)) / (safe_theta * safe_theta),
    )
    return I3 + A[..., None] * K + B[..., None] * (K @ K)


def _to_normal_tensor(t: torch.Tensor, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Convert any tensor (including PyTorch inference tensors) into a normal autograd-safe tensor."""
    with torch.inference_mode(False):
        out = t.detach().clone()
        if device is not None or dtype is not None:
            out = out.to(device=device if device is not None else out.device, dtype=dtype if dtype is not None else out.dtype)
        return out


@dataclass
class PhysicsGuidanceConfig:
    """Configuration for the rigid-body Newton-Euler physics corrector."""

    mode: Literal["none", "posthoc", "in_sampling"] = "none"

    # Time schedule for `in_sampling`
    t_start: float = 0.45
    t_tight: float = 0.20
    num_iters_mid: int = 1
    num_iters_late: int = 1
    final_steps_count: int = 2
    num_iters_final: int = 4

    # Budget for `posthoc` (Arm B) — set equal to Arm C's total `num_grad_evals` for fair comparison
    posthoc_iters: int = 23

    # 1) Cross-fragment covalent term E_cov
    k_bond_mid: float = 2.0
    k_bond_tight: float = 20.0
    k_angle_mid: float = 1.0
    k_angle_tight: float = 10.0

    # 2) Scale-normalized smooth cross-fragment chiral term E_chiral
    k_chiral_base: float = 2.0
    k_chiral_flip: float = 10.0
    chiral_tau: float = 0.05
    enable_sp2_planar: bool = True
    k_planar: float = 2.0

    # 3) Intra-ligand inter-fragment soft-core repulsion E_intra (topological dist >= 3)
    k_intra: float = 10.0
    intra_vdw_scale: float = 0.75

    # 4) Protein-ligand soft-core repulsion E_pl
    k_pl: float = 10.0
    pl_vdw_scale: float = 0.78

    # Newton-Euler rigid-body update & numerical safeguards
    step_size_T: float = 0.02
    step_size_R: float = 0.02
    inertia_damping: float = 0.25  # Å^2
    max_trans_step_A: float = 0.30
    max_rot_step_deg: float = 10.0
    dimensional_scale: float = DEFAULT_DIMENSIONAL_SCALE

    @classmethod
    def from_mapping(cls, cfg: Any) -> "PhysicsGuidanceConfig":
        if cfg is None:
            return cls(mode="none")
        if isinstance(cfg, cls):
            return cfg
        valid_fields = set(cls.__dataclass_fields__.keys())
        kwargs = {k: cfg[k] for k in valid_fields if k in cfg}
        return cls(**kwargs)


@dataclass
class PhysicsTelemetry:
    """Budget and diagnostic telemetry for fair A/B/C ablation comparisons."""

    mode: str = "none"
    num_grad_evals: int = 0
    num_corrector_calls: int = 0
    cum_trans_correction_A: float = 0.0
    cum_rot_correction_deg: float = 0.0
    wall_time_sec: float = 0.0
    initial_energies: dict[str, float] = field(default_factory=dict)
    final_energies: dict[str, float] = field(default_factory=dict)
    energy_evaluation_weights: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BatchConstraintCache:
    """Precomputed, autograd-safe (non-inference) constraint index and reference tensors for a batch."""

    flat_frag_idx: torch.Tensor          # [N] long, -1 for protein, 0..F-1 for ligand
    num_fragments_total: int
    native_valid_mask: torch.Tensor      # [N] bool: (frag >= 0) & (ne != ligand_virtual) & mask
    real_lig_heavy_mask: torch.Tensor    # [N] bool: (frag >= 0) & (ne <= 1) & (x[:,0] > 1)
    prot_heavy_mask: torch.Tensor        # [N] bool: (ne in {4, 5}) & (x[:,0] > 1)
    real_atoms_per_frag: torch.Tensor    # [F] long
    pocket_com_per_node: torch.Tensor    # [N, 3] float (Å)
    pocket_com_per_frag: torch.Tensor    # [F, 3] float (Å)

    # 1) Covalent 1-2 and 1-3 cross-fragment constraints
    bond_pairs: torch.Tensor             # [E12, 2] long
    bond_d0: torch.Tensor                # [E12] float (Å)
    angle_pairs: torch.Tensor            # [E13, 2] long
    angle_d0: torch.Tensor               # [E13] float (Å)

    # 2) Cross-fragment chiral & optional sp2 planar quadruples [center, ni, nj, nk]
    chiral_quads: torch.Tensor           # [Nch, 4] long
    chiral_v0: torch.Tensor              # [Nch] float (normalized signed volume in [-1, 1])
    planar_quads: torch.Tensor           # [Npl, 4] long

    # 3) Intra-ligand inter-fragment non-bonded pairs (topological dist >= 3)
    intra_pairs: torch.Tensor            # [Ein, 2] long
    intra_cut: torch.Tensor              # [Ein] float (Å)

    # 4) Protein-ligand heavy-atom pairs
    pl_pairs: torch.Tensor               # [Epl, 2] long (col0=lig, col1=prot)
    pl_cut: torch.Tensor                 # [Epl] float (Å)


def _normalized_signed_volume(pos_world: torch.Tensor, quads: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute dimensionless scale-normalized signed volume in [-1, 1] for quads [M, 4] = (c, i, j, k)."""
    rc = pos_world[quads[:, 0]]
    u1 = pos_world[quads[:, 1]] - rc
    u2 = pos_world[quads[:, 2]] - rc
    u3 = pos_world[quads[:, 3]] - rc

    u1 = u1 / (torch.linalg.norm(u1, dim=-1, keepdim=True) + eps)
    u2 = u2 / (torch.linalg.norm(u2, dim=-1, keepdim=True) + eps)
    u3 = u3 / (torch.linalg.norm(u3, dim=-1, keepdim=True) + eps)
    return torch.sum(u1 * torch.cross(u2, u3, dim=-1), dim=-1)


def _compute_flat_fragment_index(frag_idx_map: torch.Tensor, batch_vec: torch.Tensor, num_graphs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute flat [0, sum(F_b)) fragment index per node and batch index per flat fragment."""
    device = frag_idx_map.device
    N = frag_idx_map.size(0)
    valid = frag_idx_map >= 0

    num_frags_per_graph = torch.zeros(num_graphs, dtype=torch.long, device=device)
    for b in range(num_graphs):
        sel = valid & (batch_vec == b)
        if sel.any():
            num_frags_per_graph[b] = frag_idx_map[sel].max() + 1

    frag_offset = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), num_frags_per_graph.cumsum(dim=0)[:-1]]
    )
    flat_frag_idx = torch.full((N,), -1, dtype=torch.long, device=device)
    flat_frag_idx[valid] = frag_idx_map[valid] + frag_offset[batch_vec[valid]]

    frag_batch_idx = torch.arange(num_graphs, device=device, dtype=torch.long).repeat_interleave(num_frags_per_graph)
    return flat_frag_idx, frag_batch_idx


class RigidBodyPhysicsCorrector:
    """Explicit rigid-body Newton-Euler physics corrector shared by Arm B (`posthoc`) and Arm C (`in_sampling`)."""

    def __init__(self, cfg: PhysicsGuidanceConfig | dict[str, Any] | None = None) -> None:
        self.cfg = PhysicsGuidanceConfig.from_mapping(cfg)

    def build_cache(self, batch: Any) -> BatchConstraintCache:
        """Precompute all constraint indices and reference values from `batch` outside inference mode."""
        with torch.inference_mode(False):
            device = batch.x.device
            dtype = batch.ref_pos.dtype

            x = _to_normal_tensor(batch.x, device=device, dtype=dtype)
            ref_pos = _to_normal_tensor(batch.ref_pos, device=device, dtype=dtype)
            frag_idx_map = _to_normal_tensor(batch.frag_idx_map, device=device, dtype=torch.long)
            node_entity = _to_normal_tensor(batch.node_entity, device=device, dtype=torch.long)
            mask = _to_normal_tensor(batch.mask, device=device, dtype=torch.bool)
            batch_vec = (
                _to_normal_tensor(batch.batch, device=device, dtype=torch.long)
                if hasattr(batch, "batch") and batch.batch is not None
                else torch.zeros(x.size(0), device=device, dtype=torch.long)
            )
            num_graphs = int(getattr(batch, "num_graphs", int(batch_vec.max().item()) + 1))
            pocket_com = _to_normal_tensor(batch.pocket_com, device=device, dtype=dtype)
            if pocket_com.ndim == 1:
                pocket_com = pocket_com.unsqueeze(0)

            flat_frag_idx, frag_batch_idx = _compute_flat_fragment_index(frag_idx_map, batch_vec, num_graphs)
            num_frags_total = int(frag_batch_idx.numel())

            native_valid_mask = (frag_idx_map >= 0) & (node_entity != NODE_LIGAND_VIRTUAL) & mask
            real_lig_heavy_mask = (
                (frag_idx_map >= 0)
                & ((node_entity == NODE_LIGAND_ATOM) | (node_entity == NODE_LIGAND_ANCHOR))
                & (x[:, 0] > 1.0)
            )
            prot_heavy_mask = (
                ((node_entity == NODE_PROTEIN_ATOM) | (node_entity == NODE_PROTEIN_VIRTUAL))
                & (x[:, 0] > 1.0)
            )

            real_atoms_per_frag = torch.zeros(num_frags_total, dtype=torch.long, device=device)
            if real_lig_heavy_mask.any():
                real_atoms_per_frag.index_add_(
                    0,
                    flat_frag_idx[real_lig_heavy_mask],
                    torch.ones(int(real_lig_heavy_mask.sum().item()), dtype=torch.long, device=device),
                )

            counts_per_graph = torch.bincount(batch_vec, minlength=num_graphs)
            pocket_com_per_node = pocket_com.repeat_interleave(counts_per_graph, dim=0)
            pocket_com_per_frag = pocket_com[frag_batch_idx] if num_frags_total > 0 else torch.empty((0, 3), device=device, dtype=dtype)

            vdw_lookup = _build_vdw_lookup(device=device, dtype=dtype)
            atomic_nums = x[:, 0].round().long().clamp(min=0, max=vdw_lookup.size(0) - 1)
            vdw_radii = vdw_lookup[atomic_nums]

            mol_info = getattr(batch, "mol_info", None) or {}
            orig_mols = mol_info.get("original")

            bond_pairs_list: list[tuple[int, int]] = []
            angle_pairs_list: list[tuple[int, int]] = []
            chiral_quads_list: list[tuple[int, int, int, int]] = []
            planar_quads_list: list[tuple[int, int, int, int]] = []
            intra_pairs_list: list[tuple[int, int]] = []
            pl_pairs_list: list[torch.Tensor] = []

            for b in range(num_graphs):
                graph_mask = batch_vec == b
                lig_real_nodes = torch.nonzero(graph_mask & real_lig_heavy_mask, as_tuple=True)[0]
                prot_nodes = torch.nonzero(graph_mask & prot_heavy_mask, as_tuple=True)[0]

                # 4) Protein-ligand heavy-atom pairs within graph b
                if lig_real_nodes.numel() > 0 and prot_nodes.numel() > 0:
                    pl_pairs_list.append(torch.cartesian_prod(lig_real_nodes, prot_nodes))

                if lig_real_nodes.numel() == 0:
                    continue

                orig_mol = (
                    orig_mols[b]
                    if orig_mols is not None and hasattr(orig_mols, "__getitem__")
                    else orig_mols
                )
                assert orig_mol is not None, "Original molecule is required for four-term correction"

                # Align local heavy atom indices in orig_mol to global node indices in batch
                # Note: SigmaDataset strips Hs; if orig_mol has Hs, filter to heavy atoms in order
                heavy_orig_atoms = [a for a in orig_mol.GetAtoms() if a.GetAtomicNum() > 1]
                if len(heavy_orig_atoms) != int(lig_real_nodes.numel()):
                    # Fallback: try RemoveHs copy
                    mol_clean = Chem.RemoveHs(deepcopy(orig_mol))
                    heavy_orig_atoms = [a for a in mol_clean.GetAtoms() if a.GetAtomicNum() > 1]
                    assert len(heavy_orig_atoms) == int(lig_real_nodes.numel()), "Ligand heavy-atom count differs from graph"
                    mol_topo = mol_clean
                else:
                    mol_topo = deepcopy(orig_mol)

                assert [a.GetAtomicNum() for a in heavy_orig_atoms] == x[lig_real_nodes, 0].long().tolist(), "Ligand element order differs from graph"
                local_to_global = {
                    int(a.GetIdx()): int(lig_real_nodes[k].item()) for k, a in enumerate(heavy_orig_atoms)
                }
                local_frag = {
                    int(a.GetIdx()): int(frag_idx_map[local_to_global[int(a.GetIdx())]].item())
                    for a in heavy_orig_atoms
                }

                # Topological shortest-path matrix in original molecule
                dist_mat = Chem.GetDistanceMatrix(mol_topo)
                heavy_local_idxs = [int(a.GetIdx()) for a in heavy_orig_atoms]

                # 1) Cross-fragment 1-2 bonds and 1-3 angle pairs + 3) Intra-ligand (dist >= 3) pairs
                n_h = len(heavy_local_idxs)
                for ii in range(n_h):
                    u_loc = heavy_local_idxs[ii]
                    fu = local_frag[u_loc]
                    u_glob = local_to_global[u_loc]
                    for jj in range(ii + 1, n_h):
                        v_loc = heavy_local_idxs[jj]
                        if fu == local_frag[v_loc]:
                            continue  # Same rigid fragment -> distance is invariant
                        d_topo = int(round(float(dist_mat[u_loc, v_loc])))
                        v_glob = local_to_global[v_loc]
                        if d_topo == 1:
                            bond_pairs_list.append((u_glob, v_glob))
                        elif d_topo == 2:
                            angle_pairs_list.append((u_glob, v_glob))
                        elif d_topo >= 3:
                            intra_pairs_list.append((u_glob, v_glob))

                # 2a) Cross-fragment tetrahedral chiral centers
                try:
                    Chem.AssignStereochemistryFrom3D(mol_topo, replaceExistingTags=True)
                except Exception:
                    pass
                chiral_centers = Chem.FindMolChiralCenters(
                    mol_topo, includeUnassigned=True, useLegacyImplementation=False
                )
                chiral_set = {int(c[0]) for c in chiral_centers}
                for c_loc in sorted(chiral_set):
                    if c_loc not in local_to_global:
                        continue
                    atom = mol_topo.GetAtomWithIdx(c_loc)
                    nbrs = sorted(
                        int(n.GetIdx())
                        for n in atom.GetNeighbors()
                        if int(n.GetIdx()) in local_to_global
                    )
                    if len(nbrs) < 3:
                        continue
                    fc = local_frag[c_loc]
                    if not any(local_frag[n] != fc for n in nbrs):
                        continue  # Entirely intra-fragment chiral center cannot invert rigidly
                    c_glob = local_to_global[c_loc]
                    for n1, n2, n3 in combinations(nbrs, 3):
                        chiral_quads_list.append(
                            (c_glob, local_to_global[n1], local_to_global[n2], local_to_global[n3])
                        )

                # 2b) Optional cross-fragment sp2 planar centers (V^0 = 0)
                if self.cfg.enable_sp2_planar:
                    for c_loc in heavy_local_idxs:
                        if c_loc in chiral_set:
                            continue
                        atom = mol_topo.GetAtomWithIdx(c_loc)
                        if atom.GetHybridization() != Chem.rdchem.HybridizationType.SP2:
                            continue
                        nbrs = sorted(
                            int(n.GetIdx())
                            for n in atom.GetNeighbors()
                            if int(n.GetIdx()) in local_to_global
                        )
                        if len(nbrs) != 3:
                            continue
                        fc = local_frag[c_loc]
                        if not any(local_frag[n] != fc for n in nbrs):
                            continue
                        c_glob = local_to_global[c_loc]
                        planar_quads_list.append(
                            (c_glob, local_to_global[nbrs[0]], local_to_global[nbrs[1]], local_to_global[nbrs[2]])
                        )

            def _pack_pairs(pairs: list[tuple[int, int]]) -> torch.Tensor:
                if not pairs:
                    return torch.empty((0, 2), dtype=torch.long, device=device)
                return torch.tensor(pairs, dtype=torch.long, device=device)

            def _pack_quads(quads: list[tuple[int, int, int, int]]) -> torch.Tensor:
                if not quads:
                    return torch.empty((0, 4), dtype=torch.long, device=device)
                return torch.tensor(quads, dtype=torch.long, device=device)

            bond_pairs = _pack_pairs(bond_pairs_list)
            angle_pairs = _pack_pairs(angle_pairs_list)
            chiral_quads = _pack_quads(chiral_quads_list)
            planar_quads = _pack_quads(planar_quads_list)
            intra_pairs = _pack_pairs(intra_pairs_list)
            pl_pairs = torch.cat(pl_pairs_list, dim=0) if pl_pairs_list else torch.empty((0, 2), dtype=torch.long, device=device)

            bond_d0 = (
                torch.linalg.norm(ref_pos[bond_pairs[:, 0]] - ref_pos[bond_pairs[:, 1]], dim=-1)
                if bond_pairs.numel() > 0
                else torch.empty((0,), dtype=dtype, device=device)
            )
            angle_d0 = (
                torch.linalg.norm(ref_pos[angle_pairs[:, 0]] - ref_pos[angle_pairs[:, 1]], dim=-1)
                if angle_pairs.numel() > 0
                else torch.empty((0,), dtype=dtype, device=device)
            )
            chiral_v0 = (
                _normalized_signed_volume(ref_pos, chiral_quads)
                if chiral_quads.numel() > 0
                else torch.empty((0,), dtype=dtype, device=device)
            )
            intra_cut = (
                self.cfg.intra_vdw_scale * (vdw_radii[intra_pairs[:, 0]] + vdw_radii[intra_pairs[:, 1]])
                if intra_pairs.numel() > 0
                else torch.empty((0,), dtype=dtype, device=device)
            )
            pl_cut = (
                self.cfg.pl_vdw_scale * (vdw_radii[pl_pairs[:, 0]] + vdw_radii[pl_pairs[:, 1]])
                if pl_pairs.numel() > 0
                else torch.empty((0,), dtype=dtype, device=device)
            )

            return BatchConstraintCache(
                flat_frag_idx=flat_frag_idx,
                num_fragments_total=num_frags_total,
                native_valid_mask=native_valid_mask,
                real_lig_heavy_mask=real_lig_heavy_mask,
                prot_heavy_mask=prot_heavy_mask,
                real_atoms_per_frag=real_atoms_per_frag,
                pocket_com_per_node=pocket_com_per_node,
                pocket_com_per_frag=pocket_com_per_frag,
                bond_pairs=bond_pairs,
                bond_d0=bond_d0,
                angle_pairs=angle_pairs,
                angle_d0=angle_d0,
                chiral_quads=chiral_quads,
                chiral_v0=chiral_v0,
                planar_quads=planar_quads,
                intra_pairs=intra_pairs,
                intra_cut=intra_cut,
                pl_pairs=pl_pairs,
                pl_cut=pl_cut,
            )

    def _scheduled_weights(self, t_val: float, is_posthoc: bool = False) -> dict[str, float]:
        """Compute smooth stage-dependent energy weights for time `t_val`."""
        cfg = self.cfg
        if is_posthoc or t_val <= cfg.t_tight:
            alpha = 1.0
        elif t_val >= cfg.t_start:
            alpha = 0.0
        else:
            # Smooth cosine ramp from 0 at t_start to 1 at t_tight
            u = (cfg.t_start - t_val) / max(cfg.t_start - cfg.t_tight, 1e-6)
            alpha = 0.5 * (1.0 - math.cos(math.pi * u))

        return {
            "k_bond": cfg.k_bond_mid + alpha * (cfg.k_bond_tight - cfg.k_bond_mid),
            "k_angle": cfg.k_angle_mid + alpha * (cfg.k_angle_tight - cfg.k_angle_mid),
            "k_chiral_base": cfg.k_chiral_base,
            "k_chiral_flip": cfg.k_chiral_flip,
            "k_planar": cfg.k_planar if cfg.enable_sp2_planar else 0.0,
            "k_intra": cfg.k_intra,
            "k_pl": cfg.k_pl,
        }

    def compute_energies(
        self,
        pos_world: torch.Tensor,
        cache: BatchConstraintCache,
        weights: dict[str, float],
    ) -> dict[str, torch.Tensor]:
        """Evaluate the 4 differentiable physical potential terms on Å world coordinates."""
        zero = pos_world.new_zeros(())
        eps = 1e-6

        # 1) Cross-fragment covalent term E_cov (1-2 bonds + 1-3 angles)
        e_bond = zero
        if cache.bond_pairs.numel() > 0 and weights["k_bond"] > 0.0:
            diff = pos_world[cache.bond_pairs[:, 0]] - pos_world[cache.bond_pairs[:, 1]]
            dist = torch.sqrt((diff * diff).sum(dim=-1) + eps * eps)
            e_bond = 0.5 * weights["k_bond"] * torch.sum((dist - cache.bond_d0) ** 2)

        e_angle = zero
        if cache.angle_pairs.numel() > 0 and weights["k_angle"] > 0.0:
            diff = pos_world[cache.angle_pairs[:, 0]] - pos_world[cache.angle_pairs[:, 1]]
            dist = torch.sqrt((diff * diff).sum(dim=-1) + eps * eps)
            e_angle = 0.5 * weights["k_angle"] * torch.sum((dist - cache.angle_d0) ** 2)

        e_cov = e_bond + e_angle

        # 2) Scale-normalized smooth opposite-sign weighted chiral term E_chiral (+ optional sp2 planarity)
        e_chiral = zero
        if cache.chiral_quads.numel() > 0 and (weights["k_chiral_base"] > 0.0 or weights["k_chiral_flip"] > 0.0):
            v_cur = _normalized_signed_volume(pos_world, cache.chiral_quads, eps=eps)
            v0 = cache.chiral_v0
            # Continuous smooth weight: transitions smoothly from k_base (same sign) to k_flip (opposite sign)
            gate = torch.sigmoid(-(v_cur * v0) / max(self.cfg.chiral_tau, 1e-4))
            w = weights["k_chiral_base"] + (weights["k_chiral_flip"] - weights["k_chiral_base"]) * gate
            e_chiral = e_chiral + 0.5 * torch.sum(w * (v_cur - v0) ** 2)

        if cache.planar_quads.numel() > 0 and weights["k_planar"] > 0.0:
            v_pl = _normalized_signed_volume(pos_world, cache.planar_quads, eps=eps)
            e_chiral = e_chiral + 0.5 * weights["k_planar"] * torch.sum(v_pl ** 2)

        # 3) Intra-ligand inter-fragment soft-core repulsion E_intra
        e_intra = zero
        if cache.intra_pairs.numel() > 0 and weights["k_intra"] > 0.0:
            diff = pos_world[cache.intra_pairs[:, 0]] - pos_world[cache.intra_pairs[:, 1]]
            dist = torch.sqrt((diff * diff).sum(dim=-1) + eps * eps)
            overlap = torch.clamp(cache.intra_cut - dist, min=0.0)
            e_intra = 0.5 * weights["k_intra"] * torch.sum(overlap * overlap)

        # 4) Protein-ligand soft-core repulsion E_pl (protein coords detached so gradient only flows to ligand)
        e_pl = zero
        if cache.pl_pairs.numel() > 0 and weights["k_pl"] > 0.0:
            lig_p = pos_world[cache.pl_pairs[:, 0]]
            prot_p = pos_world[cache.pl_pairs[:, 1]].detach()
            diff = lig_p - prot_p
            dist = torch.sqrt((diff * diff).sum(dim=-1) + eps * eps)
            overlap = torch.clamp(cache.pl_cut - dist, min=0.0)
            e_pl = 0.5 * weights["k_pl"] * torch.sum(overlap * overlap)

        e_total = e_cov + e_chiral + e_intra + e_pl
        return {
            "total": e_total,
            "E_cov": e_cov,
            "E_chiral": e_chiral,
            "E_intra": e_intra,
            "E_pl": e_pl,
        }

    def _compute_native_mass_inertia_angstrom(
        self,
        pos_world: torch.Tensor,
        T_world: torch.Tensor,
        cache: BatchConstraintCache,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-fragment mass and inertia tensor (Å²) on native valid nodes about native pivot `T_world`."""
        F = cache.num_fragments_total
        device, dtype = pos_world.device, pos_world.dtype
        valid = cache.native_valid_mask
        f_idx = cache.flat_frag_idx[valid]
        rel = pos_world[valid] - T_world[f_idx]  # [M_valid, 3]

        mass = torch.zeros(F, device=device, dtype=dtype)
        mass.index_add_(0, f_idx, torch.ones(f_idx.size(0), device=device, dtype=dtype))
        mass = mass.clamp(min=1.0)

        I3 = torch.eye(3, device=device, dtype=dtype)
        rr = (rel * rel).sum(dim=-1)  # [M_valid]
        term1 = rr[:, None, None] * I3  # [M_valid, 3, 3]
        term2 = rel[:, :, None] * rel[:, None, :]  # [M_valid, 3, 3]
        per_atom_I = term1 - term2

        inertia = torch.zeros((F, 3, 3), device=device, dtype=dtype)
        inertia.index_add_(0, f_idx, per_atom_I)
        # Explicit isotropic damping guarantees SPD inertia even for linear fragments
        inertia = inertia + self.cfg.inertia_damping * I3.unsqueeze(0)
        return mass, inertia

    @staticmethod
    def _apply_rigid_update_tensor(
        pos_t: torch.Tensor,
        flat_frag_idx: torch.Tensor,
        T_t: torch.Tensor,
        delta_T_norm: torch.Tensor,
        delta_R: torch.Tensor,
    ) -> torch.Tensor:
        """Apply synchronized rigid-body update `(delta_R, delta_T_norm)` around `T_t` to all ligand nodes."""
        is_lig = flat_frag_idx >= 0
        if not is_lig.any():
            return pos_t
        f_g = flat_frag_idx[is_lig]
        rel = pos_t[is_lig] - T_t[f_g]
        rel_rot = torch.matmul(delta_R[f_g], rel.unsqueeze(-1)).squeeze(-1)
        new_pts = rel_rot + T_t[f_g] + delta_T_norm[f_g]
        pos_new = pos_t.clone()
        pos_new[is_lig] = new_pts
        return pos_new

    def refine(
        self,
        batch: Any,
        cache: BatchConstraintCache,
        pos_t: torch.Tensor,
        T_t: torch.Tensor,
        R_t: torch.Tensor,
        *,
        t_val: float,
        num_iters: int,
        is_posthoc: bool = False,
        denoiser: Any | None = None,
        telemetry: PhysicsTelemetry | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run `num_iters` rigid-body Newton-Euler physics correction steps, synchronizing `(pos_t, T_t, R_t)`."""
        if num_iters <= 0 or cache.num_fragments_total == 0:
            return pos_t, T_t, R_t

        t0 = time.perf_counter()
        weights = self._scheduled_weights(t_val, is_posthoc=is_posthoc)
        scale = self.cfg.dimensional_scale
        max_rot_rad = math.radians(self.cfg.max_rot_step_deg)

        pos_cur = _to_normal_tensor(pos_t)
        T_cur = _to_normal_tensor(T_t)
        R_cur = _to_normal_tensor(R_t)

        if telemetry is not None:
            telemetry.num_corrector_calls += 1

        # Comparable telemetry uses tight/posthoc weights for BOTH endpoints,
        # even while the optimization schedule changes its own weights.
        evaluation_weights = self._scheduled_weights(0.0, is_posthoc=True)
        if telemetry is not None and not telemetry.initial_energies:
            with torch.inference_mode(False), torch.no_grad():
                initial_world = pos_cur * scale + cache.pocket_com_per_node
                telemetry.initial_energies = {k: float(v.item()) for k, v in
                    self.compute_energies(initial_world, cache, evaluation_weights).items()}
                telemetry.energy_evaluation_weights = dict(evaluation_weights)

        for _ in range(num_iters):
            with torch.inference_mode(False), torch.enable_grad():
                pos_world = (pos_cur * scale + cache.pocket_com_per_node).detach().clone().requires_grad_(True)
                energies = self.compute_energies(pos_world, cache, weights)
                e_total = energies["total"]

                if telemetry is not None:
                    telemetry.num_grad_evals += 1

                if not e_total.requires_grad:
                    break
                grad_pos = torch.autograd.grad(e_total, pos_world, create_graph=False, retain_graph=False)[0]
                forces_world = -grad_pos.detach()

            # Zero out any non-real-ligand-heavy-atom forces as a strict safety invariant
            forces_world = forces_world * cache.real_lig_heavy_mask.to(forces_world.dtype).unsqueeze(-1)

            with torch.no_grad():
                pos_world_det = pos_cur * scale + cache.pocket_com_per_node
                T_world = T_cur * scale + cache.pocket_com_per_frag

                # Accumulate fragment net force & torque about native pivot T_world
                real_mask = cache.real_lig_heavy_mask
                f_real = cache.flat_frag_idx[real_mask]
                f_vec = forces_world[real_mask]
                rel_real = pos_world_det[real_mask] - T_world[f_real]
                tau_vec = torch.cross(rel_real, f_vec, dim=-1)

                F = cache.num_fragments_total
                F_frag = torch.zeros((F, 3), device=pos_cur.device, dtype=pos_cur.dtype)
                Tau_frag = torch.zeros((F, 3), device=pos_cur.device, dtype=pos_cur.dtype)
                F_frag.index_add_(0, f_real, f_vec)
                Tau_frag.index_add_(0, f_real, tau_vec)

                # Unified native-pivot mass & regularized inertia (Å²)
                mass, inertia = self._compute_native_mass_inertia_angstrom(pos_world_det, T_world, cache)

                # Newton-Euler increments
                dT_world = self.cfg.step_size_T * (F_frag / mass.unsqueeze(-1))  # [F, 3] (Å)
                dW_world = self.cfg.step_size_R * torch.linalg.solve(inertia, Tau_frag.unsqueeze(-1)).squeeze(-1)  # [F, 3] (rad)

                # Force zero angular update for single-heavy-atom fragments
                single_heavy = cache.real_atoms_per_frag <= 1
                if single_heavy.any():
                    dW_world = torch.where(single_heavy.unsqueeze(-1), torch.zeros_like(dW_world), dW_world)

                # Safe per-step norm clamping
                t_norms = torch.linalg.norm(dT_world, dim=-1, keepdim=True)
                t_scale = torch.clamp(self.cfg.max_trans_step_A / (t_norms + 1e-12), max=1.0)
                dT_world = dT_world * t_scale

                w_norms = torch.linalg.norm(dW_world, dim=-1, keepdim=True)
                w_scale = torch.clamp(max_rot_rad / (w_norms + 1e-12), max=1.0)
                dW_world = dW_world * w_scale

                if telemetry is not None:
                    telemetry.cum_trans_correction_A += float(torch.linalg.norm(dT_world, dim=-1).mean().item())
                    telemetry.cum_rot_correction_deg += float(
                        torch.rad2deg(torch.linalg.norm(dW_world, dim=-1)).mean().item()
                    )

                # Synchronized rigid-body update of (T_cur, R_cur, pos_cur)
                dT_norm = dT_world / scale
                delta_R = _rodrigues_exp(dW_world)  # [F, 3, 3]
                T_next = T_cur + dT_norm
                R_next = torch.matmul(delta_R, R_cur)

                if denoiser is not None and hasattr(denoiser, "_apply_transformations"):
                    pos_next = denoiser._apply_transformations(
                        pos_0=pos_cur,
                        batch=batch,
                        T0=T_cur,
                        R0=R_cur,
                        T_t=T_next,
                        R_t=R_next,
                    )
                else:
                    pos_next = self._apply_rigid_update_tensor(
                        pos_t=pos_cur,
                        flat_frag_idx=cache.flat_frag_idx,
                        T_t=T_cur,
                        delta_T_norm=dT_norm,
                        delta_R=delta_R,
                    )

                pos_cur, T_cur, R_cur = pos_next, T_next, R_next

        if telemetry is not None:
            with torch.inference_mode(False), torch.no_grad():
                final_world = _to_normal_tensor(pos_cur) * scale + cache.pocket_com_per_node
                telemetry.final_energies = {k: float(v.item()) for k, v in
                    self.compute_energies(final_world, cache, evaluation_weights).items()}
            telemetry.wall_time_sec += time.perf_counter() - t0
        return pos_cur, T_cur, R_cur

    def step_in_sampling(
        self,
        batch: Any,
        cache: BatchConstraintCache,
        pos_t: torch.Tensor,
        T_t: torch.Tensor,
        R_t: torch.Tensor,
        *,
        t_val: float,
        step_idx: int,
        total_updates: int,
        denoiser: Any | None = None,
        telemetry: PhysicsTelemetry | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Determine iteration count for reverse step `step_idx` at time `t_val` and run correction."""
        if t_val > self.cfg.t_start:
            return pos_t, T_t, R_t

        is_final_window = step_idx >= (total_updates - self.cfg.final_steps_count)
        if is_final_window:
            n_iters = self.cfg.num_iters_final
        elif t_val <= self.cfg.t_tight:
            n_iters = self.cfg.num_iters_late
        else:
            n_iters = self.cfg.num_iters_mid

        return self.refine(
            batch=batch,
            cache=cache,
            pos_t=pos_t,
            T_t=T_t,
            R_t=R_t,
            t_val=t_val,
            num_iters=n_iters,
            is_posthoc=False,
            denoiser=denoiser,
            telemetry=telemetry,
        )

    def step_posthoc(
        self,
        batch: Any,
        cache: BatchConstraintCache,
        pos_t: torch.Tensor,
        T_t: torch.Tensor,
        R_t: torch.Tensor,
        *,
        denoiser: Any | None = None,
        telemetry: PhysicsTelemetry | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Arm B post-hoc rigid-body physics refinement after all diffusion steps finish."""
        return self.refine(
            batch=batch,
            cache=cache,
            pos_t=pos_t,
            T_t=T_t,
            R_t=R_t,
            t_val=0.0,
            num_iters=self.cfg.posthoc_iters,
            is_posthoc=True,
            denoiser=denoiser,
            telemetry=telemetry,
        )
