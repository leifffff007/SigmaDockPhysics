"""Unit & rigid-body kinematics verification tests for `SigmaDockPhysics/`.

Run in the SigmaDock environment (with PyTorch + RDKit):
    pytest tests/test_rigid_body_corrector.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from physics_guidance import (  # noqa: E402
    BatchConstraintCache,
    NODE_LIGAND_ANCHOR,
    NODE_LIGAND_ATOM,
    NODE_LIGAND_DUMMY,
    NODE_LIGAND_VIRTUAL,
    NODE_PROTEIN_ATOM,
    NODE_PROTEIN_VIRTUAL,
    PhysicsGuidanceConfig,
    PhysicsTelemetry,
    RigidBodyPhysicsCorrector,
    _normalized_signed_volume,
)


def _make_synthetic_system(
    *,
    include_single_heavy_frag: bool = False,
    include_linear_frag: bool = False,
    invert_chiral: bool = False,
    add_protein_clash: bool = False,
    inside_inference_mode: bool = False,
) -> tuple[SimpleNamespace, BatchConstraintCache, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a synthetic 2- or 3-fragment protein-ligand batch with native dummy & virtual nodes."""
    scale = 2.7
    pocket_com = torch.tensor([[10.0, -5.0, 2.0]], dtype=torch.float32)

    # Protein heavy atoms (including a C-alpha labeled NODE_PROTEIN_VIRTUAL=5)
    prot_coords = torch.tensor(
        [
            [14.0, -5.0, 2.0],  # protein_atom (C)
            [10.2, -5.0, 2.0] if add_protein_clash else [15.5, -5.0, 2.0],  # protein_virtual (C-alpha!)
        ],
        dtype=torch.float32,
    )
    prot_z = torch.tensor([6.0, 6.0], dtype=torch.float32)
    prot_ne = torch.tensor([NODE_PROTEIN_ATOM, NODE_PROTEIN_VIRTUAL], dtype=torch.long)

    # Fragment 0: tetrahedral chiral center C(0) + 2 intra-frag neighbors (1, 2) + 1 dummy (5) + 1 virtual (6)
    # Fragment 1: 3-atom rigid group (3, 4, 7) where atom 3 bonds to C(0) across fragment boundary
    # Reference tetrahedral coordinates around C(0) at pocket_com
    c0 = pocket_com[0]
    f0_real = torch.stack(
        [
            c0 + torch.tensor([0.0, 0.0, 0.0]),      # 0: chiral center (anchor)
            c0 + torch.tensor([1.5, 0.0, 0.0]),      # 1: ligand_atom
            c0 + torch.tensor([-0.5, 1.4, 0.0]),     # 2: ligand_atom
        ],
        dim=0,
    )
    # Neighbor 3 across cut bond (0 - 3) in fragment 1
    n3_ref = c0 + torch.tensor([-0.5, -0.7, 1.25])
    f1_real = torch.stack(
        [
            n3_ref,                                  # 3: anchor in frag 1
            n3_ref + torch.tensor([0.0, -1.2, 0.8]), # 4: ligand_atom in frag 1
            n3_ref + torch.tensor([1.1, -0.6, 0.9]), # 5: ligand_atom in frag 1
        ],
        dim=0,
    )

    if include_linear_frag:
        # Make fragment 1 purely 2-atom linear (atoms 3, 4 only)
        f1_real = f1_real[:2]

    # Dummies: one unmasked dummy on frag 0 at n3_ref, one unmasked dummy on frag 1 at c0
    dummies = torch.stack([n3_ref, c0], dim=0)
    virtuals = torch.stack([f0_real.mean(dim=0), f1_real.mean(dim=0)], dim=0)

    lig_coords_list = [f0_real, f1_real]
    lig_z_list = [torch.full((f0_real.size(0),), 6.0), torch.full((f1_real.size(0),), 6.0)]
    lig_ne_list = [
        torch.tensor([NODE_LIGAND_ANCHOR, NODE_LIGAND_ATOM, NODE_LIGAND_ATOM], dtype=torch.long),
        torch.tensor([NODE_LIGAND_ANCHOR] + [NODE_LIGAND_ATOM] * (f1_real.size(0) - 1), dtype=torch.long),
    ]
    lig_frag_list = [
        torch.zeros(f0_real.size(0), dtype=torch.long),
        torch.ones(f1_real.size(0), dtype=torch.long),
    ]
    lig_mask_list = [torch.ones(f0_real.size(0), dtype=torch.bool), torch.ones(f1_real.size(0), dtype=torch.bool)]

    if include_single_heavy_frag:
        # Fragment 2: 1 real heavy atom + 1 unmasked dummy (native mass=2, real_atoms_per_frag=1)
        f2_real = (c0 + torch.tensor([0.0, 2.8, 0.5])).unsqueeze(0)
        f2_dummy = (c0 + torch.tensor([0.0, 1.4, 0.5])).unsqueeze(0)
        lig_coords_list.append(f2_real)
        lig_z_list.append(torch.tensor([8.0]))
        lig_ne_list.append(torch.tensor([NODE_LIGAND_ANCHOR], dtype=torch.long))
        lig_frag_list.append(torch.tensor([2], dtype=torch.long))
        lig_mask_list.append(torch.tensor([True], dtype=torch.bool))
        dummies = torch.cat([dummies, f2_dummy], dim=0)

    # Append dummies and virtuals
    dummy_frags = [0, 1] + ([2] if include_single_heavy_frag else [])
    lig_coords_list.extend([dummies, virtuals])
    lig_z_list.extend([torch.zeros(dummies.size(0)), torch.zeros(virtuals.size(0))])
    lig_ne_list.extend(
        [
            torch.full((dummies.size(0),), NODE_LIGAND_DUMMY, dtype=torch.long),
            torch.full((virtuals.size(0),), NODE_LIGAND_VIRTUAL, dtype=torch.long),
        ]
    )
    lig_frag_list.extend([torch.tensor(dummy_frags, dtype=torch.long), torch.tensor([0, 1], dtype=torch.long)])
    lig_mask_list.extend([torch.ones(dummies.size(0), dtype=torch.bool), torch.ones(virtuals.size(0), dtype=torch.bool)])

    ref_pos = torch.cat([prot_coords, *lig_coords_list], dim=0)
    z_all = torch.cat([prot_z, *lig_z_list], dim=0)
    x = torch.zeros((ref_pos.size(0), 10), dtype=torch.float32)
    x[:, 0] = z_all
    node_entity = torch.cat([prot_ne, *lig_ne_list], dim=0)
    frag_idx_map = torch.cat([torch.full((prot_coords.size(0),), -1, dtype=torch.long), *lig_frag_list], dim=0)
    mask = torch.cat([torch.ones(prot_coords.size(0), dtype=torch.bool), *lig_mask_list], dim=0)
    batch_vec = torch.zeros(ref_pos.size(0), dtype=torch.long)

    # Perturb fragment 1 to create bond stretching, angle distortion, or chiral inversion
    pos_world_cur = ref_pos.clone()
    f1_mask = frag_idx_map == 1
    if invert_chiral:
        # Mirror fragment 1 across z=c0[2] (rigid translation + reflection-free 180° shift to negative z)
        shift = torch.tensor([0.0, 0.0, -2.5])
        pos_world_cur[f1_mask] = pos_world_cur[f1_mask] + shift
    else:
        pos_world_cur[f1_mask] = pos_world_cur[f1_mask] + torch.tensor([0.5, -0.3, 0.4])

    pos_t = (pos_world_cur - pocket_com) / scale

    # Compute exact native COM T_t over (frag >= 0) & (ne != ligand_virtual) & mask
    num_frags = int(frag_idx_map.max().item()) + 1
    valid_native = (frag_idx_map >= 0) & (node_entity != NODE_LIGAND_VIRTUAL) & mask
    T_t = torch.stack([pos_t[valid_native & (frag_idx_map == f)].mean(dim=0) for f in range(num_frags)], dim=0)
    R_t = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(num_frags, 1, 1)

    # Global node indices for real ligand atoms (after 2 protein atoms)
    off = prot_coords.size(0)
    # 0=chiral C, 1,2=frag0 nbrs, 3=frag1 anchor, 4=frag1 nbr
    bond_pairs = torch.tensor([[off + 0, off + 3]], dtype=torch.long)
    angle_pairs = torch.tensor([[off + 1, off + 3], [off + 2, off + 3], [off + 0, off + 4]], dtype=torch.long)
    chiral_quads = torch.tensor([[off + 0, off + 1, off + 2, off + 3]], dtype=torch.long)
    intra_pairs = torch.tensor([[off + 1, off + 4], [off + 2, off + 4]], dtype=torch.long)
    pl_pairs = torch.cartesian_prod(
        torch.tensor([off + 0, off + 1, off + 2, off + 3, off + 4], dtype=torch.long),
        torch.tensor([0, 1], dtype=torch.long),
    )

    if inside_inference_mode:
        with torch.inference_mode(True):
            x = x.clone()
            ref_pos = ref_pos.clone()
            pos_t = pos_t.clone()
            T_t = T_t.clone()
            R_t = R_t.clone()
            pocket_com = pocket_com.clone()

    batch = SimpleNamespace(
        x=x,
        ref_pos=ref_pos,
        pos_t=pos_t,
        frag_idx_map=frag_idx_map,
        node_entity=node_entity,
        mask=mask,
        batch=batch_vec,
        num_graphs=1,
        pocket_com=pocket_com,
        mol_info={},
    )

    real_lig_heavy_mask = (frag_idx_map >= 0) & (node_entity <= 1) & (x[:, 0] > 1.0)
    prot_heavy_mask = ((node_entity == NODE_PROTEIN_ATOM) | (node_entity == NODE_PROTEIN_VIRTUAL)) & (x[:, 0] > 1.0)
    real_atoms_per_frag = torch.tensor(
        [int((real_lig_heavy_mask & (frag_idx_map == f)).sum().item()) for f in range(num_frags)], dtype=torch.long
    )

    with torch.inference_mode(False):
        ref_n = ref_pos.detach().clone()
        com_n = pocket_com.detach().clone()
        cache = BatchConstraintCache(
            flat_frag_idx=frag_idx_map.detach().clone(),
            num_fragments_total=num_frags,
            native_valid_mask=valid_native.detach().clone(),
            real_lig_heavy_mask=real_lig_heavy_mask.detach().clone(),
            prot_heavy_mask=prot_heavy_mask.detach().clone(),
            real_atoms_per_frag=real_atoms_per_frag.detach().clone(),
            pocket_com_per_node=com_n.repeat(ref_n.size(0), 1),
            pocket_com_per_frag=com_n.repeat(num_frags, 1),
            bond_pairs=bond_pairs,
            bond_d0=torch.linalg.norm(ref_n[bond_pairs[:, 0]] - ref_n[bond_pairs[:, 1]], dim=-1),
            angle_pairs=angle_pairs,
            angle_d0=torch.linalg.norm(ref_n[angle_pairs[:, 0]] - ref_n[angle_pairs[:, 1]], dim=-1),
            chiral_quads=chiral_quads,
            chiral_v0=_normalized_signed_volume(ref_n, chiral_quads),
            planar_quads=torch.empty((0, 4), dtype=torch.long),
            intra_pairs=intra_pairs,
            intra_cut=torch.full((intra_pairs.size(0),), 2.55),
            pl_pairs=pl_pairs,
            pl_cut=torch.full((pl_pairs.size(0),), 2.65),
        )
    return batch, cache, pos_t, T_t, R_t


def test_rigid_body_isometry_and_pivot_sync() -> None:
    """Verify intra-fragment distances are preserved and (pos_t, T_t, R_t) stay strictly synchronized."""
    batch, cache, pos_t, T_t, R_t = _make_synthetic_system(add_protein_clash=True)
    corrector = RigidBodyPhysicsCorrector(PhysicsGuidanceConfig(mode="posthoc", posthoc_iters=5))
    tel = PhysicsTelemetry(mode="posthoc")

    pos_before = pos_t.clone()
    pos_after, T_after, R_after = corrector.step_posthoc(batch, cache, pos_t, T_t, R_t, telemetry=tel)

    # 1. Protein atoms must not move
    prot_mask = batch.frag_idx_map == -1
    assert torch.allclose(pos_after[prot_mask], pos_before[prot_mask], atol=1e-6)

    # 2. Exact intra-fragment pairwise distance preservation (rigid-body isometry)
    for f in range(cache.num_fragments_total):
        sel = cache.flat_frag_idx == f
        d_before = torch.cdist(pos_before[sel] * 2.7, pos_before[sel] * 2.7)
        d_after = torch.cdist(pos_after[sel] * 2.7, pos_after[sel] * 2.7)
        assert torch.allclose(d_before, d_after, atol=1e-5), f"Frag {f} lost rigidity!"

    # 3. Exact native COM synchronization: mean(valid_pts) == T_after
    for f in range(cache.num_fragments_total):
        sel = cache.native_valid_mask & (cache.flat_frag_idx == f)
        recomputed_com = pos_after[sel].mean(dim=0)
        assert torch.allclose(recomputed_com, T_after[f], atol=1e-5), f"Frag {f} COM desync!"

    # 4. Exact SO(3) orthogonality & det == +1
    I3 = torch.eye(3).unsqueeze(0).expand_as(R_after)
    assert torch.allclose(R_after @ R_after.transpose(-1, -2), I3, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R_after), torch.ones(cache.num_fragments_total), atol=1e-5)

    # 5. Telemetry budget recorded accurately
    assert tel.num_grad_evals == 5
    assert tel.num_corrector_calls == 1
    assert tel.cum_trans_correction_A > 0.0


def test_single_heavy_atom_zero_rotation_and_linear_stability() -> None:
    """Verify single-heavy-atom fragment gets delta_R == I and linear fragment stays finite & clamped."""
    batch, cache, pos_t, T_t, R_t = _make_synthetic_system(
        include_single_heavy_frag=True,
        include_linear_frag=True,
    )
    corrector = RigidBodyPhysicsCorrector(
        PhysicsGuidanceConfig(mode="posthoc", posthoc_iters=3, max_rot_step_deg=10.0)
    )
    pos_after, T_after, R_after = corrector.step_posthoc(batch, cache, pos_t, T_t, R_t)

    assert torch.isfinite(pos_after).all()
    assert torch.isfinite(T_after).all()
    assert torch.isfinite(R_after).all()

    # Fragment 2 has real_atoms_per_frag == 1 -> R_after[2] must remain exact identity
    assert cache.real_atoms_per_frag[2].item() == 1
    assert torch.allclose(R_after[2], torch.eye(3), atol=1e-6)


def test_energy_descent_and_chiral_flip_recovery() -> None:
    """Verify monotonic energy decrease and smooth chiral barrier recovery."""
    batch, cache, pos_t, T_t, R_t = _make_synthetic_system(invert_chiral=True, add_protein_clash=True)
    cfg = PhysicsGuidanceConfig(
        mode="posthoc",
        posthoc_iters=40,
        step_size_T=0.015,
        step_size_R=0.015,
        k_chiral_flip=25.0,
    )
    corrector = RigidBodyPhysicsCorrector(cfg)
    tel = PhysicsTelemetry(mode="posthoc")

    # Confirm initial chiral sign is inverted
    pos_world_0 = pos_t * 2.7 + cache.pocket_com_per_node
    v_init = _normalized_signed_volume(pos_world_0, cache.chiral_quads).item()
    v_target = cache.chiral_v0.item()
    assert v_init * v_target < 0.0

    pos_after, _, _ = corrector.step_posthoc(batch, cache, pos_t, T_t, R_t, telemetry=tel)
    assert tel.final_energies["total"] < tel.initial_energies["total"]

    pos_world_1 = pos_after * 2.7 + cache.pocket_com_per_node
    v_final = _normalized_signed_volume(pos_world_1, cache.chiral_quads).item()
    assert v_final * v_target > 0.0, f"Chiral center failed to recover sign: v_init={v_init:.3f}, v_final={v_final:.3f}, v0={v_target:.3f}"


def test_inference_mode_autograd_safety() -> None:
    """Verify corrector runs cleanly even when all input tensors were created inside torch.inference_mode(True)."""
    batch, cache, pos_t, T_t, R_t = _make_synthetic_system(inside_inference_mode=True)
    corrector = RigidBodyPhysicsCorrector(PhysicsGuidanceConfig(mode="posthoc", posthoc_iters=3))

    with torch.inference_mode(True):
        pos_after, T_after, R_after = corrector.step_posthoc(batch, cache, pos_t, T_t, R_t)

    assert torch.isfinite(pos_after).all()
    assert torch.isfinite(T_after).all()
    assert torch.isfinite(R_after).all()


def test_mode_none_delegates_directly_to_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Arm A (`mode='none'`) calls upstream `sigmadock.diff.sampling.sampler` directly."""
    import guided_sampling as gs

    sentinel = (object(), torch.zeros(2, 3, 3), [])
    called_kwargs = {}

    def _fake_upstream(**kwargs):
        called_kwargs.update(kwargs)
        return sentinel

    monkeypatch.setattr(gs, "upstream_sampler", _fake_upstream)
    out_b, out_p, out_l, tel = gs.guided_sampler(
        denoiser=None,  # type: ignore[arg-type]
        batch=None,     # type: ignore[arg-type]
        physics_guide=RigidBodyPhysicsCorrector(PhysicsGuidanceConfig(mode="none")),
    )
    assert out_b is sentinel[0]
    assert out_p is sentinel[1]
    assert tel["mode"] == "none"
    assert tel["num_grad_evals"] == 0
    assert called_kwargs["num_steps"] == 25
    assert called_kwargs["discretization"] == "edm"
    assert math.isclose(called_kwargs["t_min"], 0.002)
    assert math.isclose(called_kwargs["noise_scale"], 0.5)


def test_rdkit_vdw_and_default_equal_gradient_budget():
    from rdkit import Chem
    from physics_guidance import _build_vdw_lookup
    radii = _build_vdw_lookup(torch.device('cpu'), torch.float64)
    for z in (6, 7, 8, 16, 30):
        assert radii[z].item() == Chem.GetPeriodicTable().GetRvdw(z)
    cfg = PhysicsGuidanceConfig()
    times = (1. + torch.arange(25) / 24 * (.002 ** (1 / 3) - 1.)) ** 3
    total = 0
    for i, t in enumerate(times[:-1]):
        if t > cfg.t_start:
            continue
        total += cfg.num_iters_final if i >= 24 - cfg.final_steps_count else (
            cfg.num_iters_late if t <= cfg.t_tight else cfg.num_iters_mid)
    assert total == cfg.posthoc_iters == 23


def test_telemetry_energy_is_after_last_update_with_common_weights():
    batch, cache, pos_t, T_t, R_t = _make_synthetic_system(invert_chiral=True, add_protein_clash=True)
    corrector = RigidBodyPhysicsCorrector(PhysicsGuidanceConfig(mode='in_sampling'))
    telemetry = PhysicsTelemetry(mode='in_sampling')
    reference_weights = corrector._scheduled_weights(0.0, is_posthoc=True)
    expected_before = corrector.compute_energies(pos_t * 2.7 + cache.pocket_com_per_node, cache, reference_weights)
    after, T_after, R_after = corrector.refine(batch, cache, pos_t, T_t, R_t,
                                  t_val=.35, num_iters=1, telemetry=telemetry)
    expected_after = corrector.compute_energies(after * 2.7 + cache.pocket_com_per_node, cache, reference_weights)
    assert telemetry.num_grad_evals == 1  # Endpoint energy evaluations do not use gradients.
    assert telemetry.energy_evaluation_weights == reference_weights
    for key in expected_before:
        assert math.isclose(telemetry.initial_energies[key], expected_before[key].item(), abs_tol=1e-6)
        assert math.isclose(telemetry.final_energies[key], expected_after[key].item(), abs_tol=1e-6)
    # The second call must not overwrite the initial reference point with a different schedule.
    corrector.refine(batch, cache, after, T_after, R_after, t_val=.1, num_iters=1, telemetry=telemetry)
    assert telemetry.initial_energies['total'] == expected_before['total'].item()


def test_chiral_verifier_prefers_saved_actual_labels(monkeypatch):
    from rdkit import Chem
    import numpy as np
    import verify_fr3d_chiral_boundaries as verifier
    mol = Chem.MolFromSmiles('F[C@H](Cl)Br')
    xyz = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[1.,0.,1.]])
    metadata = dict(frag_idx_map=[0,0,1,1],num_fragments=2,cut_bonds=[[1,2],[1,3]])
    payload = {'results':{'synthetic':[dict(lig_ref=mol,x0=xyz,x0_hat=xyz,seed=2,frag_metadata=metadata)]}}
    import torch
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: payload)
    monkeypatch.setattr(verifier, 'detect_flipped_centers', lambda *args: [dict(atom_idx=1,cip_x0='R',cip_hat='S',rs_flipped=True,vol_sign_flipped=True)])
    def forbidden(*args, **kwargs):
        raise AssertionError('Should not re-fragment when historical labels are saved')
    monkeypatch.setattr(verifier, 'inspect_fr3d_boundary', forbidden)
    rows = verifier.run_from_predictions_pt(Path('synthetic.pt'),'canonical',False,10)
    assert rows[0]['evidence_source'] == 'saved_runtime_frag_metadata'
    assert rows[0]['crosses_fr3d_saved']
    assert rows[0]['neighbor_frag_ids'] == {0:0,2:1,3:1}
