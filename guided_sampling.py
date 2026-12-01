"""Non-invasive guided sampler wrapper for SigmaDock.

- When `physics_guide is None` or `physics_guide.cfg.mode == "none"` (Arm A):
  delegates directly to upstream `sigmadock.diff.sampling.sampler` untouched,
  guaranteeing bit-for-bit identical replay.
- When `mode == "posthoc"` (Arm B):
  runs the exact upstream reverse diffusion schedule, then applies `step_posthoc`.
- When `mode == "in_sampling"` (Arm C):
  applies `step_in_sampling` after each reverse step's `_apply_transformations`
  and before `_update_batch` so subsequent local edges observe corrected geometry.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

import torch
from torch_geometric.data import Batch
from tqdm import tqdm

import runtime_paths  # Locate unchanged upstream checkout.
from sigmadock.diff.sampling import sampler as upstream_sampler
from sigmadock.diff.se3_diffuser import SE3Diffuser

from physics_guidance import PhysicsTelemetry, RigidBodyPhysicsCorrector


def guided_sampler(
    denoiser: SE3Diffuser,
    batch: Batch,
    t_min: float = 0.002,
    rho: float = 3.0,
    t_max: float = 1.0,
    num_steps: int = 25,
    noise_scale: float = 0.5,
    noise_decay: float = 2.0,
    solver: Literal["euler", "heun"] = "euler",
    discretization: Literal["power", "edm"] = "edm",
    use_true_scores: bool = False,
    verbose: bool = False,
    physics_guide: RigidBodyPhysicsCorrector | None = None,
) -> tuple[Batch, torch.Tensor, list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Run SigmaDock reverse sampling with optional rigid-body physics guidance.

    Default diffusion arguments match the locked historical baseline:
    25 time points (24 reverse updates), EDM discretization, t_min=0.002, noise_scale=0.5.
    """
    # Arm A: delegate directly to untouched upstream sampler for exact bit-for-bit parity
    if physics_guide is None or physics_guide.cfg.mode == "none":
        out_batch, all_pos, all_losses = upstream_sampler(
            denoiser=denoiser,
            batch=batch,
            t_min=t_min,
            rho=rho,
            t_max=t_max,
            num_steps=num_steps,
            noise_scale=noise_scale,
            noise_decay=noise_decay,
            solver=solver,
            discretization=discretization,
            use_true_scores=use_true_scores,
            verbose=verbose,
        )
        return out_batch, all_pos, all_losses, PhysicsTelemetry(mode="none").to_dict()

    assert 0.0 <= noise_scale <= 1.0, "Noise scale must be in [0, 1]."
    telemetry = PhysicsTelemetry(mode=physics_guide.cfg.mode)

    batch = denoiser._prepare_batch(batch)
    pos_0, T_0, R_0, num_fragments = denoiser._get_initial_states(batch)
    T_T, R_T = denoiser.diffuser.sample_ref(torch.sum(num_fragments), batch.x.device)

    pos_T = denoiser._apply_transformations(
        pos_0=pos_0,
        batch=batch,
        T0=T_0,
        R0=R_0,
        T_t=T_T,
        R_t=R_T,
    )

    step_indices = torch.arange(num_steps, device=batch.x.device)
    if discretization == "power":
        timesteps = torch.linspace(t_max, t_min, num_steps, device=batch.x.device) ** rho
    elif discretization == "edm":
        timesteps = (
            t_max ** (1 / rho) + step_indices / (num_steps - 1) * (t_min ** (1 / rho) - t_max ** (1 / rho))
        ) ** rho
    else:
        raise ValueError(f"Unknown discretization {discretization}. Choose 'power' or 'edm'.")

    batch = denoiser._update_batch(batch=batch, pos_0=pos_0, pos_t=pos_T)
    pos_t = pos_T
    T_t = T_T
    R_t = R_T

    # Precompute all constraint tensors once per batch (inference-mode safe)
    constraint_cache = physics_guide.build_cache(batch)

    @torch.no_grad()
    def _reverse_step(
        step_batch: Batch,
        t: torch.Tensor,
        R_cur: torch.Tensor,
        T_cur: torch.Tensor,
        R_ref: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        t_batch = t.repeat_interleave(sum(num_fragments))
        lig_pseudoforces, forces_idxs = denoiser._compute_forces(
            batch=step_batch,
            t=torch.tensor([t] * step_batch.num_graphs, device=pos_t.device),
        )
        force_per_fragment, torque_per_fragment, frag_mass, frag_inertia_t = denoiser._compute_fragment_dynamics(
            batch=step_batch,
            R_t=R_cur,
            T_t=T_cur,
            R0=R_ref,
            lig_forces=lig_pseudoforces,
            forces_idxs=forces_idxs,
        )
        fragment_updates = denoiser._predict_fragment_updates(
            force_per_fragment=force_per_fragment,
            torque_per_fragment=torque_per_fragment,
            frag_mass=frag_mass,
            frag_inertia_t=frag_inertia_t,
        )
        return denoiser._compute_scores({"R_t": R_cur, "T_t": T_cur}, fragment_updates, t_batch)

    all_losses: list[dict[str, torch.Tensor]] = []
    noise_scales = torch.linspace(noise_scale ** (1 / noise_decay), 0.0, num_steps, device=batch.x.device) ** (
        noise_decay
    )

    is_lig = torch.where(batch.frag_idx_map != -1)[0]
    all_pos = [pos_t[is_lig]]
    total_updates = len(timesteps) - 1  # 24 updates for 25 time points

    for i, t_scalar in tqdm(enumerate(timesteps[:-1])):
        dt = timesteps[i] - timesteps[i + 1]
        cur_noise_scale = noise_scales[i]
        t = torch.tensor(t_scalar, device=batch.x.device)
        t_batch = t.repeat_interleave(sum(num_fragments))

        true_scores = denoiser._compute_true_scores(
            T0=T_0,
            R0=R_0,
            Tt=T_t,
            Rt=R_t,
            t_batch=t_batch,
        )
        grad_T_t = true_scores["true_T_score"]
        grad_R_t = true_scores["true_R_score"]

        if not use_true_scores:
            pred_scores = _reverse_step(deepcopy(batch), t, R_cur=R_t, T_cur=T_t, R_ref=R_0)
            grad_T_p = pred_scores["pred_T_score"]
            grad_R_p = pred_scores["pred_R_score"]
        else:
            grad_T_p = grad_T_t
            grad_R_p = grad_R_t

        r3_scaling, so3_scaling = denoiser._get_scalings(t_batch)
        losses = denoiser.compute_losses(
            {
                "T_score_scaling": r3_scaling,
                "R_score_scaling": so3_scaling,
                "pred_T_score": grad_T_p,
                "pred_R_score": grad_R_p,
                "true_T_score": grad_T_t,
                "true_R_score": grad_R_t,
                "T_0": T_0,
                "T_0_hat": T_0,
                "R_0_hat": R_0,
                "R_0": R_0,
                "t_batch": t_batch,
            }
        )

        # Predictor: reverse SE(3) SDE/ODE step
        T_next, R_next = denoiser.diffuser.reverse(
            trans_t=T_t,
            R_t=R_t,
            trans_score=grad_T_p,
            rot_score=grad_R_p,
            noise_scale=cur_noise_scale,
            t=t,
            dt=dt,
        )
        pos_t = denoiser._apply_transformations(
            batch=batch,
            pos_0=pos_t,
            T0=T_t,
            R0=R_t,
            T_t=T_next,
            R_t=R_next,
        )
        T_t = T_next
        R_t = R_next

        # Arm C Corrector: explicit rigid-body physics refinement before dynamic edge update
        if physics_guide.cfg.mode == "in_sampling":
            pos_t, T_t, R_t = physics_guide.step_in_sampling(
                batch=batch,
                cache=constraint_cache,
                pos_t=pos_t,
                T_t=T_t,
                R_t=R_t,
                t_val=float(t.item()),
                step_idx=i,
                total_updates=total_updates,
                denoiser=denoiser,
                telemetry=telemetry,
            )

        batch = denoiser._update_batch(batch=batch, pos_0=pos_0, pos_t=pos_t)
        all_pos.append(pos_t[is_lig])
        all_losses.append(losses)

    # Arm B Corrector: post-hoc rigid-body physics refinement after all 24 reverse updates
    if physics_guide.cfg.mode == "posthoc":
        pos_t, T_t, R_t = physics_guide.step_posthoc(
            batch=batch,
            cache=constraint_cache,
            pos_t=pos_t,
            T_t=T_t,
            R_t=R_t,
            denoiser=denoiser,
            telemetry=telemetry,
        )
        batch["pos_t"] = pos_t
        all_pos[-1] = pos_t[is_lig]

    return batch, torch.stack(all_pos, dim=0), all_losses, telemetry.to_dict()
