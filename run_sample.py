#!/usr/bin/env python3
"""Non-invasive SigmaDock sampling entrypoint in `SigmaDockPhysics/`.

Features over upstream `scripts/sample.py` (without modifying `sigmadock/`):
1. Saves actual runtime FR3D fragmentation metadata (`frag_metadata`) per molecule:
   `frag_idx_map`, `heavy_mask`, `atom_to_frag`, `cut_bonds`, `chiral_centers`.
2. Supports 3-arm physics ablation via `physics_guidance.mode`:
   - `none`        (Arm A): delegates directly to upstream `sigmadock.diff.sampling.sampler`.
   - `posthoc`     (Arm B): runs 24 reverse updates untouched, then rigid-body physics refinement.
   - `in_sampling` (Arm C): staged Newton-Euler rigid-body physics refinement inside the loop.
3. Saves per-batch and aggregated budget telemetry (`physics_telemetry.json` and in `predictions.pt`).
4. Sets `inference_mode=(physics_guide is None)` on Lightning Trainer while keeping internal
   `torch.inference_mode(False)` guards inside `RigidBodyPhysicsCorrector`.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Callable

# Ensure this project is importable regardless of launch CWD
MAIN_DIR = Path(__file__).resolve().parent
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from runtime_paths import PROJECT_ROOT

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.utilities import rank_zero_only
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader as GeometricDataLoader

from sigmadock.chem.postprocessor import compute_gnina_score
from sigmadock.chem.statistics import compact_posebusting
from sigmadock.core.data import SampleCycleWrapper
from sigmadock.data import SigmaDataset
from sigmadock.datafronts import MetaFront
from sigmadock.diff.denoiser import SigmaDockDenoiser
from sigmadock.oracle import HPARAMS
from sigmadock.sampling_setup import (
    build_sampling_datafront,
    experiment_name_is_set,
    prepare_sampling_cfg,
    resolve_sampling_data_dir,
    sampling_results_exp_name,
)
from sigmadock.trainer import SigmaLightningModule
from sigmadock.utils import load_from_scratch

from frag_metadata import extract_batch_frag_metadata
from guided_sampling import guided_sampler
from physics_guidance import PhysicsGuidanceConfig, RigidBodyPhysicsCorrector




def _load_pdbs_from_txt(txt_path: Path) -> list[str]:
    with open(txt_path) as f:
        return [line.strip() for line in f if line.strip()]


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


class SamplingDataModule(pl.LightningDataModule):
    def __init__(self, predict_dataset: SigmaDataset, batch_size: int, num_workers: int) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.predict_dataset = predict_dataset

    def setup(self, stage: str) -> None:
        pass

    def predict_dataloader(self) -> GeometricDataLoader:
        return GeometricDataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            worker_init_fn=_worker_init_fn,
        )


class PhysicsSamplingModule(pl.LightningModule):
    def __init__(
        self,
        denoiser: SigmaDockDenoiser,
        sampler_fn: Callable,
        seeds: list[int],
        cfg: DictConfig,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.sampler = sampler_fn
        self.seeds = seeds
        self.cfg = cfg

        if self.get_out_dir().exists():
            raise FileExistsError(f"Output directory {self.get_out_dir()} already exists, refusing to overwrite.")

    def configure_optimizers(self) -> None:
        return None

    def on_predict_start(self) -> None:
        self.results: dict[str, list[dict[str, Any]]] = {}
        self.batch_telemetries: list[dict[str, Any]] = []
        print(f"Setting SO(3) RMS scaling to device {self.device}.")
        self.denoiser.diffuser._so3_diffuser.set_device(self.device)

    @torch.no_grad()
    def predict_step(self, batch: Batch, batch_idx: int) -> dict[str, Any]:
        _, pos, _, telemetry = self.sampler(batch=batch)
        self.batch_telemetries.append({"batch_idx": int(batch_idx), **telemetry})

        # Extract actual runtime FR3D metadata before slicing
        frag_meta_by_mol = extract_batch_frag_metadata(batch)

        is_lig = (batch.frag_idx_map != -1) & (batch.node_entity <= 1)
        is_lig_pos = (batch.node_entity <= 1)[batch.frag_idx_map != -1]
        per_lig_pocket_com = batch.pocket_com.repeat_interleave(torch.bincount(batch.batch[is_lig]), dim=0)

        batch_idx_nodes = batch.batch[is_lig]
        x0_all = batch.pos_0[is_lig] * HPARAMS.general.dimensional_scale + per_lig_pocket_com
        x0_hat_all = pos[-1][is_lig_pos] * HPARAMS.general.dimensional_scale + per_lig_pocket_com
        traj_all = torch.stack([p[is_lig_pos] for p in pos])
        com_all = batch.pocket_com

        mol_ids_all = batch.mol_info["mol_id"]
        lig_ref_all = batch.mol_info["original"]
        prot_ref_all = batch.mol_info["pocket"]
        ligand_path_all = batch.mol_info["ligand_path"]
        pdb_path_all = batch.mol_info["pdb_path"]
        seeds_all = batch.seed
        ref_for_pocket_all = batch.mol_info.get("reference")
        pdb_lig_codes: list[str] = ["_".join(Path(p).stem.split("_")[:2]) for p in pdb_path_all]

        out = {
            "com": com_all.cpu(),
            "batch_idx": batch_idx_nodes.cpu(),
            "x0": x0_all.cpu(),
            "x0_hat": x0_hat_all.cpu(),
            "trajectory": traj_all.cpu(),
            "lig_ref": lig_ref_all,
            "prot_ref": prot_ref_all,
            "mol_id": (mol_ids_all.cpu() if torch.is_tensor(mol_ids_all) else mol_ids_all),
            "ligand_path": (ligand_path_all.cpu() if torch.is_tensor(ligand_path_all) else ligand_path_all),
            "pdb_path": (pdb_path_all.cpu() if torch.is_tensor(pdb_path_all) else pdb_path_all),
            "seed": (seeds_all.cpu() if torch.is_tensor(seeds_all) else seeds_all),
            "pdb_lig_codes": pdb_lig_codes,
            "physics_telemetry": telemetry,
        }

        try:
            num_mols = com_all.shape[0]
        except Exception:
            num_mols = len(mol_ids_all) if (not torch.is_tensor(mol_ids_all)) else int(mol_ids_all.numel())

        unique_mols = torch.unique(batch_idx_nodes, sorted=True)

        def _get_mol_id(i: int) -> Any:
            if torch.is_tensor(mol_ids_all):
                if mol_ids_all.ndim == 0:
                    return mol_ids_all.item()
                return mol_ids_all[i].item() if mol_ids_all[i].numel() == 1 else mol_ids_all[i]
            try:
                return mol_ids_all[i]
            except Exception:
                return mol_ids_all

        def _get_seed(i: int) -> int:
            if torch.is_tensor(seeds_all):
                if seeds_all.ndim == 0:
                    return int(seeds_all.item())
                if seeds_all.numel() == num_mols:
                    return int(seeds_all[i].item())
                return int(seeds_all.item())
            try:
                return seeds_all[i]
            except Exception:
                return seeds_all

        for mi_t in unique_mols:
            mi = int(mi_t.item())
            mask = batch_idx_nodes == mi
            node_idxs = torch.nonzero(mask, as_tuple=True)[0]

            if node_idxs.numel() > 0:
                x0_i = x0_all[node_idxs]
                x0_hat_i = x0_hat_all[node_idxs]
                traj_i = traj_all[:, node_idxs, :]
            else:
                x0_i = torch.empty((0, x0_all.shape[-1]), device=x0_all.device)
                x0_hat_i = torch.empty((0, x0_hat_all.shape[-1]), device=x0_hat_all.device)
                T = traj_all.shape[0] if (traj_all is not None and traj_all.ndim >= 3) else 0
                traj_i = torch.empty((T, 0, 3), device=x0_all.device)

            com_i = com_all[mi]
            mol_id_i = _get_mol_id(mi)
            seed_i = _get_seed(mi)
            lig_ref_i = lig_ref_all[mi] if hasattr(lig_ref_all, "__getitem__") else lig_ref_all
            prot_ref_i = prot_ref_all[mi] if hasattr(prot_ref_all, "__getitem__") else prot_ref_all
            ligand_path_i = ligand_path_all[mi] if hasattr(ligand_path_all, "__getitem__") else ligand_path_all
            pdb_path_i = pdb_path_all[mi] if hasattr(pdb_path_all, "__getitem__") else pdb_path_all
            pdb_lig_code_i = pdb_lig_codes[mi] if hasattr(pdb_lig_codes, "__getitem__") else pdb_lig_codes
            lig_stem = Path(str(ligand_path_i)).stem
            results_key = f"{pdb_lig_code_i}::{lig_stem}"

            if torch.is_tensor(mol_id_i) and mol_id_i.numel() == 1:
                with contextlib.suppress(Exception):
                    mol_id_i = mol_id_i.item()
            if torch.is_tensor(seed_i) and getattr(seed_i, "numel", lambda: 1)() == 1:
                seed_i = int(seed_i.item())

            crossdocking_i = False
            if ref_for_pocket_all is not None:
                try:
                    ref_p = ref_for_pocket_all[mi] if hasattr(ref_for_pocket_all, "__getitem__") else ref_for_pocket_all
                    crossdocking_i = ref_p is not None
                except (TypeError, IndexError, KeyError):
                    crossdocking_i = False

            per_mol_out = {
                "seed": seed_i,
                "com": com_i.detach().cpu() if torch.is_tensor(com_i) else com_i,
                "x0": x0_i.detach().cpu(),
                "x0_hat": x0_hat_i.detach().cpu(),
                "trajectory": traj_i.detach().cpu() if torch.is_tensor(traj_i) else torch.as_tensor(traj_i),
                "lig_ref": lig_ref_i,
                "prot_ref": prot_ref_i,
                "ligand_path": ligand_path_i,
                "pdb_path": pdb_path_i,
                "mol_id": mol_id_i,
                "crossdocking": crossdocking_i,
                # Real runtime FR3D fragmentation metadata & batch budget telemetry
                "frag_metadata": frag_meta_by_mol.get(mi, {}),
                "physics_telemetry": telemetry,
            }
            self.results.setdefault(results_key, []).append(per_mol_out)

        return out

    def _gather_python_objects(self, local_obj: Any) -> list:
        if not (dist.is_available() and dist.is_initialized()):
            return [local_obj]
        world_size = dist.get_world_size()
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_obj)
        return gathered

    def on_predict_epoch_end(self, outputs: Any = None) -> None:
        gathered_res = self._gather_python_objects(self.results)
        gathered_tel = self._gather_python_objects(self.batch_telemetries)

        global_results: dict[str, list[dict[str, Any]]] = {}
        for rank_dict in gathered_res:
            if not rank_dict:
                continue
            for key, lst in rank_dict.items():
                global_results.setdefault(key, []).extend(lst)

        all_telemetries: list[dict[str, Any]] = []
        for rank_tel in gathered_tel:
            if rank_tel:
                all_telemetries.extend(rank_tel)

        is_rank0 = True
        if dist.is_available() and dist.is_initialized():
            is_rank0 = dist.get_rank() == 0
        if not is_rank0:
            return
        self.save_results(global_results, all_telemetries)

    def get_out_dir(self) -> Path:
        exp_name = sampling_results_exp_name(self.cfg)
        global_seed = int(self.cfg.seed)
        model_id = (
            str(self.cfg.model.model_id) if self.cfg.model.model_id is not None else Path(self.cfg.model.ckpt_dir).stem
        )
        pg_mode = str(OmegaConf.select(self.cfg, "physics_guidance.mode", default="none"))
        root = PROJECT_ROOT if self.cfg.output_dir is None else Path(self.cfg.output_dir)
        return root / "results" / exp_name / f"{model_id}_{pg_mode}" / f"seed_{global_seed}"

    @staticmethod
    def _aggregate_telemetry(batch_telemetries: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch_telemetries:
            return {"num_batches": 0}
        return {
            "mode": batch_telemetries[0].get("mode", "none"),
            "num_batches": len(batch_telemetries),
            "total_grad_evals": sum(int(t.get("num_grad_evals", 0)) for t in batch_telemetries),
            "mean_grad_evals_per_batch": float(np.mean([t.get("num_grad_evals", 0) for t in batch_telemetries])),
            "total_corrector_calls": sum(int(t.get("num_corrector_calls", 0)) for t in batch_telemetries),
            "mean_cum_trans_correction_A": float(np.mean([t.get("cum_trans_correction_A", 0.0) for t in batch_telemetries])),
            "mean_cum_rot_correction_deg": float(np.mean([t.get("cum_rot_correction_deg", 0.0) for t in batch_telemetries])),
            "total_physics_wall_time_sec": float(sum(t.get("wall_time_sec", 0.0) for t in batch_telemetries)),
            "per_batch": batch_telemetries,
        }

    @rank_zero_only
    def save_results(self, results: dict, batch_telemetries: list[dict[str, Any]]) -> None:
        out_dir = self.get_out_dir()
        if out_dir.exists():
            for suffix in range(1, 1000):
                candidate = out_dir.parent / f"seed_{int(self.cfg.seed)}_{suffix}"
                if not candidate.exists():
                    out_dir = candidate
                    break
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path = out_dir / "predictions.pt"
        agg_telemetry = self._aggregate_telemetry(batch_telemetries)
        meta = {
            "saved_at_utc": ".".join((datetime.utcnow().isoformat() + "Z").split(".")[:-1]),
            "torch_version": torch.__version__,
            "python_version": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            "world_size": dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1,
            "rank": dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0,
            "physics_telemetry": agg_telemetry,
        }

        tmp_path = out_path.with_suffix(".pt.tmp")
        try:
            torch.save({"results": results, "meta": meta}, tmp_path, _use_new_zipfile_serialization=True)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                with contextlib.suppress(Exception):
                    tmp_path.unlink()

        OmegaConf.save(config=self.cfg, f=str(out_path.with_suffix(".yaml")))
        with open(out_dir / "physics_telemetry.json", "w", encoding="utf-8") as f:
            json.dump(agg_telemetry, f, indent=2)

        if self.cfg.postprocessing.scoring is not None:
            assert self.cfg.postprocessing.scoring in ["vinardo", "vina"]
            try:
                scores, failed = compute_gnina_score(
                    out_path, scoring=self.cfg.postprocessing.scoring, preprocess=False, no_gpu=True, device=None
                )
                torch.save(
                    {"scores": scores, "failed": failed, "score_config": self.cfg.postprocessing},
                    out_path.parent / "rescoring.pt",
                )
            except Exception as e:
                print(f"Failed to compute gnina scores: {e}. Continuing...")

        if self.cfg.postprocessing.bust_config is not None:
            assert self.cfg.postprocessing.bust_config in ["redock", "redock-fast"]
            all_rmsds, all_pb_checks, all_pb_dicts = compact_posebusting(
                results, config=self.cfg.postprocessing.bust_config
            )
            torch.save(
                {"rmsds": all_rmsds, "pb_checks": all_pb_checks, "pb_dicts": all_pb_dicts},
                out_path.parent / "posebusters.pt",
            )


@hydra.main(version_base=None, config_path="conf", config_name="sampling_physics")
def sample(global_cfg: DictConfig) -> None:
    cfg = prepare_sampling_cfg(global_cfg)
    torch.set_float32_matmul_precision(cfg.hardware.cuda_precision)

    SEED = int(cfg.seed)
    pl.seed_everything(SEED, workers=True)
    generator = torch.Generator().manual_seed(SEED)
    seeds = torch.randint(0, 1000000, (int(cfg.num_seeds),), generator=generator).tolist()
    num_seeds = len(seeds)

    CKPT_DIR = Path(cfg.model.ckpt_dir)
    if cfg.model.ckpt_dir is None or str(cfg.model.ckpt_dir).strip() == "":
        raise ValueError("Checkpoint path (model.ckpt_dir) must be specified.")

    DATA_DIR = resolve_sampling_data_dir(cfg)
    if not DATA_DIR.exists():
        raise ValueError(f"Data directory does not exist: {DATA_DIR}")

    datafront = build_sampling_datafront(cfg, DATA_DIR)
    if (
        cfg.data.blacklist
        and experiment_name_is_set(cfg.experiments.get("name"))
        and str(cfg.experiments.name).lower() == "posebusters"
        and isinstance(datafront, MetaFront)
    ):
        selected_ids = _load_pdbs_from_txt(Path(cfg.data.blacklist))
        datafront.prune_pairs_with_ids(selected_ids)

    dataset = SigmaDataset(
        datafront=datafront,
        pocket_com_noise=cfg.graph.pocket_com_noise,
        pocket_distance_cutoff=cfg.graph.pocket_distance_cutoff,
        pocket_distance_noise=cfg.graph.pocket_distance_noise,
        prot_coordinate_distance_noise=cfg.graph.pocket_coordinate_jitter,
        use_esm_embeddings=cfg.graph.use_esm_embeddings,
        ignore_triangulation=cfg.graph.ignore_triangulation,
        lig_coordinate_distance_noise=0.0,
        alignment_tries=cfg.graph.alignment_tries,
        fragmentation_strategy=cfg.graph.fragmentation_strategy,
        ignore_conjugated_torsions=cfg.graph.ignore_conjugated_torsion,
        pb_check=False,
        get_mol_info=True,
        seed=SEED,
        random_rotation=cfg.graph.random_rotation,
        sample_conformer=cfg.graph.sample_conformer,
        skip_bounds_check=True,
        force_retry=True,
    )

    recycle_dataset = SampleCycleWrapper(base_dataset=dataset, num_samples=num_seeds) if num_seeds > 1 else dataset
    effective_batch_size = int(cfg.data.batch_size) * num_seeds
    datamodule = SamplingDataModule(
        predict_dataset=recycle_dataset,
        num_workers=int(cfg.data.num_workers),
        batch_size=effective_batch_size,
    )
    datamodule.setup("predict")

    model: SigmaLightningModule = load_from_scratch(
        CKPT_DIR,
        load_ema=cfg.model.use_ema,
        enforced_cfg={"cache_path": PROJECT_ROOT / cfg.model.cached_s03_dir}
        if cfg.model.cached_s03_dir is not None
        else None,
        strict=True,
    )
    lightning_model = model.ema_model if cfg.model.use_ema else model
    denoiser: SigmaDockDenoiser = lightning_model.model
    denoiser.eval()

    # Build physics corrector plugin only when mode != "none"
    pg_raw = OmegaConf.to_container(cfg.get("physics_guidance"), resolve=True) if "physics_guidance" in cfg else None
    pg_cfg = PhysicsGuidanceConfig.from_mapping(pg_raw)
    physics_guide = RigidBodyPhysicsCorrector(pg_cfg) if pg_cfg.mode != "none" else None
    print(f"[PhysicsGuidance] mode={pg_cfg.mode}, num_steps={cfg.diffusion.num_steps}, discretization={cfg.diffusion.discretization}, t_min={cfg.diffusion.t_min}, noise_scale={cfg.diffusion.noise_scale}")

    sampler_fn: Callable = partial(
        guided_sampler,
        denoiser=denoiser,
        t_min=cfg.diffusion.t_min,
        rho=cfg.diffusion.rho,
        num_steps=cfg.diffusion.num_steps,
        noise_scale=cfg.diffusion.noise_scale,
        noise_decay=cfg.diffusion.noise_decay,
        solver=cfg.diffusion.solver,
        discretization=cfg.diffusion.discretization,
        use_true_scores=cfg.diffusion.use_true_scores,
        verbose=cfg.diffusion.verbose,
        physics_guide=physics_guide,
    )

    sampling_module = PhysicsSamplingModule(
        denoiser=denoiser,
        sampler_fn=sampler_fn,
        seeds=seeds,
        cfg=cfg,
    )

    trainer = pl.Trainer(
        accelerator=cfg.hardware.accelerator,
        strategy=cfg.hardware.strategy,
        devices=cfg.hardware.devices,
        benchmark=True,
        # Keep inference_mode=True for Arm A parity; disable when autograd physics guidance is active
        inference_mode=(physics_guide is None),
        deterministic="warn",
        logger=False,
        enable_checkpointing=False,
        max_epochs=1,
    )
    trainer.predict(sampling_module, datamodule=datamodule)


if __name__ == "__main__":
    sample()
