"""Real official-checkpoint replay of Arm A on one prebuilt graph (CPU by default)."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import time

HERE=Path(__file__).resolve().parent
from runtime_paths import PROJECT_ROOT, SIGMADOCK_ROOT


def main():
    import numpy as np
    import torch
    from torch_geometric.data import Batch
    from sigmadock.data import SigmaDataset
    from sigmadock.datafronts import ExplicitPairsFront
    from sigmadock.diff.sampling import sampler
    from sigmadock.utils import load_from_scratch
    from guided_sampling import guided_sampler
    from physics_guidance import RigidBodyPhysicsCorrector, PhysicsGuidanceConfig
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--input-csv',type=Path,required=True,help='CSV with PDB,SDF columns; uses the first complex')
    p.add_argument('--checkpoint',type=Path,default=SIGMADOCK_ROOT/'checkpoints/sample_checkpoint_0.ckpt')
    p.add_argument('--output',type=Path,default=HERE/'checks/baseline_replay.json')
    opts=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    def reset():
        random.seed(47);np.random.seed(47);torch.manual_seed(47)
        if opts.device.startswith('cuda'):torch.cuda.manual_seed_all(47)
    reset()
    import csv
    with opts.input_csv.open() as f:
        raw=next(csv.DictReader(f))
    base=opts.input_csv.resolve().parent
    ligand=(base/raw['SDF']).resolve();protein=(base/raw['PDB']).resolve()
    row=dict(id=protein.parent.name,sdf=str(ligand),pdb=str(protein))
    dataset=SigmaDataset(datafront=ExplicitPairsFront([(row['sdf'],row['pdb'],None)]),
        pocket_com_noise=.25,pocket_distance_cutoff=5.,pocket_distance_noise=.5,
        prot_coordinate_distance_noise=.02,alignment_tries=0,fragmentation_strategy='canonical',
        sample_conformer=True,get_mol_info=True,pb_check=False,skip_bounds_check=True,force_retry=False)
    graph=dataset[0];assert graph is not None
    checkpoint=opts.checkpoint.resolve()
    model=load_from_scratch(checkpoint,load_ema=True,strict=True,
                            enforced_cfg={'cache_path':PROJECT_ROOT/'cache'})
    denoiser=model.ema_model.model.to(opts.device).eval()
    denoiser.diffuser._so3_diffuser.set_device(torch.device(opts.device))
    settings=dict(t_min=.002,rho=3.,num_steps=25,noise_scale=.5,noise_decay=2.,
                  solver='euler',discretization='edm',use_true_scores=False)
    def run(function,**extra):
        reset();batch=Batch.from_data_list([deepcopy(graph)]).to(opts.device)
        start=time.perf_counter()
        with torch.inference_mode():out=function(denoiser=denoiser,batch=batch,**settings,**extra)
        if opts.device.startswith('cuda'):torch.cuda.synchronize()
        state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state_all() if opts.device.startswith('cuda') else [])
        return out,state,time.perf_counter()-start
    original,a,ta=run(sampler)
    wrapped,b,tb=run(guided_sampler,physics_guide=RigidBodyPhysicsCorrector(PhysicsGuidanceConfig(mode='none')))
    for x,y in [(original[0].pos_t,wrapped[0].pos_t),(original[1],wrapped[1])]:
        torch.testing.assert_close(x,y,atol=0,rtol=0,equal_nan=True)
    for x,y in zip(original[2],wrapped[2]):
        assert x.keys()==y.keys()
        for key in x:torch.testing.assert_close(x[key],y[key],atol=0,rtol=0,equal_nan=True)
    assert a['python']==b['python']
    np.testing.assert_equal(a['numpy'],b['numpy'])
    assert torch.equal(a['torch'],b['torch'])
    assert all(torch.equal(x,y) for x,y in zip(a['cuda'],b['cuda']))
    report=dict(status='pass',sample=row['id'],device=opts.device,time_points=25,reverse_updates=24,
        exact_trajectory_and_final_coordinates=True,exact_diagnostic_losses=True,exact_rng_states=True,
        original_wall_s=ta,wrapped_wall_s=tb,note='Real original sampler vs guided_sampler none on the SAME prebuilt graph. Not an end-to-end DataLoader or GPU performance benchmark.')
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
