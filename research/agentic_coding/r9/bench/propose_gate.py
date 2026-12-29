"""Dry candidate/task metadata, for independent reviewer only. No training.
Run only after candidate implementation code itself has been source-reviewed.
Does not write an approved marker.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from screen_architecture import *

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True);p.add_argument("--task",required=True,choices=TASKS)
    p.add_argument("--module",type=Path);p.add_argument("--candidate-test",type=Path);p.add_argument("--dependency",type=Path,action="append",default=[])
    p.add_argument("--real-data",type=Path);p.add_argument("--classical-marker",type=Path);p.add_argument("--r8-neural-marker",type=Path)
    p.add_argument("--workflow-data",type=Path);p.add_argument("--code-data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    seed=TASKS[a.task]["seed"];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    s=canonical_sources();c=candidate_hashes(a);_,h,dry=prepare_task(a)
    m=build_candidate(a);n=sum(q.numel() for q in m.parameters() if q.requires_grad);initial=initialization_digest(m)
    if abs(n/TARGET-1)>.01:raise ValueError("parameter budget")
    payload=dict(approved=False,scope="R9 one-seed matched architecture screen only",name=a.name,task=a.task,target=TARGET,
                 sources=s,candidate=c,data_hashes=h,sampler=dry,params=n,initialization_digest=initial)
    json_write(a.out,payload);print(a.name,a.task,n,initial)
