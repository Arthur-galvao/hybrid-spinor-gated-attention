"""Synthetic CPU descriptive probe; no task data, no optimizer or model fitting."""
import json,os,platform,statistics,time
from pathlib import Path
import torch
from torch.nn import functional as F
from spinor_geometry import build_model,VARIANTS,r1

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for name in ("spinor",*VARIANTS):
        torch.manual_seed(701)
        m=r1.build_model("spinor",260,250000,256) if name=="spinor" else build_model(name)
        for L in (64,194):
            torch.manual_seed(723);x=torch.randint(260,(2,L));labels=torch.randint(5,(2,))
            fwd=[];fwb=[]
            for j in range(7):
                with torch.no_grad():
                    t=time.perf_counter();out=m(x);elapsed=(time.perf_counter()-t)*1000
                if j>=2:fwd.append(elapsed)
                m.zero_grad(set_to_none=True);t=time.perf_counter()
                z=m(x)[:,-1,[ord(c) for c in "RWTSO"]]
                F.cross_entropy(z,labels).backward()
                elapsed=(time.perf_counter()-t)*1000
                if j>=2:fwb.append(elapsed)
            rows.append(dict(model=name,B=2,T=L,params=r1.count_parameters(m),forward_ms=statistics.median(fwd),
                             forward_backward_ms=statistics.median(fwb),forward_samples=fwd,fwd_bwd_samples=fwb))
    report=dict(schema="r9_geometry_cpu_synthetic_probe_v1",torch=str(torch.__version__),threads=1,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                warmup=2,repeats=5,device="CPU",records=rows,note="Random tokens only; no optimizer, not task training, shared-host descriptive and no throughput/memory inference.")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
