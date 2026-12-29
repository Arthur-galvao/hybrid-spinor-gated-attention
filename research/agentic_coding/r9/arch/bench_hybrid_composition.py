"""Descriptive random-token CPU probe; no task data, optimizer, or fitting."""
import json,os,statistics,time,torch
from torch.nn import functional as F
from hybrid_composition import *
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for name in ("spinor",*VARIANTS):
        torch.manual_seed(701)
        m=base.build_model("spinor",260,250000,256) if name=="spinor" else build_model(name)
        for L in (64,194):
            torch.manual_seed(723);x=torch.randint(260,(2,L));labels=torch.randint(5,(2,))
            fw=[];bw=[]
            for i in range(4):
                with torch.no_grad():t=time.perf_counter();z=m(x);elapsed=(time.perf_counter()-t)*1000
                if i:fw.append(elapsed)
                m.zero_grad(set_to_none=True);t=time.perf_counter()
                F.cross_entropy(m(x)[:,-1,[ord(c) for c in "RWTSO"]],labels).backward()
                elapsed=(time.perf_counter()-t)*1000
                if i:bw.append(elapsed)
            rows.append(dict(model=name,B=2,T=L,params=base.count_parameters(m),
                             forward_ms=statistics.median(fw),fwd_bwd_ms=statistics.median(bw),
                             forward_samples=fw,fwd_bwd_samples=bw))
    print(json.dumps(dict(schema="r9_composition_cpu_synthetic_probe_v1",torch=str(torch.__version__),threads=1,
                          affinity=sorted(os.sched_getaffinity(0)),warmup=1,repeats=3,records=rows,
                          note="Random tokens; no optimizer, shared-host descriptive only, not efficiency claim."),indent=2))
if __name__=="__main__":main()
