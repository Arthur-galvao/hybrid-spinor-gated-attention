"""Fresh process synthetic backward/RSS, no optimizer or task data."""
import argparse,json,os,resource,time,torch
from torch.nn import functional as F
from lfm_h_parallel import build_model,build_serial,VARIANTS,base

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",choices=("spinor_lfm3_9to1",*VARIANTS),required=True)
    p.add_argument("--context",choices=(128,194),type=int,required=True)
    a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(401 if a.context==128 else 701)
    m=build_serial(a.name,260,250000,256) if a.name=="spinor_lfm3_9to1" else build_model(a.name)
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    torch.manual_seed(723);x=torch.randint(260,(8,a.context))
    t=time.perf_counter();z=m(x)
    if a.context==194: loss=F.cross_entropy(z[:,-1,[ord(c) for c in "RWTSO"]],torch.randint(5,(8,)))
    else: loss=F.cross_entropy(z.reshape(-1,260),torch.randint(260,(8*a.context,)))
    loss.backward();dt=time.perf_counter()-t
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    assert torch.isfinite(z).all() and torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print(json.dumps(dict(model=a.name,B=8,T=a.context,parameters=base.count_parameters(m),
        torch=str(torch.__version__),threads=1,affinity=sorted(os.sched_getaffinity(0)),
        rss_peak_before_mib=before,rss_peak_after_mib=after,one_fwd_bwd_seconds=dt,
        objective="restricted_action" if a.context==194 else "synthetic_full_vocab",
        finite_backward=True,note="Fresh process random tokens, no optimizer; shared host; not timing/VRAM claim.")))
if __name__=="__main__":main()
