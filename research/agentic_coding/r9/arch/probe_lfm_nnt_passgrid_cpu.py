"""Fresh-process random tensor forward/backward CPU feasibility, no optimizer/fit."""
import argparse,json,os,resource,subprocess,sys,time
from pathlib import Path
VARIANTS=tuple(f'nnt_passgrid_{top}_{r}to1' for top in ('single','multi') for r in (3,6,9))

def single(name,T):
 import torch
 from lfm_nnt_passgrid import build_model
 torch.set_num_threads(1);torch.manual_seed(401);m=build_model(name,260,250000,T);x=torch.randint(0,260,(8,T))
 dt=[]
 for _ in range(2):
  m.zero_grad(set_to_none=True);t=time.monotonic();z=m(x);z.square().mean().backward();dt.append(time.monotonic()-t)
  assert z.isfinite().all() and all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
 return {'name':name,'params':m.config['parameters'],'d_model':m.config['d_model'],'lfm_hidden_dim':m.config['d_exp'],'batch':8,'context':T,'warmup_seconds':dt[0],'measured_forward_backward_seconds':dt[1],'process_peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'finite':True,'affinity':sorted(os.sched_getaffinity(0)),'threads':1,'torch':torch.__version__}

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--name',choices=VARIANTS);ap.add_argument('--context',type=int,choices=(128,194));a=ap.parse_args()
 if a.name and a.context:print(json.dumps(single(a.name,a.context)))
 elif a.name or a.context:raise ValueError('both name and context required')
 else:
  rows=[]
  for name in VARIANTS:
   for t in (128,194):
    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--name',name,'--context',str(t)],capture_output=True,text=True,check=True,timeout=180)
    rows.append(json.loads(p.stdout));print(name,t,'done',file=sys.stderr,flush=True)
  print(json.dumps({'rows':rows,'note':'Fresh processes; one warm-up and one measured random tensor fwd+bwd at fixed shapes, no optimizer step/corpus/train/eval, RSS descriptive and actual training memory/time may differ.'},indent=2))
