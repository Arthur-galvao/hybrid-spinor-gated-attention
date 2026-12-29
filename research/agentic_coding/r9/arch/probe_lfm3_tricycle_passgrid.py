"""Random word-token context64 full batch feasibility only; no fit."""
import argparse,json,os,resource,subprocess,sys,time
from pathlib import Path
VARIANTS=('nnt_tricycle_single_3to1','nnt_tricycle_multi_3to1')
HEADROOM=2048;ADMISSION=3584

def available():
 for l in Path('/proc/meminfo').read_text().splitlines():
  if l.startswith('MemAvailable:'):return int(l.split()[1])/1024
 raise RuntimeError('memory telemetry unavailable')

def single(name):
 import torch
 from lfm3_tricycle_passgrid import build_model,budget_probe
 torch.set_num_threads(1);torch.manual_seed(401);m=build_model(name,260,250000,64);x=torch.randint(0,260,(8,64));dt=[]
 for _ in range(2):
  m.zero_grad(set_to_none=True);t=time.monotonic();z=m(x);z.square().mean().backward();dt.append(time.monotonic()-t);assert z.isfinite().all() and all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
 return {'name':name,'params':m.config['parameters'],'batch':8,'context':64,'warmup_seconds':dt[0],'measured_forward_backward_seconds':dt[1],'process_peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'finite':True,'affinity':sorted(os.sched_getaffinity(0)),'threads':1,'torch':torch.__version__,'budget_meta_only':budget_probe()}
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--name',choices=VARIANTS);a=ap.parse_args()
 if a.name:print(json.dumps(single(a.name)))
 else:
  rows=[];stopped=None
  for name in VARIANTS:
   before=available()
   if before<ADMISSION:stopped={'reason':'admission_headroom','available_mib':before,'name':name};break
   p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--name',name],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);start=time.monotonic();low=before
   while p.poll() is None:
    free=available();low=min(low,free)
    if free<HEADROOM or time.monotonic()-start>180:p.kill();p.communicate();stopped={'reason':'headroom_or_timeout','available_mib':free,'name':name};break
    time.sleep(.25)
   if stopped:break
   out,err=p.communicate()
   if p.returncode:stopped={'reason':'child_failed','returncode':p.returncode,'name':name};break
   r=json.loads(out);r.update(memory_available_before_mib=before,min_observed_available_mib=low);rows.append(r)
  print(json.dumps({'rows':rows,'stopped':stopped,'headroom_mib':HEADROOM,'admission_mib':ADMISSION,'note':'Fresh process CPU random token fwd/back B8×64, one warmup and one timed pass, no data/optimizer/fit. Shared CPU descriptive only.'},indent=2))
