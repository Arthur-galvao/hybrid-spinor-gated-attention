"""Synthetic optimizer timing/peak RSS only; no public corpus touched."""
import argparse,json,math,resource,statistics,time,sys
from pathlib import Path
import torch
import torch.nn.functional as F
BASE=Path(__file__).resolve().parents[2];sys.path.insert(0,str(BASE/'r9/arch'))
from paper_sphere_scaled import NAMES,build_model
from mp2s_variable import MP2S

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=NAMES,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=24);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 torch.manual_seed(913);m=build_model(a.arm,913);opt=MP2S(m);g=torch.Generator().manual_seed(1300);rows=[]
 for i in range(1,a.steps+1):
  x=torch.randint(0,128,(8,64),generator=g);y=torch.roll(x,-1,1)
  d=3 if a.arm in NAMES[:2] else (2,3,4)[(i-1)%3];start=time.perf_counter();m.train();opt.zero_grad();opt.begin();loss=F.cross_entropy(m(x,d).flatten(0,1),y.flatten());loss.backward()
  n=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);s=float((1/(n+1e-6)).clamp(max=1));before=time.perf_counter();opt.step(8*16,8*64,s,.003,depth=d);end=time.perf_counter()
  rows.append(dict(step=i,depth=d,refresh=(i-1)%4==0,forward_backward_clip_s=before-start,optimizer_s=end-before,total_s=end-start));print(json.dumps(rows[-1]),flush=True)
 ref=[r['total_s'] for r in rows if r['refresh'] and r['step']!=1];non=[r['total_s'] for r in rows if not r['refresh']];med_ref=statistics.median(ref);med_non=statistics.median(non)
 res=dict(arm=a.arm,scope='synthetic random bytes only; 8x64, fixed3 or balanced depth2/3/4, no corpus fit',torch=str(torch.__version__),refresh_median_s=med_ref,nonrefresh_median_s=med_non,weighted_step_median_proxy_s=(med_ref+3*med_non)/4,forecast_1200_s=1200*(med_ref+3*med_non)/4,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,analytic_bytes=opt.analytic_bytes(),selected_weights=list(opt.weights),excluded=list(opt.excluded),counts=opt.total_counts,rows=rows)
 a.out.write_text(json.dumps(res,indent=2));print(json.dumps({k:v for k,v in res.items() if k not in ('counts','rows','selected_weights','excluded')},indent=2))
if __name__=='__main__':main()
