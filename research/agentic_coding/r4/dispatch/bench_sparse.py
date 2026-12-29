"""AB/BA paired CPU diagnostic; not a GPU or total model benchmark."""
import copy,json,statistics,time,random,torch
from pathlib import Path
from sparse_experts import Experts,restore_sparse,theoretical_expert_matmul_flops

def run():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 rows=[]
 for d,h,b,t in ((80,61,8,128),(112,88,8,128),(160,125,8,128),(160,125,4,512)):
  torch.manual_seed(81+d+t);a=Experts(d,4,h);s=copy.deepcopy(a);restore_sparse(s)
  x=torch.randn(b,t,d);grad=torch.randn_like(x)
  def step(model):
   model.zero_grad(set_to_none=True)
   xx=x.detach().requires_grad_(True)
   start=time.perf_counter()
   y=model(xx);(y*grad).sum().backward()
   return time.perf_counter()-start
  for _ in range(3):step(a);step(s)
  paired=[]
  for i in range(12):
   if i%2: v=step(s);u=step(a)
   else:u=step(a);v=step(s)
   paired.append([u,v])
  rows.append({'shape':[b,t,d,h],'expert_only_flops':theoretical_expert_matmul_flops(b*t,d,h),
               'dense_seconds':statistics.median(p[0] for p in paired),'sparse_seconds':statistics.median(p[1] for p in paired),
               'paired_speedup_median':statistics.median(p[0]/p[1] for p in paired),'paired_speedup_min':min(p[0]/p[1] for p in paired),'paired_speedup_max':max(p[0]/p[1] for p in paired),'pairs':paired})
 return {'torch':str(torch.__version__),'threads':1,'workload':'Expert FFN only forward/backward, weights and x identical, CPU shared with ongoing experiments, AB/BA alternating, 3 warmups per arm then 12 pairs, no GPU/whole model claim','rows':rows}
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();a.output.write_text(json.dumps(run(),indent=2)+'\n')
