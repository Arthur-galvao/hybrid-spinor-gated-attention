"""Synthetic whole-model CPU forward/backward AB/BA diagnostic; shared host."""
import argparse,copy,json,statistics,time,torch
from pathlib import Path
from sparse_experts import build_model,restore_sparse,count_parameters

def bench():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 results=[]
 for name in ('transformer','spinor','spinor_gated'):
  for target in (250000,500000,1000000):
   torch.manual_seed(118);a=build_model(name,260,target_params=target,max_seq_len=128)
   s=copy.deepcopy(a);n=restore_sparse(s)
   x=torch.randint(260,(2,128));labels=torch.randint(260,(2,128))
   def step(m):
    m.zero_grad(set_to_none=True);start=time.perf_counter()
    loss=torch.nn.functional.cross_entropy(m(x).flatten(0,1),labels.flatten())
    loss.backward()
    return time.perf_counter()-start
   for _ in range(2):step(a);step(s)
   pairs=[]
   for i in range(6):
    if i%2:v=step(s);u=step(a)
    else:u=step(a);v=step(s)
    pairs.append([u,v])
   r=[u/v for u,v in pairs]
   results.append({'variant':name,'target':target,'params':count_parameters(a),'changed_modules':n,
     'shape':[2,128],'dense_seconds_median':statistics.median(u for u,v in pairs),'sparse_seconds_median':statistics.median(v for u,v in pairs),
     'paired_speedup_median':statistics.median(r),'min':min(r),'max':max(r),'pairs_seconds':pairs})
 return {'torch':str(torch.__version__),'threads':1,'description':'Synthetic entire model one forward/backward; no optimizer, CPU shared host, AB/BA six pairs two warmups. Not model training quality or GPU/VRAM speed.','results':results}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();a.output.write_text(json.dumps(bench(),indent=2)+'\n')
