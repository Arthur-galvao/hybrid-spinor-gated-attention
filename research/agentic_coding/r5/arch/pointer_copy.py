"""Experimental causal pointer-generator for byte LM argument copying.

A known pointer/copy mechanism, not a novel architecture claim. The baseline
core is unchanged; the extra q/k and mixture gate are paid for in parameter
budget. Only prefix bytes (0..255) can be copied, specials generated normally.
Reference O(B*T*T) implementation, not a streaming/fused kernel.
"""
from pathlib import Path
import sys,math
import torch
from torch import nn
from torch.nn import functional as F

FAMILY=Path(__file__).resolve().parents[1]
R1=FAMILY.parent/('r1' if (FAMILY.parent/'r1').is_dir() else 'spinor-r1')
sys.path.insert(0,str(R1/'arch'))
from models import build_model as build_base,count_parameters

class CausalCopy(nn.Module):
 def __init__(self,d,vocab=260,rank=8,mode='copy'):
  super().__init__()
  if vocab!=260 or rank<1 or mode not in ('copy','scrambled'): raise ValueError('byte copy prototype only')
  self.vocab=vocab;self.rank=rank;self.mode=mode
  self.q=nn.Linear(d,rank,bias=False);self.k=nn.Linear(d,rank,bias=False)
  self.gate=nn.Linear(d,1)
  # Low copy probability at initialization, not exact vanilla LM.
  nn.init.constant_(self.gate.bias,-3.)
 def forward(self,h,tokens,lm_logits):
  if h.shape[:2]!=tokens.shape or lm_logits.shape!=(*tokens.shape,self.vocab):raise ValueError('shape')
  # FP32 normalized mixture; projection autocast may be lower precision.
  q,k=self.q(h).float(),self.k(h).float()
  gate=self.gate(h).float()
  with torch.autocast(device_type=h.device.type,enabled=False):
   scores=q@k.transpose(-1,-2)/math.sqrt(self.rank)
   T=tokens.shape[1];causal=torch.ones((T,T),device=tokens.device,dtype=torch.bool).tril()
   mask=causal.unsqueeze(0)&(tokens>=0).unsqueeze(1)&(tokens<256).unsqueeze(1)
   have=mask.any(-1,keepdim=True)
   safe=torch.where(have,scores.masked_fill(~mask,-torch.inf),torch.zeros_like(scores))
   weights=torch.softmax(safe,dim=-1)*mask
   source=tokens.clamp(0,255)
   # Matched negative control: mapping preserves q/k, gate, capacity, cost and
   # distribution shape but breaks the copy-symbol identity. It is not a vanilla
   # no-copy baseline and may learn its fixed permutation.
   if self.mode=='scrambled':source=(source.to(torch.int64)*197+101)%256
   c=torch.zeros_like(lm_logits,dtype=torch.float32).scatter_add(-1,source.unsqueeze(1).expand(-1,T,-1),weights)
   lm_log=lm_logits.float().log_softmax(-1)
   # Mask zero copy mass before the log; replace exact zeros by -inf.
   # Keep the LM term in log space so extreme noncopied vocabulary logits
   # retain their proper finite log-probability rather than a probability floor.
   copy_log=torch.where(c>0,c.clamp_min(torch.finfo(c.dtype).tiny).log(),torch.full_like(c,-torch.inf))
   mixed=torch.logaddexp(lm_log+F.logsigmoid(-gate),copy_log+F.logsigmoid(gate))
   return torch.where(have,mixed,lm_log)

class PointerModel(nn.Module):
 def __init__(self,base,rank=8,mode='copy'):
  super().__init__();self.base=base;self.pointer=CausalCopy(base.d,rank=rank,mode=mode)
 def forward(self,x):
  # Exact pinned LM implementation called with an ephemeral *local* hook.
  # Hook collects the tensor entering the LM head, not a detached activation.
  # Not thread-safe across simultaneous calls to a shared model; no compile/
  # export/streaming claim. No hidden target or future token is supplied.
  hidden=[]
  def collect(_m,args):hidden.append(args[0])
  handle=self.base.lm_head.register_forward_pre_hook(collect)
  try:logits=self.base(x)
  finally:handle.remove()
  if len(hidden)!=1:raise ValueError('expected one final LM head call')
  return self.pointer(hidden[0],x,logits)

def build_pointer(name,target=250000,context=256,rank=8,mode='copy'):
 if name not in ('transformer','spinor','spinor_gated'):raise ValueError('unsupported pinned base')
 # Preserve baseline d_model choice; reconcile FFN width for exact total budget.
 with torch.random.fork_rng(devices=[]),torch.device('meta'):
  m=build_base(name,260,target_params=target,max_seq_len=context)
  d=m.d
 extra=(2*d*rank)+(d+1)
 base=build_base(name,260,target_params=target-extra,max_seq_len=context,d_model=d)
 model=PointerModel(base,rank,mode)
 n=count_parameters(model)
 model.config=dict(base.config,variant=f'{name}_pointer_{mode}',target_params=target,parameters=n,
                   param_delta_pct=100*(n/target-1),pointer_rank=rank,copy_mode=mode,
                   base_params=count_parameters(base),pointer_params=extra)
 return model
