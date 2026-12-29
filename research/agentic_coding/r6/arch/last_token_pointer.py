"""Exact-algebra last-query pointer inference reference.

No model cache, training/model graph change or novelty. When autoregressive
generation consumes only the last vocabulary logits, avoid calculating the
pointer mixture for every earlier query. Backbone and q/k projections remain
full-prefix; not a full-model O(T) or throughput guarantee.
"""
from pathlib import Path
import sys,math
import torch
from torch.nn import functional as F
FAMILY=Path(__file__).resolve().parents[1]
R5=FAMILY.parent/('r5' if (FAMILY.parent/'r5').is_dir() else 'spinor-r5')
sys.path.insert(0,str(R5/'arch'))
from pointer_copy import PointerModel,CausalCopy

def last_pointer_logits(model,x):
    if type(model) is not PointerModel or x.ndim!=2 or not x.shape[1]:
        raise ValueError('known R5 pointer wrapper and nonempty prefix required')
    if torch.any(x[:,-1]==256):raise ValueError('right-padded batches must gather true last positions or be evaluated separately')
    m=model.pointer
    # Reject changed kernels instead of silently using softmax for them.
    if type(m) is not CausalCopy:raise ValueError('requires original R5 softmax pointer')
    hidden=[]
    handle=model.base.lm_head.register_forward_pre_hook(lambda _m,args:hidden.append(args[0]))
    try:z=model.base(x)
    finally:handle.remove()
    if len(hidden)!=1:raise ValueError('expected one final head invocation')
    h=hidden[0]
    q=m.q(h).float()[:,-1:];k=m.k(h).float();gate=m.gate(h).float()[:,-1:]
    with torch.autocast(device_type=h.device.type,enabled=False):
        scores=q@k.transpose(-1,-2)/math.sqrt(m.rank)
        valid=((x>=0)&(x<256))[:,None,:]
        have=valid.any(-1,keepdim=True)
        safe=torch.where(have,scores.masked_fill(~valid,-torch.inf),torch.zeros_like(scores))
        weights=safe.softmax(-1)*valid
        ids=x.clamp(0,255)
        if m.mode=='scrambled':ids=(ids.long()*197+101)%256
        c=torch.zeros_like(z[:,-1:],dtype=torch.float32).scatter_add(-1,ids[:,None,:],weights)
        lm_log=z[:,-1:].float().log_softmax(-1)
        copy_log=torch.where(c>0,c.clamp_min(torch.finfo(c.dtype).tiny).log(),torch.full_like(c,-torch.inf))
        mixed=torch.logaddexp(lm_log+F.logsigmoid(-gate),copy_log+F.logsigmoid(gate))
        return torch.where(have,mixed,lm_log)[:,0]
