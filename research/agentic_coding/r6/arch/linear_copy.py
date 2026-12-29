"""Positive-kernel cumulative vocabulary copy memory.

Known linear-attention-style feature kernel, specialized to byte vocabulary.
Exact for chosen kernel phi=softplus+eps, NOT exact softmax pointer. Same
q/k/gate parameters as R5, recurrent decode state B×rank×256. Chunked training
reference; autograd storage still grows, no measured GPU/streaming speed.
"""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
FAMILY=Path(__file__).resolve().parents[1]
R5=FAMILY.parent/('r5' if (FAMILY.parent/'r5').is_dir() else 'spinor-r5')
sys.path.insert(0,str(R5/'arch'))
from pointer_copy import build_pointer,CausalCopy

def features(z):return F.softplus(z)+1e-6

def kernel_copy(q,k,tokens,*,mode='copy',chunk=32,state=None):
    """Nonnegative query/key features B,T,r; bytes0..255, special tokens ignored.

    State A accumulates key feature vectors by source byte ID. Emits normalized
    copy probabilities and final A, along with a valid-source mask. Reads after
    current write: predicts next token using x<=t only. Caller may pass state
    from earlier contiguous chunk; batch order must match.
    """
    if q.ndim!=3 or q.shape!=k.shape or tokens.shape!=q.shape[:2] or q.shape[1]<1 or chunk<1 or mode not in ('copy','scrambled'):
        raise ValueError('invalid shapes/mode/chunk')
    B,T,R=q.shape
    A=q.new_zeros((B,R,256)) if state is None else state
    if A.shape!=(B,R,256) or A.dtype!=q.dtype or A.device!=q.device:raise ValueError('state shape/type')
    valid=(tokens>=0)&(tokens<256)
    ids=tokens.clamp(0,255).long()
    if mode=='scrambled':ids=(197*ids+101)%256
    outs=[]; masks=[]
    for i in range(0,T,chunk):
        j=min(i+chunk,T)
        # Only local chunk update tensor, no full quadratic token-pair matrix.
        one=F.one_hot(ids[:,i:j],256).to(q.dtype)*valid[:,i:j,None]
        updates=k[:,i:j,:,None]*one[:,:,None,:]
        history=updates.cumsum(dim=1)+A[:,None]
        raw=torch.einsum('btr,btrv->btv',q[:,i:j],history)
        den=raw.sum(-1,keepdim=True);have=den>0
        probs=raw/torch.where(have,den,torch.ones_like(den))
        outs.append(probs);masks.append(have);A=history[:,-1]
    return torch.cat(outs,dim=1),A,torch.cat(masks,dim=1)

class LinearCopy(CausalCopy):
    def __init__(self,d,vocab=260,rank=8,mode='copy',chunk=32):
        super().__init__(d,vocab,rank,mode);self.chunk=chunk
    def forward(self,h,tokens,lm_logits):
        if h.shape[:2]!=tokens.shape or lm_logits.shape!=(*tokens.shape,self.vocab):raise ValueError('shape')
        q,k=self.q(h).float(),self.k(h).float();gate=self.gate(h).float()
        with torch.autocast(device_type=h.device.type,enabled=False):
            c,_,have=kernel_copy(features(q),features(k),tokens,mode=self.mode,chunk=self.chunk)
            c=F.pad(c,(0,self.vocab-256))
            lm_log=lm_logits.float().log_softmax(-1)
            copy_log=torch.where(c>0,c.clamp_min(torch.finfo(c.dtype).tiny).log(),torch.full_like(c,-torch.inf))
            mixed=torch.logaddexp(lm_log+F.logsigmoid(-gate),copy_log+F.logsigmoid(gate))
            return torch.where(have,mixed,lm_log)

def build_linear_pointer(name,target=250000,context=256,rank=8,mode='copy',chunk=32):
    model=build_pointer(name,target,context,rank,mode)
    # Change only pointer forward rule, preserve all registered Parameter objects.
    model.pointer.__class__=LinearCopy
    model.pointer.chunk=chunk
    model.config.update(variant=f'{name}_kernel_pointer_{mode}',kernel='softplus+1e-6',pointer_chunk=chunk)
    return model
