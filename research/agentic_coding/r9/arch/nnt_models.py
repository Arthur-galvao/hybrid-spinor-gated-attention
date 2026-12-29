"""R8 faithful NNT LM adapter and a separately named extrema-memory experiment."""
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from nnt_upstream import nns_blocks as nnt
from nnt_upstream import hybrid_attention_benchmark as b

PIN='4380e39a1a0fb084e73ba3581a5e90a83f515098'
VARIANTS=('nnt_stack','nnt_grid4','nnt_extrema','nnt_mean_control')

class ExtremaMemory(nn.Module):
    """Causal rare-event envelope versus matched running-mean control.

    Each state m+,m- holds running extrema of bounded learned projections.
    Reads are inclusive; prefix statistics reset on each independent call.
    Reference Torch cummax/min, not an efficient fused streaming kernel.
    """
    def __init__(self,d,k,rule):
        super().__init__()
        self.rule=rule
        self.norm=b.RMSNorm(d)
        self.proj=nn.Linear(d,k,bias=False)
        self.gate=nn.Linear(d,2*k,bias=True)
        self.out=nn.Linear(2*k,d,bias=False)
    def forward(self,x):
        h=self.norm(x)
        z=torch.tanh(self.proj(h))
        if self.rule=='extrema':
            pos=z.clamp_min(0).cummax(dim=1).values
            neg=z.clamp_max(0).cummin(dim=1).values
        elif self.rule=='mean':
            # Same dimensional state statistics and projections: causal means of
            # signed positive/negative channel values, not extra learned capacity.
            n=torch.arange(1,z.shape[1]+1,device=z.device,dtype=z.dtype).view(1,-1,1)
            pos=z.clamp_min(0).cumsum(dim=1)/n
            neg=z.clamp_max(0).cumsum(dim=1)/n
        else: raise ValueError(self.rule)
        return self.out(torch.cat((pos,neg),dim=-1)*self.gate(h).sigmoid())

class JesterBlock(nn.Module):
    def __init__(self,d,k,width,rule):
        super().__init__()
        self.spin=ExtremaMemory(d,k,rule)
        self.ffn=nnt.SwiGLU(d,width)
        self.res_scale=nn.Parameter(torch.tensor(1.))
    def forward(self,x):
        x=x+self.res_scale*self.spin(x)
        return x+self.ffn(x)

class JesterStack(nn.Module):
    def __init__(self,vocab,d,k,width,rule):
        super().__init__()
        self.emb=nn.Embedding(vocab,d)
        self.pre=b.StandardGQA(d,causal=True)
        self.prelude_norm=b.RMSNorm(d)
        self.blocks=nn.ModuleList([JesterBlock(d,k,width,rule) for _ in range(4)])
        self.post=b.StandardGQA(d,causal=True)
        self.coda_norm=b.RMSNorm(d)
        self.lm_head=nn.Linear(d,vocab,bias=False)
    def forward(self,x):
        h=self.emb(x);h=self.prelude_norm(h+self.pre(h))
        for block in self.blocks:h=block(h)
        return self.lm_head(self.coda_norm(h+self.post(h)))

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256,**kw):
    if name not in VARIANTS or vocab_size<4 or target_params<1 or max_seq_len<1 or kw:
        raise ValueError('unsupported configuration')
    d=80;k=8 if name in nnt.BLOCK_VARIANTS else 24
    def make(w):
        if name in nnt.BLOCK_VARIANTS:return nnt.MultiBlockNNT(name,'lm',vocab_size,d,w,4,k)
        return JesterStack(vocab_size,d,k,w,'extrema' if name=='nnt_extrema' else 'mean')
    with torch.random.fork_rng(devices=[]),torch.device('meta'):
        n0=sum(p.numel() for p in make(16).parameters());n1=sum(p.numel() for p in make(32).parameters())
    w=max(16,round(16+(target_params-n0)*16/(n1-n0)))
    m=make(w);params=sum(p.numel() for p in m.parameters())
    if abs(params-target_params)>target_params*.01:raise ValueError('parameter calibration exceeds 1%')
    m.config=dict(variant=name,upstream_pin=PIN,vocab_size=vocab_size,target_params=target_params,parameters=params,param_delta_pct=100*(params/target_params-1),d_model=d,n_spinors=k if name in nnt.BLOCK_VARIANTS else 0,n_loops=1,d_exp=w,n_experts=0,max_seq_len=max_seq_len,window=None,tied_embeddings=False,blocks=4,extrema_channels=k if name not in nnt.BLOCK_VARIANTS else 0)
    return m
