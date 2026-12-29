"""R2 independent hypotheses; frozen R1 remains untouched.

R2 uses the gated spinor + W32 outer GQA R1 variant and replaces the core
global TALA with a causal matrix memory. Delta and additive control have
identical architecture, learned parameter count/initialization and explicit
FP32 state; only the update rule differs.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from . import models as r1

VARIANTS=("spinor_delta","spinor_additive","plain_transformer")


def matrix_memory(q,k,v,alpha,beta,rule,initial_state=None):
    """Causal matrix memory scan.
    q,k: B,T,H,K; v: B,T,H,V; alpha,beta: B,T,H,1
    Returns FP32 readouts B,T,H,V and final FP32 state B,H,V,K.
    Reads after the current write (causal inclusive, not future tokens).
    q,k normalized by caller; alpha,beta in [0,1].
    This transparent sequential PyTorch reference is not a fused fast kernel.
    """
    if rule not in ("delta","additive"): raise ValueError(rule)
    with torch.autocast(device_type=q.device.type, enabled=False):
        q,k,v,alpha,beta=(z.float() for z in (q,k,v,alpha,beta))
        B,T,H,K=q.shape
        V=v.shape[-1]
        if T<1: raise ValueError("empty sequence")
        m=torch.zeros((B,H,V,K),device=q.device,dtype=torch.float32) if initial_state is None else initial_state.float()
        if m.shape!=(B,H,V,K): raise ValueError("state shape")
        ys=[]
        for t in range(T):
            kt,vt,qt=k[:,t],v[:,t],q[:,t]
            a,b=alpha[:,t].unsqueeze(-1),beta[:,t]
            pre=a*m
            err=vt if rule=="additive" else vt-(pre@kt.unsqueeze(-1)).squeeze(-1)
            m=pre+(b*err).unsqueeze(-1)*kt.unsqueeze(-2)
            ys.append((m@qt.unsqueeze(-1)).squeeze(-1))
        return torch.stack(ys,dim=1),m


class MatrixMemory(nn.Module):
    """Local+gated delta or matched additive matrix memory readout."""
    def __init__(self,d,rule,heads=4,key_dim=None):
        super().__init__()
        if rule not in ("delta","additive"): raise ValueError(rule)
        self.rule=rule
        self.d,self.heads=d,heads
        self.dk=key_dim or max(4,round(d/10))
        self.dv=d//heads
        self.norm=r1.b.RMSNorm(d)
        self.wq=nn.Linear(d,heads*self.dk,bias=False)
        self.wk=nn.Linear(d,heads*self.dk,bias=False)
        self.wv=nn.Linear(d,heads*self.dv,bias=False)
        self.write_gate=nn.Linear(d,2*heads,bias=True)
        self.out_gate=nn.Linear(d,heads*self.dv,bias=True)
        self.wo=nn.Linear(heads*self.dv,d,bias=False)
        nn.init.zeros_(self.write_gate.weight)
        with torch.no_grad():
            self.write_gate.bias[:heads].fill_(math.log(9.0))   # α=.9
            self.write_gate.bias[heads:].zero_()                 # β=.5

    def forward_with_state(self,x,state=None):
        B,T,_=x.shape
        h=self.norm(x)
        q=F.normalize(self.wq(h).view(B,T,self.heads,self.dk).float(),dim=-1,eps=1e-6)
        k=F.normalize(self.wk(h).view(B,T,self.heads,self.dk).float(),dim=-1,eps=1e-6)
        v=self.wv(h).view(B,T,self.heads,self.dv).float()
        alpha,beta=self.write_gate(h).float().sigmoid().chunk(2,dim=-1)
        y,state=matrix_memory(q,k,v,alpha.unsqueeze(-1),beta.unsqueeze(-1),self.rule,state)
        y=y.reshape(B,T,self.heads*self.dv).to(h.dtype)
        return self.wo(y*self.out_gate(h).sigmoid()),state

    def forward(self,x,base_latent=None):
        return self.forward_with_state(x)[0]


class DenseFFN(nn.Module):
    def __init__(self,d,width):
        super().__init__()
        self.a=nn.Linear(d,width,bias=False)
        self.b=nn.Linear(d,width,bias=False)
        self.c=nn.Linear(width,d,bias=False)
    def forward(self,x):
        return self.c(F.silu(self.a(x))*self.b(x))


class PlainDecoder(nn.Module):
    """Conventional non-loop 2-block gated GQA + dense SwiGLU decoder.
    Different topology & FFN; diagnostic secondary control, not isolated ablation.
    """
    def __init__(self,vocab,d,width):
        super().__init__()
        self.emb=nn.Embedding(vocab,d)
        self.attns=nn.ModuleList([r1.GatedStandardGQA(d) for _ in range(2)])
        self.norms=nn.ModuleList([r1.b.RMSNorm(d) for _ in range(2)])
        self.ffns=nn.ModuleList([DenseFFN(d,width) for _ in range(2)])
        self.coda_norm=r1.b.RMSNorm(d)
        self.lm_head=nn.Linear(d,vocab,bias=False)
    def forward(self,x):
        h=self.emb(x)
        for attn,norm,ffn in zip(self.attns,self.norms,self.ffns):
            h=h+attn(h)
            h=h+ffn(norm(h))
        return self.lm_head(self.coda_norm(h))


def _make(name,vocab,d,k,n_loops,width,window):
    if name=="plain_transformer":
        return PlainDecoder(vocab,d,width)
    model=r1._make("spinor_local",vocab,d,k,n_loops,width,window)
    model.attn=MatrixMemory(d,"delta" if name=="spinor_delta" else "additive")
    model.base_latent_proj=None
    return model


def build_model(name,vocab_size,target_params=250000,max_seq_len=256,*,
                n_loops=2,window=32,d_model=None):
    if name not in VARIANTS:
        return r1.build_model(name,vocab_size,target_params,max_seq_len,
                              n_loops=n_loops,window=window,d_model=d_model)
    if vocab_size<4 or target_params<=0 or n_loops<1 or window<1:
        raise ValueError("invalid configuration")
    if d_model is not None and (d_model<16 or d_model%8):
        raise ValueError("d_model must be multiple of 8 and >=16")
    d=d_model or max(16,min(1536,round(80*math.sqrt(target_params/250000)/8)*8))
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        while True:
            k=max(4,round(d/5))
            n1=r1.count_parameters(_make(name,vocab_size,d,k,n_loops,1,window))
            n2=r1.count_parameters(_make(name,vocab_size,d,k,n_loops,2,window))
            step=n2-n1
            if step<=0: raise RuntimeError("parameter increment not positive")
            if n1<=target_params: break
            if d_model is not None or d<=16: raise ValueError("fixed overhead exceeds target")
            d-=8
        width=max(1,1+round((target_params-n1)/step))
    m=_make(name,vocab_size,d,k,n_loops,width,window)
    p=r1.count_parameters(m)
    plain=name=="plain_transformer"
    m.config=dict(variant=name,upstream_pin=r1.PIN,vocab_size=vocab_size,
                  target_params=target_params,parameters=p,param_delta_pct=100*(p/target_params-1),
                  d_model=d,n_spinors=0 if plain else k,n_loops=1 if plain else n_loops,
                  d_exp=width,n_experts=0 if plain else 4,max_seq_len=max_seq_len,
                  window=None if plain else window,tied_embeddings=False,
                  memory_rule=None if plain else m.attn.rule,
                  matrix_state_fp32=None if plain else [m.attn.heads,m.attn.dv,m.attn.dk])
    return m
