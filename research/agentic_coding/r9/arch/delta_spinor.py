"""R9 Spinor-local + GDN2-inspired channel-wise erase/write.
Independent reference implementation of the published recurrence, not FLA code.
Known memory mechanism, experimental hybrid; sequential CPU reference only.
"""
from pathlib import Path
import hashlib
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F

R2=Path(__file__).resolve().parents[2]/"r2"/"arch"
PINS={
    "models.py":"84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891",
    "upstream/hybrid_attention_benchmark.py":"1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c",
    "upstream/nns.py":"0c6bf41c521c9d5c0bcf284c7f5ac017c2ee50251381e455aa2beec4aafc6567",
    "upstream/nns_v3.py":"9a5c07f436c6c8675a6c223e76f2aa0bfbf037d4f852c3c437f2609ad4fe6ee1",
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if any(sha(R2/f)!=h for f,h in PINS.items()):
    raise ValueError("pinned Spinor source drift")
sys.path.insert(0,str(R2.parent))
from arch import models as base
if Path(base.__file__).resolve()!=R2/"models.py":raise ValueError("wrong Spinor module")
for name,filename in (("hybrid_attention_benchmark","hybrid_attention_benchmark.py"),("nns","nns.py"),("nns_v3","nns_v3.py")):
    if Path(sys.modules[name].__file__).resolve()!=R2/"upstream"/filename:raise ValueError("wrong pinned upstream module")

VARIANTS=("spinor_gdn2_decoupled","spinor_gdn2_tied","spinor_gdn2_additive")
HALF_LIVES=(16,64,256,1024)

def matrix_memory(q,k,v,alpha,erase,write,initial_state=None):
    """V-first memory M[B,H,V,K]. Inclusive read uses only tokens <= t.
    q,k,alpha,erase: [B,T,H,K]; v,write: [B,T,H,V].
    Equation: P=alpha*M; M'=P + (write*v - P@(erase*k)) outer k.
    State is FP32 and is passed explicitly for contiguous chunks only.
    Gate ranges [0,1] and normalized q,k are guaranteed by layer.
    """
    if q.ndim!=4 or k.shape!=q.shape or alpha.shape!=q.shape or erase.shape!=q.shape or v.ndim!=4 or v.shape[:3]!=q.shape[:3] or v.shape!=write.shape:
        raise ValueError("shape mismatch")
    B,T,H,K=q.shape; V=v.shape[-1]
    if T<1:raise ValueError("empty sequence")
    with torch.autocast(device_type=q.device.type,enabled=False):
        q,k,v,alpha,erase,write=(x.float() for x in (q,k,v,alpha,erase,write))
        if initial_state is None:
            m=q.new_zeros(B,H,V,K)
        else:
            if initial_state.shape!=(B,H,V,K) or initial_state.dtype!=torch.float32 or initial_state.device!=q.device:
                raise ValueError("incorrect previous state")
            m=initial_state
        ys=[]
        for t in range(T):
            kt,vt,qt=k[:,t],v[:,t],q[:,t]
            pre=m*alpha[:,t].unsqueeze(-2)
            old=(pre@(erase[:,t]*kt).unsqueeze(-1)).squeeze(-1)
            new=write[:,t]*vt-old
            m=pre+new.unsqueeze(-1)*kt.unsqueeze(-2)
            ys.append((m@qt.unsqueeze(-1)).squeeze(-1))
        return torch.stack(ys,dim=1),m

class DecoupledMemory(nn.Module):
    """One GDN2-style slot replaces the original loop's global TALA read.
    Coupled control collapses both logits to a shared beta, all parameters
    remain used; additive control keeps the same write beta but zero erase.
    Both controls have exactly the same registered parameters/initialization.
    """
    def __init__(self,d,mode,heads=4):
        super().__init__()
        if mode not in ("decoupled","tied","additive") or heads!=4 or d%heads:raise ValueError("bad memory config")
        self.mode=mode;self.d=d;self.heads=heads;self.dk=max(4,round(d/10));self.dv=d//heads
        hk, hv=heads*self.dk, heads*self.dv
        self.norm=base.b.RMSNorm(d)
        self.wq=nn.Linear(d,hk,bias=False)
        self.wk=nn.Linear(d,hk,bias=False)
        self.wv=nn.Linear(d,hv,bias=False)
        self.alpha=nn.Linear(d,hk)
        self.erase=nn.Linear(d,hk)
        self.write=nn.Linear(d,hv)
        self.out_gate=nn.Linear(d,hv)
        self.wo=nn.Linear(hv,d,bias=False)
        with torch.no_grad():
            self.alpha.weight.zero_()
            a=torch.tensor([math.exp(-math.log(2)/t) for t in HALF_LIVES],dtype=self.alpha.bias.dtype,device=self.alpha.bias.device)
            self.alpha.bias.copy_(torch.logit(a).repeat_interleave(self.dk))
            for gate in (self.erase,self.write):
                gate.weight.zero_();gate.bias.zero_()

    def forward_with_state(self,x,state=None):
        B,T,_=x.shape;h=self.norm(x)
        q=F.normalize(self.wq(h).reshape(B,T,self.heads,self.dk).float(),dim=-1,eps=1e-6)
        k=F.normalize(self.wk(h).reshape(B,T,self.heads,self.dk).float(),dim=-1,eps=1e-6)
        v=self.wv(h).reshape(B,T,self.heads,self.dv).float()
        alpha=self.alpha(h).reshape(B,T,self.heads,self.dk).float().sigmoid()
        e=self.erase(h).reshape(B,T,self.heads,self.dk).float()
        w=self.write(h).reshape(B,T,self.heads,self.dv).float()
        if self.mode=="decoupled":
            erase=e.sigmoid();write=w.sigmoid()
        else:
            beta=((e.mean(-1,keepdim=True)+w.mean(-1,keepdim=True))*0.5).sigmoid()
            erase=beta.expand_as(e) if self.mode=="tied" else torch.zeros_like(e)
            write=beta.expand_as(w)
        y,state=matrix_memory(q,k,v,alpha,erase,write,state)
        y=y.reshape(B,T,self.heads*self.dv).to(h.dtype)
        return self.wo(y*self.out_gate(h).sigmoid()),state

    def forward(self,x,base_latent=None):
        # Reset for every full call incl each depth loop. Carrying the full
        # previous loop's terminal sequence state into t=0 would leak future.
        return self.forward_with_state(x)[0]

def _make(name,vocab,d,k,n_loops,width,window):
    model=base._make("spinor_local",vocab,d,k,n_loops,width,window)
    model.attn=DecoupledMemory(d,name.rsplit("_",1)[1])
    model.base_latent_proj=None
    return model

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if name not in VARIANTS or vocab_size!=260 or target_params<1 or max_seq_len<1:
        raise ValueError("unsupported model/budget")
    d=max(16,min(1536,round(80*math.sqrt(target_params/250000)/8)*8))
    n_loops=2;window=32
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        while True:
            k=max(4,round(d/5))
            n1=base.count_parameters(_make(name,vocab_size,d,k,n_loops,1,window))
            n2=base.count_parameters(_make(name,vocab_size,d,k,n_loops,2,window))
            increment=n2-n1
            if increment<=0:raise ValueError("nonpositive width increment")
            if n1<=target_params:break
            if d<=16:raise ValueError("target exceeds fixed overhead")
            d-=8
        width=max(1,1+round((target_params-n1)/increment))
    model=_make(name,vocab_size,d,k,n_loops,width,window)
    model.max_seq_len=max_seq_len
    p=sum(x.numel() for x in model.parameters() if x.requires_grad)
    if abs(p/target_params-1)>.01:raise ValueError("1 percent param budget failed")
    h,v,kk=model.attn.heads,model.attn.dv,model.attn.dk
    memory_params=sum(x.numel() for x in model.attn.parameters())
    assert memory_params==d+(4*d+2)*h*(kk+v)
    model.config=dict(variant=name,upstream_pin=base.PIN,vocab_size=vocab_size,target_params=target_params,
        parameters=p,param_delta_pct=100*(p/target_params-1),d_model=d,n_spinors=k,n_loops=n_loops,d_exp=width,
        n_experts=4,max_seq_len=max_seq_len,window=window,tied_embeddings=False,
        memory_mode=model.attn.mode,head_half_lives=list(HALF_LIVES),memory_state_shape=[h,v,kk],
        memory_state_bytes_fp32_per_sequence_per_invocation=4*h*v*kk,memory_layer_parameters=memory_params,
        projection_macs_per_token_per_memory_invocation=4*d*h*(kk+v),
        recurrence_mult_per_token_per_invocation=h*(4*v*kk+kk+v),
        recurrence_addsub_per_token_per_invocation=h*(3*v*kk-v),
        compute_note="Explicit recurrence forward scalar counts only; excludes gates, normalization, output elementwise gate, bias, tied reductions, pre/post GQA, Spinor, MoE, logits, backward. Full model pre/post uses dense SDPA window mask; no full-model linear-time/constant-memory claim.",
        source_pins=PINS,implementation_sha256=sha(__file__))
    return model
