"""R1 experimental causal LM family; original pinned baseline untouched.

V3 source is vendored verbatim in upstream/. At d=80 exact baseline classes
are instantiated directly, including untied input/output embeddings and
MoE implementation computing all experts. Other widths preserve module graph.
"""
from pathlib import Path
import sys
import math
import torch
from torch import nn
from torch.nn import functional as F

_UPSTREAM = Path(__file__).resolve().parent / "upstream"
sys.path.insert(0, str(_UPSTREAM))
import hybrid_attention_benchmark as b
from nns import Experts
from nns_v3 import ModelV3, GatedStandardGQA, CellsV3

PIN = "4380e39a1a0fb084e73ba3581a5e90a83f515098"
VARIANTS = ("transformer", "spinor", "spinor_gated", "spinor_local", "spinor_hybrid", "spinor_selective", "spinor_loopfilm")
BASE = {"transformer":"loop_gated", "spinor":"base_v2",
        "spinor_gated":"spin_gated4", "spinor_local":"spin_gated4",
        "spinor_hybrid":"spin_gated4", "spinor_selective":"spin_gated4",
        "spinor_loopfilm":"spin_gated4"}

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def selective_scan(a, x):
    """a: [..., T, K, 1]; x: [..., T,K,3].
    Inclusive associative prefix scan for m_t = a_t*m_(t-1) + x_t, m_-1=0.
    No division by products (prevents underflow-induced singularities).
    """
    T = x.size(1)
    shift = 1
    while shift < T:
        x = torch.cat((x[:, :shift], x[:, shift:] + a[:, shift:] * x[:, :-shift]), 1)
        a = torch.cat((a[:, :shift], a[:, shift:] * a[:, :-shift]), 1)
        shift *= 2
    return x

def selective_ema(layer,s):
    a = torch.sigmoid(layer.log_decay + layer.select_gate(s).squeeze(-1)).unsqueeze(-1)
    return selective_scan(a,(1-a)*s)

class SelectiveSpinorLayer(b.CausalSpinorS2Layer):
    """Input-dependent EMA retention; initially identical to original EMA."""
    def __init__(self,d,k):
        super().__init__(d,n_spinors=k,mode="1d")
        self.select_gate = nn.Linear(3,1,bias=False)
        nn.init.zeros_(self.select_gate.weight)
    def _causal_ema(self,s):
        return selective_ema(self,s)

class WindowGQA(b.StandardGQA):
    """Identical weights to upstream GQA, with a sliding causal attention mask.

    Dense SDPA mask reference, not a fused O(TW) kernel and not cached decode.
    """
    def __init__(self,d,window=32,n_heads=4,n_kv_heads=2,causal=True):
        if not causal:
            raise ValueError("WindowGQA only supports causal mode")
        super().__init__(d,n_heads=n_heads,n_kv_heads=n_kv_heads,causal=True)
        self.window=window
    def forward(self,x,base_latent=None):
        B,L,_ = x.shape
        h = self.norm(x)
        q = b.apply_partial_rope(self.wq(h).view(B,L,self.n_heads,self.dh).transpose(1,2),self.dh)
        k = b.apply_partial_rope(self.wk(h).view(B,L,self.n_kv_heads,self.dh).transpose(1,2),self.dh)
        v = self.wv(h).view(B,L,self.n_kv_heads,self.dh).transpose(1,2)
        rep = self.n_heads//self.n_kv_heads
        k,v = k.repeat_interleave(rep,1),v.repeat_interleave(rep,1)
        if L <= self.window:
            y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        else:
            t = torch.arange(L,device=x.device)
            delta = t[:,None]-t[None,:]
            allowed=(delta>=0)&(delta<self.window)
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed)
        return self.wo(y.transpose(1,2).contiguous().view(B,L,self.n_heads*self.dh))

class ScaledV3(ModelV3):
    """Dimension-generalized V3, exact class graph at the original fixed width."""
    def __init__(self,variant,vocab,width,d,k,n_loops):
        loop=variant=="loop_gated"
        # same base initialization order as nns.Model.__init__
        base=max(8,round(d*0.2))
        stage=max(4,round(d*0.1))
        b.UnifiedLoopedModel.__init__(
            self,"looped_transformer" if loop else "hybrid_gated_tala",
            "1d_lm",vocab,vocab,d,n_loops,n_spinors=k,n_experts=4,
            d_exp=width,d_base=base,d_stage=stage,n_heads=4)
        self.pre=b.StandardGQA(d)
        self.post=b.StandardGQA(d)
        self.cells=None
        self.v3_variant=variant
        if loop:
            self.attn1=GatedStandardGQA(d)
            self.attn2=GatedStandardGQA(d)
        else:
            self.spin_scales=nn.Parameter(torch.ones(3))
        self.cells_v3=None if variant in ("loop_gated","base_v2") else CellsV3(variant,k,d,3)

class LoopFiLM(nn.Module):
    """Per-loop input-dependent residual affine, identity at initialization."""
    def __init__(self,base_model):
        super().__init__()
        self.base=base_model
        self.loop_scale=nn.Parameter(torch.zeros(base_model.n_loops,base_model.d))
        self.loop_shift=nn.Parameter(torch.zeros(base_model.n_loops,base_model.d))
    def forward(self,x):
        m=self.base
        h=m.emb(x)
        h0=h=m.prelude_norm(h+m.pre(h))
        latent=m.base_latent_proj(h)
        state=None
        for r in range(m.n_loops):
            if r: h=h+0.5*m.inj_gate.sigmoid()*h0
            h=h*(1+self.loop_scale[r])+self.loop_shift[r]*h0
            for idx, layer in enumerate((m.spin1,m.spin2,m.spin3)):
                h,state=m.cells_v3(layer,h,state,idx)
            h=h+m.attn(h,latent)
            h=h+m.ffn(m.ffn_norm(h))
        return m.lm_head(m.coda_norm(h+m.post(h)))

def _make(name,vocab,d,k,n_loops,width,window):
    ctor = BASE[name]
    if d==80 and k==16 and n_loops==2:
        m=ModelV3(ctor,"lm",vocab,width)
    else:
        m=ScaledV3(ctor,vocab,width,d,k,n_loops)
    if name=="spinor_local":
        for attr in ("pre","post"):
            orig=getattr(m,attr)
            candidate=WindowGQA(d,window)
            candidate.load_state_dict(orig.state_dict())
            setattr(m,attr,candidate)
    elif name=="spinor_hybrid":
        m.attn=b.GatedGQA(d)
        m.base_latent_proj=None # remove unused latent projection
    elif name=="spinor_selective":
        # Replace only EMA mechanism while preserving all baseline keys.
        for attr in ("spin1","spin2","spin3"):
            orig=getattr(m,attr)
            candidate=SelectiveSpinorLayer(d,k)
            candidate.load_state_dict(orig.state_dict(),strict=False)
            setattr(m,attr,candidate)
    elif name=="spinor_loopfilm":
        m=LoopFiLM(m)
    return m

def build_model(name,vocab_size,target_params=250000,max_seq_len=256, *,
                n_loops=2,window=32,d_model=None):
    """Match true all-parameter count (including embeddings and LM head).

    Width reconciliation is deterministic; no discarded real allocations in
    the budget search, which uses the meta device. All architectures use
    untied embeddings, 4 experts & top2 output mixture as in upstream.
    max_seq_len is informational (RoPE permits longer sequences).
    """
    if name not in VARIANTS: raise ValueError(f"unknown variant {name!r}")
    if vocab_size<4 or target_params<=0 or n_loops<1 or window<1:
        raise ValueError("invalid model/budget configuration")
    if d_model is not None and (d_model<16 or d_model%8):
        raise ValueError("d_model must be multiple of 8 and >=16")
    d=d_model or max(16,min(1536,round(80*math.sqrt(target_params/250000)/8)*8))
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        while True:
            k=max(4,round(d/5))
            n1=count_parameters(_make(name,vocab_size,d,k,n_loops,1,window))
            n2=count_parameters(_make(name,vocab_size,d,k,n_loops,2,window))
            step=n2-n1
            if step<=0: raise RuntimeError("parameter increment not positive")
            if n1<=target_params: break
            if d_model is not None or d<=16:
                raise ValueError(f"fixed overhead {n1} exceeds target {target_params}")
            d-=8
        width=max(1,1+round((target_params-n1)/step))
    model=_make(name,vocab_size,d,k,n_loops,width,window)
    params=count_parameters(model)
    model.config=dict(variant=name,upstream_pin=PIN,vocab_size=vocab_size,
                      target_params=target_params,parameters=params,
                      param_delta_pct=100*(params/target_params-1),d_model=d,
                      n_spinors=k,n_loops=n_loops,d_exp=width,n_experts=4,
                      max_seq_len=max_seq_len,window=window if name=="spinor_local" else None,
                      tied_embeddings=False)
    return model
