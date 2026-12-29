"""R3 tiny-LM architecture interventions; frozen R1/R2 snapshots unchanged.

dual_history and dual_shift: same params/math except previous-token
accumulation versus reset-at-each-token, with a separate depth residual.
no_spinor_delta and no_spinor_additive: same R2 outer local GQA, shared
core memory and MoE, but remove spinor blocks and reconcile capacity.
"""
import math
import torch
from torch import nn
from . import models as r1
from . import models_r2 as r2

VARIANTS=("dual_history","dual_shift","no_spinor_delta","no_spinor_additive")

def strict_history(alpha,value,mode):
    """Read state prior to token t, not m_t.
    alpha,value: B,T,D; write=(1-alpha)*value.
    history: EMA with input-dependent retention;
    shift: same gated write, but reset prior state per token.
    Both zero at first token and exactly the same at second token.
    FP32 state and arithmetic, contiguous segments only, no cross-call state.
    """
    if mode not in ("history","shift"): raise ValueError(mode)
    if alpha.size(1)==0: raise ValueError("empty sequence")
    a,v=alpha.float(),value.float()
    writes=(1-a)*v
    if mode=="history":
        inclusive=r1.selective_scan(a.unsqueeze(-1),writes.unsqueeze(-1)).squeeze(-1)
    else:
        inclusive=writes
    return torch.cat((torch.zeros_like(inclusive[:,:1]),inclusive[:,:-1]),dim=1)


class HorizontalDualStream(nn.Module):
    """Depth h remains the regular residual; previous-loop token contexts feed
    a second causal history stream prior to the next loop. This is not a
    bidirectional layer, not a temporal recurrence through final-loop states,
    and not reproduction of the full Recurloop paper.
    """
    def __init__(self,base,mode):
        super().__init__()
        self.base=base
        self.mode=mode
        d=base.d
        self.history_norm=r1.b.RMSNorm(d)
        self.proposal_weight=nn.Parameter(torch.ones(d))
        self.retention_weight=nn.Parameter(torch.zeros(d))
        self.retention_bias=nn.Parameter(torch.full((d,),math.log(9.0)))
        self.read_weight=nn.Parameter(torch.zeros(d))
        self.read_bias=nn.Parameter(torch.full((d,),-2.0))

    def context(self,h):
        z=self.history_norm(h).float()
        alpha=(z*self.retention_weight.float()+self.retention_bias.float()).sigmoid()
        m=strict_history(alpha,z*self.proposal_weight.float(),self.mode)
        gate=(z*self.read_weight.float()+self.read_bias.float()).sigmoid()
        return (gate*m).to(h.dtype)

    def forward(self,x):
        m=self.base
        h=m.emb(x)
        h0=h=m.prelude_norm(h+m.pre(h))
        latent=m.base_latent_proj(h0)
        state=None
        for r in range(m.n_loops):
            if r:
                # History uses only the *previous* loop output, never its own
                # current-loop output, avoiding a circular token recurrence.
                contextual=self.context(h)
                h=h+0.5*m.inj_gate.sigmoid()*h0+contextual
            for idx,layer in enumerate((m.spin1,m.spin2,m.spin3)):
                h,state=m.cells_v3(layer,h,state,idx)
            h=h+m.attn(h,latent)
            h=h+m.ffn(m.ffn_norm(h))
        return m.lm_head(m.coda_norm(h+m.post(h)))


class NoSpinorMemory(nn.Module):
    """R2 topology minus spinor blocks: local pre/post GQA, shared
    causal matrix memory, shared MoE and original h0 injection. Capacity
    reclaimed from spinors goes to FFN. No hidden unused spinor parameters.
    """
    def __init__(self,base):
        super().__init__()
        self.n_loops=base.n_loops
        for name in ("emb","pre","post","prelude_norm","inj_gate","attn",
                     "ffn","ffn_norm","coda_norm","lm_head"):
            setattr(self,name,getattr(base,name))

    def forward(self,x):
        h=self.emb(x)
        h0=h=self.prelude_norm(h+self.pre(h))
        for r in range(self.n_loops):
            if r:
                h=h+0.5*self.inj_gate.sigmoid()*h0
            h=h+self.attn(h)
            h=h+self.ffn(self.ffn_norm(h))
        return self.lm_head(self.coda_norm(h+self.post(h)))


def _make(name,vocab,d,k,n_loops,width,window):
    if name.startswith("dual_"):
        base=r1._make("spinor_gated",vocab,d,k,n_loops,width,window)
        return HorizontalDualStream(base,"history" if name=="dual_history" else "shift")
    name2="spinor_delta" if name=="no_spinor_delta" else "spinor_additive"
    base=r2._make(name2,vocab,d,k,n_loops,width,window)
    return NoSpinorMemory(base)


def build_model(name,vocab_size,target_params=250000,max_seq_len=256,*,
                n_loops=2,window=32,d_model=None):
    if name not in VARIANTS:
        return r2.build_model(name,vocab_size,target_params,max_seq_len,
                              n_loops=n_loops,window=window,d_model=d_model)
    if vocab_size<4 or target_params<=0 or n_loops<1 or window<1:
        raise ValueError("invalid configuration")
    if name.startswith("dual_") and n_loops<2:
        raise ValueError("dual-stream experiment requires >=2 depth loops")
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
    dual=name.startswith("dual_")
    m.config=dict(variant=name,upstream_pin=r1.PIN,vocab_size=vocab_size,
                  target_params=target_params,parameters=p,param_delta_pct=100*(p/target_params-1),
                  d_model=d,n_spinors=k if dual else 0,n_loops=n_loops,
                  d_exp=width,n_experts=4,max_seq_len=max_seq_len,
                  window=None if dual else window,tied_embeddings=False,
                  context_rule=m.mode if dual else None,
                  matrix_state_fp32=None if dual else [m.attn.heads,m.attn.dv,m.attn.dk],
                  memory_rule=None if dual else m.attn.rule)
    return m
