"""R9 pure Spinor + minimal shared-loop attention/SSM/Delta/Spinor composition.

Reuses reviewed exact modules; not official Mamba/DeltaNet implementation.
Pure backbone has no attention, only native Spinor's causal field mixers.
Hybrid pair isolates delta correction vs additive with identical weights.
"""
from pathlib import Path
import hashlib,torch
from torch import nn

HERE=Path(__file__).resolve().parent
COMPONENT_PINS={
    "models_mamba.py":"608a5bfd58edcfd9887aa3ec7e917e6c4fa5ae7979f0c3bd47ddd751cd3770fb",
    "delta_spinor.py":"b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b",
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if any(sha(HERE/f)!=h for f,h in COMPONENT_PINS.items()):raise ValueError("reviewed component drift")
from delta_spinor import DecoupledMemory,base
from models_mamba import FieldSpinorLayer
b=base.b
VARIANTS=("spinor_pure","loop_spinor_ssm_delta","loop_spinor_ssm_additive")
D,K,R=80,16,2


class PureSpinorLM(b.UnifiedLoopedModel):
    """Exact original spinor_pure topology, with same research Experts class.
    No GQA/TALA/pre/coda attention, no standalone SSM/delta/pointer. Native
    S² layers use their inherent causal conv and fixed Green EMA fields.
    """
    expert_layer=base.Experts
    def __init__(self,vocab,width):
        super().__init__("spinor_pure","1d_lm",vocab,vocab,D,R,
                         n_spinors=K,n_experts=4,d_exp=width,n_heads=4)


class IntegratedLoop(nn.Module):
    """Minimal composition using one of each core operation per shared loop.

    pre/coda GQA as in pinned R1 V3; core S² field has selective diagonal SSM
    replacing native fixed EMA (not an extra unrelated stacked mixer).
    One gated GQA, one GDN-style memory, one all-expert/top2-output FFN.
    All core weights shared across two iterations; no end-of-sequence memory
    carried back into an earlier token or another depth iteration.
    """
    def __init__(self,vocab,width,rule):
        super().__init__()
        if rule not in ("tied","additive"):raise ValueError("invalid control")
        self.emb=nn.Embedding(vocab,D)
        self.pre=b.StandardGQA(D)
        self.prelude_norm=b.RMSNorm(D)
        self.inj_gate=nn.Parameter(torch.tensor(.25))
        self.spin_scale=nn.Parameter(torch.ones(()))
        self.spin=FieldSpinorLayer(b.CausalSpinorS2Layer(D,n_spinors=K,mode="1d"),"selective")
        self.attn=base.GatedStandardGQA(D)
        self.delta=DecoupledMemory(D,rule) # tied beta in both; only erase differs
        self.ffn_norm=b.RMSNorm(D)
        self.ffn=base.Experts(D,n_experts=4,d_exp=width,top_k=2)
        self.post=b.StandardGQA(D)
        self.coda_norm=b.RMSNorm(D)
        self.lm_head=nn.Linear(D,vocab,bias=False)
        self.n_loops=R
        self.rule=rule

    def forward(self,x):
        h=self.emb(x);h0=h=self.prelude_norm(h+self.pre(h))
        for i in range(self.n_loops):
            if i:h=h+0.5*self.inj_gate.sigmoid()*h0
            h=h+self.spin_scale*self.spin(h)
            h=h+self.attn(h)
            h=h+self.delta(h)
            h=h+self.ffn(self.ffn_norm(h))
        return self.lm_head(self.coda_norm(h+self.post(h)))


def _make(name,vocab,width):
    if name=="spinor_pure":return PureSpinorLM(vocab,width)
    return IntegratedLoop(vocab,width,"tied" if name=="loop_spinor_ssm_delta" else "additive")

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if name not in VARIANTS or vocab_size!=260 or target_params!=250000 or max_seq_len<1:
        raise ValueError("first composition screen locked to byte260/250k")
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        n1=base.count_parameters(_make(name,vocab_size,1))
        n2=base.count_parameters(_make(name,vocab_size,2))
    slope=n2-n1
    if slope<=0 or n1>target_params:raise ValueError("fixed core over budget")
    width=max(1,1+round((target_params-n1)/slope))
    m=_make(name,vocab_size,width)
    params=base.count_parameters(m)
    if params!=sum(p.numel() for p in m.parameters() if p.requires_grad) or abs(params/target_params-1)>.01:
        raise ValueError("trainable parameter budget mismatch")
    pure=name=="spinor_pure"
    breakdown={k:sum(p.numel() for p in module.parameters()) for k,module in m.named_children()}
    scalar_params=sum(p.numel() for p in m.parameters(recurse=False))
    if sum(breakdown.values())+scalar_params!=params:raise ValueError("parameter breakdown mismatch")
    m.config=dict(variant=name,upstream_pin=base.PIN,component_pins=COMPONENT_PINS,
                  vocab_size=vocab_size,target_params=target_params,parameters=params,param_delta_pct=100*(params/target_params-1),
                  d_model=D,n_spinors=K,n_loops=R,d_exp=width,n_experts=4,max_seq_len=max_seq_len,tied_embeddings=False,
                  core="three_native_spinor+MoE" if pure else "selective_SSM_S2+loop_GQA+gated_delta_memory+MoE",
                  attention="none" if pure else "GQA_prelude_coda_and_core",
                  memory_rule=None if pure else m.rule,
                  state_reset="fresh_per_sequence_module_call_and_depth_loop",
                  component_counts=breakdown,direct_scalar_parameters=scalar_params)
    return m
