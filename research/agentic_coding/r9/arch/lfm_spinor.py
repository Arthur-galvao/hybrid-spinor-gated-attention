"""Matched pure Spinor × LFM3-inspired conv decoder macroblock ratios.

"3:1" counts three executed native S² stages with ONE shared weight
tensor set per macroblock, then one LFM3-style convolution decoder layer.
Ratios share parameter count/initial weights, not FLOPs or depth.
"""
from pathlib import Path
import hashlib
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
LFM_PIN="b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if sha(HERE/"lfm3_reference.py")!=LFM_PIN:raise ValueError("LFM primitive source drift")
from lfm3_reference import LFM3Block,OFFICIAL_REVISION,parameter_count
from delta_spinor import base
b=base.b
D=104
RATIOS=(3,6,9)
VARIANTS=("spinor_lfm3_3to1","spinor_lfm3_6to1","spinor_lfm3_9to1","lfm3_conv_only")


class SpinorLFMUnit(nn.Module):
    """Reusable hybrid cell: ratio shared native S² updates then one LFM block.

    Each instance owns independent weights. For a ratio>0, the SAME native
    Spinor layer is repeatedly executed on causal full sequence h.
    LFM3Block includes its own mixer + SwiGLU residuals; no second outer add.
    Ratio 0 is LFM-only control; no inactive spinor parameters allocated.
    """
    def __init__(self,d,ratio,hidden_dim,kind="conv"):
        super().__init__()
        if ratio not in (0,*RATIOS) or d<16 or hidden_dim<1:
            raise ValueError("invalid macroblock budget or ratio")
        self.d=d;self.ratio=ratio;self.kind=kind;self.hidden_dim=hidden_dim
        self.k=max(4,round(d/5))
        if ratio:
            self.spin=b.CausalSpinorS2Layer(d,n_spinors=self.k,mode="1d")
            self.spin_scale=nn.Parameter(torch.tensor(.5))
        else:
            self.spin=None
        # Dominant official block type conv, exact K7 in original config;
        # other supported primitives can be tested separately later.
        self.lfm=LFM3Block(d,hidden_dim,kind=kind,num_heads=4,num_kv_heads=1,
                           window=256,kernel_size=7)

    def forward(self,h):
        for _ in range(self.ratio):
            h=h+self.spin_scale*self.spin(h)
        return self.lfm(h)


class PureMacroLM(nn.Module):
    def __init__(self,vocab,d,ratio,hidden_dim):
        super().__init__()
        self.emb=nn.Embedding(vocab,d)
        self.pre_norm=b.RMSNorm(d)
        self.unit=SpinorLFMUnit(d,ratio,hidden_dim,kind="conv")
        self.post_norm=b.RMSNorm(d)
        self.lm_head=nn.Linear(d,vocab,bias=False)
    def forward(self,x):
        return self.lm_head(self.post_norm(self.unit(self.pre_norm(self.emb(x)))))


def _ratio(name):
    if name=="lfm3_conv_only":return 0
    if name not in VARIANTS:raise ValueError("unknown pure LFM×Spinor variant")
    return int(name.split("_")[-1].split("to")[0])

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if name not in VARIANTS or vocab_size!=260 or target_params!=250000 or max_seq_len<1:
        raise ValueError("first screen locked to byte260/250k")
    ratio=_ratio(name);d=D
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        n1=base.count_parameters(PureMacroLM(vocab_size,d,ratio,1))
        n2=base.count_parameters(PureMacroLM(vocab_size,d,ratio,2))
    slope=n2-n1
    if slope!=3*d or n1>target_params:raise ValueError("unexpected FFN slope/fixed budget")
    width=max(1,1+round((target_params-n1)/slope))
    m=PureMacroLM(vocab_size,d,ratio,width)
    p=base.count_parameters(m)
    if p!=sum(x.numel() for x in m.parameters() if x.requires_grad) or abs(p/target_params-1)>.01:
        raise ValueError("trainable parameter budget mismatch")
    spin_params=0 if ratio==0 else base.count_parameters(m.unit.spin)+m.unit.spin_scale.numel()
    lfm_params=base.count_parameters(m.unit.lfm)
    if lfm_params!=parameter_count(d,width,"conv"):raise ValueError("LFM parameter formula mismatch")
    m.config=dict(variant=name,upstream_pin=base.PIN,lfm3_official_revision=OFFICIAL_REVISION,
                  lfm_primitive_source_sha256=LFM_PIN,vocab_size=vocab_size,target_params=target_params,parameters=p,
                  param_delta_pct=100*(p/target_params-1),d_model=d,n_spinors=m.unit.k if ratio else 0,
                  max_seq_len=max_seq_len,tied_embeddings=False,macroblocks=1,lfm_kind="conv",lfm_kernel=7,
                  lfm_hidden_dim=width,unique_lfm_blocks=1,executed_lfm_blocks=1,
                  unique_spinor_blocks=int(ratio>0),executed_spinor_stages=ratio,spinor_weight_shared=ratio>0,
                  spinor_parameters=spin_params,lfm_parameters=lfm_params,
                  ratio_definition="executed shared native S2 stages : one LFM3-style convolution decoder",
                  state_reset="fresh per full sequence and every native spinor depth invocation",
                  note="Dominant conv primitive from verified LFM3 mix, not the complete official model. Ratios differ in executed depth and compute, not trainable capacity.")
    return m
