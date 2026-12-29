"""LFM3-style four-layer tri-hybrid cycle with optional native Spinor insert.

Tiny proxy, independently initialized, retains all three official mixer types.
Tied embeddings by default. No pretrained weights or official remote code.
"""
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PINS={"lfm3_reference.py":"b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c",
      "delta_spinor.py":"b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b"}
for filename,digest in PINS.items():
    if hashlib.sha256((HERE/filename).read_bytes()).hexdigest()!=digest:
        raise ValueError(f"source drift: {filename}")

from lfm3_reference import LFM3Block,RMSNorm,parameter_count,OFFICIAL_REVISION
from delta_spinor import base

VARIANTS=("lfm3_mini_trihybrid","lfm3_mini_spinor")
SCHEDULE=("conv","sliding_attention","conv","full_attention")
WINDOW=16
HEADS=4
KV=1
KERNEL=7

class MiniLFM(nn.Module):
    def __init__(self,vocab_size,d,hidden_dim,spinor=False,tied=True,max_seq_len=64):
        super().__init__()
        if d%16 or hidden_dim<1 or vocab_size<4 or max_seq_len<1:
            raise ValueError("invalid dimensions; width multiple16 required for partial RoPE")
        self.vocab_size=vocab_size
        self.max_seq_len=max_seq_len
        self.tied=tied
        self.emb=nn.Embedding(vocab_size,d)
        self.layers=nn.ModuleList(LFM3Block(d,hidden_dim,kind=k,num_heads=HEADS,
            num_kv_heads=KV,window=WINDOW,kernel_size=KERNEL) for k in SCHEDULE)
        self.spinor=base.b.CausalSpinorS2Layer(d,n_spinors=max(4,round(d/5)),mode="1d") if spinor else None
        self.spin_scale=nn.Parameter(torch.tensor(.5)) if spinor else None
        self.norm=RMSNorm(d)
        self.head=nn.Linear(d,vocab_size,bias=False) if not tied else None
        # The official config uses initializer_range=.02. Independent per-name
        # streams preserve bitwise equality of same-shape common projections
        # across both variants despite unequal FFN widths. Native Spinor
        # defaults intentionally retained. Meta instances are count-only.
        if self.emb.weight.device.type!="meta":
            seed=torch.initial_seed()
            for module_name,module in self.named_modules():
                if module_name.startswith("spinor") or not isinstance(module,(nn.Linear,nn.Embedding,nn.Conv1d)):
                    continue
                key=int.from_bytes(hashlib.sha256(module_name.encode()).digest()[:8],"little")
                gen=torch.Generator(device=module.weight.device)
                gen.manual_seed((seed+key)%2**64)
                nn.init.normal_(module.weight,mean=0.,std=.02,generator=gen)
                if getattr(module,"bias",None) is not None:
                    nn.init.zeros_(module.bias)
    def forward(self,x):
        if x.ndim!=2 or not 1<=x.shape[1]<=self.max_seq_len:
            raise ValueError("expected [batch,sequence] within configured context")
        x=self.emb(x)
        for i,layer in enumerate(self.layers):
            x=layer(x)
            # Insert after SWA, before the next conv and full attention.
            # Do not replace any official mixer type with Spinor.
            if i==1 and self.spinor is not None:
                x=x+self.spin_scale*self.spinor(x)
        x=self.norm(x)
        return F.linear(x,self.emb.weight) if self.tied else self.head(x)

def count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def _budget(vocab_size,d,hidden_dim,spinor,tied,max_seq_len=64):
    # Meta construction establishes actual registered counts; not an estimate.
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        return count(MiniLFM(vocab_size,d,hidden_dim,spinor,tied,max_seq_len))

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64,tied=True):
    """Same D and schedule across paired arms, resize all four FFNs uniformly.
    Chooses D by closest feasible baseline FFN ratio to official I/D=3.75.
    Selection checks both model variants can meet budget, independent of arm.
    """
    if name not in VARIANTS or target_params<10000:
        raise ValueError("unknown model or unsupported budget")
    choices=[]
    for d in range(16,193,16):
        f0=_budget(vocab_size,d,1,False,tied,max_seq_len)
        f1=_budget(vocab_size,d,1,True,tied,max_seq_len)
        slope=12*d
        if f1>target_params:
            continue
        widths=[max(1,1+round((target_params-f)/slope)) for f in (f0,f1)]
        sizes=[f+slope*(i-1) for f,i in zip((f0,f1),widths)]
        if max(abs(n/target_params-1) for n in sizes)>.01:
            continue
        # Select width on shared baseline ratio; fixed before dataset access.
        choices.append((abs(widths[0]/d-3.75),d,widths,sizes))
    if not choices:
        raise ValueError("no feasible matched budget")
    _,d,widths,sizes=min(choices,key=lambda z:(z[0],z[1]))
    insert=name==VARIANTS[1];i=widths[int(insert)]
    model=MiniLFM(vocab_size,d,i,insert,tied,max_seq_len)
    p=count(model)
    layer_counts=[count(layer) for layer in model.layers]
    formula=[parameter_count(d,i,k,HEADS,KV,KERNEL) for k in SCHEDULE]
    if p!=sizes[int(insert)] or layer_counts!=formula:
        raise ValueError("parameter-accounting mismatch")
    spinor_params=count(model.spinor)+1 if insert else 0
    if p!=sum(layer_counts)+spinor_params+d+vocab_size*d*(1 if tied else 2):
        raise ValueError("parameter-sum mismatch")
    model.config=dict(variant=name,upstream_pin=base.PIN,lfm3_official_revision=OFFICIAL_REVISION,
        lfm_primitive_source_sha256=PINS["lfm3_reference.py"],vocab_size=vocab_size,
        target_params=target_params,parameters=p,param_delta_pct=100*(p/target_params-1),
        d_model=d,hidden_dim=i,head_dim=d//HEADS,num_attention_heads=HEADS,
        num_key_value_heads=KV,max_seq_len=max_seq_len,tied_embeddings=tied,
        layer_types=list(SCHEDULE),layer_parameter_counts=layer_counts,
        conv_kernel=KERNEL,sliding_window=WINDOW,official_sliding_window=256,
        lfm_weight_init="normal(.02), independent module-name streams; common same-shape weights equal",
        spinor_after_layer=1 if insert else None,spinor_parameters=spinor_params,
        spinor_kind="native_s2_short_ema" if insert else None,
        n_spinors=max(4,round(d/5)) if insert else 0,
        paired_baseline_hidden_dim=widths[0],paired_spinor_hidden_dim=widths[1],
        note="one independently weighted official-pattern tri-hybrid cycle, not full LFM3. "
             "Local window 16; global zero-tail RoPE. FFN width trades capacity for inserted Spinor; "
             "equal params not equal compute. Tied embeddings by default, unlike original R9 byte baselines.")
    return model
