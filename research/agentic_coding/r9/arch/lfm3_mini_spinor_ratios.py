"""Corrected LFM tri-cycle + native Spinor representation-processing ratios.

All arms retain two causal conv, local gated GQA, and global gated GQA.
Three distinct learned native S² transforms, reused across depth cycles.
Parallel9 executes three transformed frames × one three-layer sequence;
consensus and uniform differ only in same-token residual fusion.
"""
from pathlib import Path
import hashlib,torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
PINS={'lfm3_mini.py':'632a461bd461409cb910bc55db9d452dcf6d8f2580b6c4cd99b2f24b81a1aef5',
      'lfm_h_parallel.py':'dddff48363b1b540edbffb1be90beaf2b74d98ebfeaba7753b3f91bcb1af44b4'}
if any(hashlib.sha256((HERE/f).read_bytes()).hexdigest()!=h for f,h in PINS.items()):raise ValueError('corrected LFM or reviewed fusion source drift')
from lfm3_mini import MiniLFM,build_model as build_mini,count,SCHEDULE,WINDOW,HEADS,KV,KERNEL,OFFICIAL_REVISION,base
from lfm_h_parallel import rotate_pairs,agreement_fusion,PHASES,TEMPERATURE

VARIANTS=('lfm3_mini_spinor_3to1','lfm3_mini_spinor_6to1','lfm3_mini_spinor_9to1','lfm3_mini_h_mean','lfm3_mini_h_consensus')

def parse(name):
    if name not in VARIANTS:raise ValueError('unknown ratio family arm')
    return (int(name.rsplit('_',1)[-1][0])//3,None) if 'to1' in name else (1,name.rsplit('_',1)[-1])

class SpinorRepresentationUnit(nn.Module):
    """Independent parameters for each of three transform types; cycles share.
    Native spinor processes causal tokens; global attention stays in LFM shell.
    Returns updated (not additive-only) hidden state. No persistent cache.
    """
    def __init__(self,d,cycles=1,fusion=None):
        super().__init__()
        if d%2 or cycles not in (1,2,3) or fusion not in (None,'mean','consensus') or (fusion is not None and cycles!=1):raise ValueError('invalid representation schedule')
        self.d=d;self.cycles=cycles;self.fusion=fusion;self.k=max(4,round(d/5))
        self.transforms=nn.ModuleList(base.b.CausalSpinorS2Layer(d,self.k,mode='1d') for _ in range(3))
        self.scales=nn.Parameter(torch.full((3,),.5))
    def cycle(self,h):
        for i,t in enumerate(self.transforms):h=h+self.scales[i]*t(h)
        return h
    def branch_deltas(self,h):
        B,T,D=h.shape
        z0=torch.stack([rotate_pairs(h,p) for p in PHASES],dim=1).reshape(B*3,T,D)
        dz=(self.cycle(z0)-z0).reshape(B,3,T,D)
        return torch.stack([rotate_pairs(dz[:,j],-p) for j,p in enumerate(PHASES)],dim=2)
    def forward(self,h):
        if h.ndim!=3 or h.shape[-1]!=self.d:raise ValueError('input shape mismatch')
        if self.fusion is None:
            for _ in range(self.cycles):h=self.cycle(h)
            return h
        update,_,_=agreement_fusion(self.branch_deltas(h),self.fusion)
        return h+update

class SpinorRatioLM(MiniLFM):
    def __init__(self,vocab,d,hidden,cycles,fusion,max_seq_len):
        super().__init__(vocab,d,hidden,spinor=False,tied=True,max_seq_len=max_seq_len)
        # Native defaults intentionally preserved, as in reviewed single insertion.
        self.representation=SpinorRepresentationUnit(d,cycles,fusion)
    def forward(self,x):
        if x.ndim!=2 or not 1<=x.shape[1]<=self.max_seq_len:raise ValueError('invalid input shape or context')
        h=self.emb(x)
        for i,layer in enumerate(self.layers):
            h=layer(h)
            if i==1:h=self.representation(h)
        return F.linear(self.norm(h),self.emb.weight)

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64):
    cycles,fusion=parse(name)
    with torch.random.fork_rng(devices=[]),torch.device('meta'):
        ref=build_mini('lfm3_mini_trihybrid',vocab_size,target_params,max_seq_len)
        d=ref.config['d_model'];baseline_width=ref.config['hidden_dim']
        n1=count(SpinorRatioLM(vocab_size,d,1,cycles,fusion,max_seq_len));n2=count(SpinorRatioLM(vocab_size,d,2,cycles,fusion,max_seq_len))
    slope=n2-n1
    if slope!=12*d or n1>target_params:raise ValueError('corrected ratio budget cannot preserve baseline width D')
    width=max(1,1+round((target_params-n1)/slope));m=SpinorRatioLM(vocab_size,d,width,cycles,fusion,max_seq_len);p=count(m)
    if abs(p/target_params-1)>.01 or p!=n1+(width-1)*slope:raise ValueError('ratio trainable budget mismatch')
    m.config=dict(variant=name,upstream_pin=base.PIN,lfm3_official_revision=OFFICIAL_REVISION,
        vocab_size=vocab_size,target_params=target_params,parameters=p,param_delta_pct=100*(p/target_params-1),
        d_model=d,hidden_dim=width,baseline_hidden_dim=baseline_width,max_seq_len=max_seq_len,tied_embeddings=True,
        layer_types=list(SCHEDULE),layer_parameter_counts=[count(z) for z in m.layers],conv_kernel=KERNEL,
        sliding_window=WINDOW,num_attention_heads=HEADS,num_key_value_heads=KV,
        inserted_after_layer=1,n_spinors=m.representation.k,unique_spinor_transforms=3,spinor_parameters=count(m.representation),
        executed_spinor_stages_per_sample=3*cycles if fusion is None else 9,
        spinor_cycles_per_branch=cycles,branches=1 if fusion is None else 3,branch_fusion=fusion,
        branch_frames_deg=None if fusion is None else [0,120,-120],agreement_temperature=None if fusion is None else TEMPERATURE,
        count_definition='Spinor stages per one four-layer LFM tri-cycle, not per individual LFM layer',
        note='Three independently learned native S2 transforms repeated in serial cycles, or used on three fixed rotated paths. All conv/SWA/global attention retained; equal params/init among these arms but not equal wall time or serial depth; compression of FFN to match pure baseline. No inference about truth from agreement.')
    return m
