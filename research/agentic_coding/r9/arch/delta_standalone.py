"""R9 pure scalar Gated DeltaNet-style causal decoder reference.
Two independent memory/FFN blocks, no Spinor/attention/TALA/recurrence-over-depth.
Known recurrence, diagnostic iso-parameter control, not an official GDN model.
"""
import hashlib
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PARENT_SHA="b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b"
FFN_SHA="1dc2f0cb336f4176c0b245d01c9615c8124776e04a4313d734db3b67d2d5db0d"
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
if sha(HERE/"delta_spinor.py")!=PARENT_SHA:raise ValueError("controller source drift")
sys.path.insert(0,str(HERE))
import delta_spinor as controller
if Path(controller.__file__).resolve()!=HERE/"delta_spinor.py":raise ValueError("incorrect controller")
if sha(controller.R2/"models_r2.py")!=FFN_SHA:raise ValueError("pinned FFN source drift")
from arch import models_r2
if Path(models_r2.__file__).resolve()!=controller.R2/"models_r2.py":raise ValueError("incorrect FFN module")
DenseFFN=models_r2.DenseFFN
VARIANTS=("standalone_gdn_tied",)

class ScalarGatedMemory(controller.DecoupledMemory):
    """Scalar alpha and beta per head, tied erase/write; all inherited
    projection tensors used through reductions, no channel-wise decay.
    """
    def __init__(self,d):
        super().__init__(d,"tied")

    def forward_with_state(self,x,state=None):
        B,T,_=x.shape;h=self.norm(x)
        q=F.normalize(self.wq(h).reshape(B,T,self.heads,self.dk).float(),dim=-1,eps=1e-6)
        k=F.normalize(self.wk(h).reshape(B,T,self.heads,self.dk).float(),dim=-1,eps=1e-6)
        v=self.wv(h).reshape(B,T,self.heads,self.dv).float()
        alpha=self.alpha(h).reshape(B,T,self.heads,self.dk).float().mean(-1,keepdim=True).sigmoid().expand_as(k)
        e=self.erase(h).reshape(B,T,self.heads,self.dk).float()
        w=self.write(h).reshape(B,T,self.heads,self.dv).float()
        beta=((e.mean(-1,keepdim=True)+w.mean(-1,keepdim=True))*0.5).sigmoid()
        y,state=controller.matrix_memory(q,k,v,alpha,beta.expand_as(k),beta.expand_as(v),state)
        y=y.reshape(B,T,self.heads*self.dv).to(h.dtype)
        return self.wo(y*self.out_gate(h).sigmoid()),state

class Block(nn.Module):
    def __init__(self,d,width):
        super().__init__()
        self.memory=ScalarGatedMemory(d)
        self.ffn_norm=controller.base.b.RMSNorm(d)
        self.ffn=DenseFFN(d,width)
    def forward(self,h):
        h=h+self.memory(h)
        return h+self.ffn(self.ffn_norm(h))

class PureGDN(nn.Module):
    def __init__(self,vocab,d,width,max_seq_len):
        super().__init__()
        self.max_seq_len=max_seq_len
        self.emb=nn.Embedding(vocab,d)
        self.blocks=nn.ModuleList([Block(d,width) for _ in range(2)])
        self.coda_norm=controller.base.b.RMSNorm(d)
        self.lm_head=nn.Linear(d,vocab,bias=False)
    def forward(self,x):
        if x.ndim!=2 or x.shape[1]<1 or x.shape[1]>self.max_seq_len:raise ValueError("sequence length outside protocol")
        h=self.emb(x)
        for layer in self.blocks:h=layer(h)
        return self.lm_head(self.coda_norm(h))

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if name not in VARIANTS or vocab_size!=260 or target_params<1 or max_seq_len<1:raise ValueError("unsupported model/budget")
    d=max(16,min(1536,round(80*math.sqrt(target_params/250000)/8)*8))
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        while True:
            n1=sum(p.numel() for p in PureGDN(vocab_size,d,1,max_seq_len).parameters())
            n2=sum(p.numel() for p in PureGDN(vocab_size,d,2,max_seq_len).parameters())
            if n1<=target_params:break
            if d<=16:raise ValueError("target below model overhead")
            d-=8
        increment=n2-n1
        if increment!=6*d:raise ValueError("unexpected width accounting")
        width=max(1,1+round((target_params-n1)/increment))
    model=PureGDN(vocab_size,d,width,max_seq_len)
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if abs(n/target_params-1)>.01:raise ValueError("1 percent budget failed")
    m=model.blocks[0].memory;H,V,K=m.heads,m.dv,m.dk
    mem_params=sum(p.numel() for p in m.parameters())
    expected=2*vocab_size*d+2*(mem_params+d+3*d*width)+d
    if n!=expected:raise ValueError("parameter accounting mismatch")
    model.config=dict(variant=name,upstream_pin=controller.base.PIN,vocab_size=vocab_size,target_params=target_params,
        parameters=n,param_delta_pct=100*(n/target_params-1),d_model=d,n_layers=2,n_loops=1,
        ffn_width=width,n_experts=0,n_spinors=0,max_seq_len=max_seq_len,tied_embeddings=False,
        topology="two independent pre-normalized memory+SwiGLU blocks, scalar GDN alpha/beta; no attention/TALA/Spinor",
        head_half_lives=list(controller.HALF_LIVES),memory_state_shape=[H,V,K],
        memory_layer_parameters=mem_params,memory_state_bytes_fp32_per_sequence_per_layer=4*H*V*K,
        memory_state_bytes_fp32_per_sequence_two_layers=2*4*H*V*K,
        memory_projection_macs_per_token_per_layer=4*d*H*(K+V),
        memory_recurrence_mult_per_token_per_layer=H*(4*V*K+K+V),
        memory_recurrence_addsub_per_token_per_layer=H*(3*V*K-V),
        ffn_macs_per_token_per_layer=3*d*width,
        decoder_plus_logits_macs_per_token=2*(4*d*H*(K+V)+3*d*width)+d*vocab_size,
        compute_note="Reference forward linear projections + recurrence counts only. Excludes gate means/nonlinearities/norms/output gating/adds/activation/backward. FP32 memory estimate per sequence covers two explicit layer matrices; implementation resets per full forward, no streaming KV/cache, measured GPU or speed claim. Not iso-FLOPs to Spinor mixture; independent layers vs shared depth loops and dense vs MoE FFN differ.",
        source_pins={**controller.PINS,"delta_spinor.py":PARENT_SHA,"models_r2.py":FFN_SHA},implementation_sha256=sha(__file__))
    return model
