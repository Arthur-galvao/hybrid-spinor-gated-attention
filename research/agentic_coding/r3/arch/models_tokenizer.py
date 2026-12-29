"""Isolated tokenizer-capacity comparator: tied vs upstream untied LM head.

Both reconcile unique registered weight count at each vocabulary/target.
A fixed readout multiplier matches initial marginal head variance with the
original nn.Linear (embedding weights upstream are N(0,1), head uniform).
Not a claim tying alone wins; matched total budget reallocates FFN capacity.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from . import models as r1
from . import models_r3 as r3

VARIANTS=("transformer_tied","transformer_untied")

class ScaledTiedHead(nn.Module):
    def __init__(self,embedding):
        super().__init__()
        self.weight=embedding.weight
        self.scale=1.0/math.sqrt(3*embedding.embedding_dim)
    def forward(self,x):
        return F.linear(x,self.weight)*self.scale


def _make(name,vocab,d,k,n_loops,width,window):
    m=r1._make("transformer",vocab,d,k,n_loops,width,window)
    if name=="transformer_tied":
        m.lm_head=ScaledTiedHead(m.emb)
    return m


def build_model(name,vocab_size,target_params=250000,max_seq_len=256,*,
                n_loops=2,window=32,d_model=None):
    if name not in VARIANTS:
        return r3.build_model(name,vocab_size,target_params,max_seq_len,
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
    tied=name=="transformer_tied"
    m.config=dict(variant=name,upstream_pin=r1.PIN,vocab_size=vocab_size,
                  target_params=target_params,parameters=p,param_delta_pct=100*(p/target_params-1),
                  d_model=d,n_spinors=k,n_loops=n_loops,d_exp=width,n_experts=4,
                  max_seq_len=max_seq_len,window=None,tied_embeddings=tied,
                  unique_vocab_weights=vocab_size*d*(1 if tied else 2),
                  head_scale=m.lm_head.scale if tied else 1.0)
    return m
