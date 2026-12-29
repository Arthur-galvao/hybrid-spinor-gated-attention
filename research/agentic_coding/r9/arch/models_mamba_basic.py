"""Standalone Mamba-style basic causal LM, portable CPU/autograd reference.
No Spinor, geometry, attention/TALA, Delta, MoE or independent FFN.
Uses four independent prenorm gated diagonal-SSM blocks, untied byte head.
Normalized exact ZOH and associative affine doubling as in reviewed SSM lane.
Not official Mamba implementation or native optimized kernel.
"""
from __future__ import annotations
import hashlib
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
import models_mamba as M
REVIEWED_SHA="608a5bfd58edcfd9887aa3ec7e917e6c4fa5ae7979f0c3bd47ddd751cd3770fb"
if hashlib.sha256(Path(M.__file__).read_bytes()).hexdigest()!=REVIEWED_SHA:
    raise ValueError("reviewed SSM source mismatch")
VARIANTS=("mamba_selective_basic",)
N_STATE=4
D_MODEL=80
DEPTH=4
CONV_KERNEL=4
DT_RANK=5


def diagonal_scan(a,b,initial=None):
    """Inclusive s_t=a_t*s_prev+b_t for scalar channel/mode state [B,T,E,N].

    Same affine-doubling recurrence as reviewed models_mamba.associative_scan,
    generalized from three coordinates with a shared retention to independent
    scalar channel retentions. O(T log T) actual work; no product division.
    """
    if a.shape!=b.shape or a.ndim!=4 or a.shape[1]<1:
        raise ValueError("bad affine scalar recurrence shape")
    if a.dtype!=b.dtype or a.device!=b.device:
        raise ValueError("dtype/device mismatch")
    if initial is not None:
        if initial.shape!=b[:,0].shape or initial.dtype!=b.dtype or initial.device!=b.device:
            raise ValueError("bad scalar initial state")
        b=torch.cat((b[:,:1]+a[:,:1]*initial[:,None],b[:,1:]),dim=1)
    step=1
    while step<b.shape[1]:
        aa,bb=a,b
        a=torch.cat((aa[:,:step],aa[:,step:]*aa[:,:-step]),dim=1)
        b=torch.cat((bb[:,:step],bb[:,step:]+aa[:,step:]*bb[:,:-step]),dim=1)
        step*=2
    return b


class DiagonalSelectiveMixer(nn.Module):
    """Simple content-conditioned diagonal SSM with causal conv and SiLU gate.

    Channel-wise dt and decay, input-dependent shared B,C, exact ZOH for
    h'=-λh+λBu. Explicit (conv history, SSM state) is optional; no hidden cache.
    """
    def __init__(self,d_model,d_inner,n_state=N_STATE,dt_rank=DT_RANK):
        super().__init__()
        if min(d_model,d_inner,n_state,dt_rank)<1:raise ValueError("invalid mixer shapes")
        self.d_model=d_model;self.d_inner=d_inner
        self.n_state=n_state;self.dt_rank=dt_rank
        self.in_proj=nn.Linear(d_model,2*d_inner,bias=False)
        self.conv=nn.Conv1d(d_inner,d_inner,CONV_KERNEL,groups=d_inner,bias=True)
        self.dynamic=nn.Linear(d_inner,dt_rank+2*n_state,bias=False)
        self.to_dt=nn.Linear(dt_rank,d_inner,bias=True)
        # Positive rate λ=exp(log_rate), initialized 1..n_state as S4D style.
        self.log_rate=nn.Parameter(torch.arange(1,n_state+1,dtype=torch.float32).log().repeat(d_inner,1))
        self.skip=nn.Parameter(torch.ones(d_inner))
        self.out_proj=nn.Linear(d_inner,d_model,bias=False)
        # Low-rank delta initialization. Initial Δ approximately .025–.2.
        delta=torch.logspace(math.log10(.025),math.log10(.2),d_inner)
        inverse=delta+torch.log(-torch.expm1(-delta))
        with torch.no_grad():self.to_dt.bias.copy_(inverse)

    def recurrence(self,u,delta_low,b,c,initial=None,reset=None):
        """Input-dependent exact normalized discrete SSM; optional history reset."""
        B,T,E=u.shape
        if (E!=self.d_inner or delta_low.shape!=(B,T,self.dt_rank)
            or b.shape!=(B,T,self.n_state) or c.shape!=b.shape):
            raise ValueError("selective coefficient shape mismatch")
        if reset is not None and (reset.shape!=(B,T) or reset.dtype!=torch.bool or reset.device!=u.device):
            raise ValueError("reset must be bool [B,T] on u device")
        # FP32 recurrent reference (supports module.double() for tests). Do not
        # advertise arbitrary full-module half casting or mixed-precision speed.
        dtype=torch.float64 if u.dtype==torch.float64 else torch.float32
        u=u.to(dtype);delta_low=delta_low.to(dtype);b=b.to(dtype);c=c.to(dtype)
        dt=F.softplus(self.to_dt(delta_low))
        rate=self.log_rate.to(dtype).clamp(-8.,6.).exp()
        exponent=-dt.unsqueeze(-1)*rate
        a=exponent.exp()
        gain=-torch.expm1(exponent)
        # Shared dynamic B,C over states; signed values via bounded tanh.
        w=gain*b.tanh().unsqueeze(-2)*u.unsqueeze(-1)
        if reset is not None:a=a.masked_fill(reset[:,:,None,None],0.)
        states=diagonal_scan(a,w,initial)
        out=(states*c.tanh().unsqueeze(-2)).sum(-1)+u*self.skip.to(dtype)
        return out,states[:,-1]

    def forward(self,x,state=None,return_state=False):
        if x.ndim!=3 or x.shape[-1]!=self.d_model or x.shape[1]<1:
            raise ValueError("expected [B,T,D]")
        B,T,_=x.shape
        u,z=self.in_proj(x).chunk(2,dim=-1)
        trans=u.transpose(1,2).contiguous()
        if state is None:
            conv_old=trans.new_zeros((B,self.d_inner,CONV_KERNEL-1))
            ssm_old=None
        else:
            if not isinstance(state,(tuple,list)) or len(state)!=2:raise ValueError("bad explicit mixer state")
            conv_old,ssm_old=state
            if (conv_old.shape!=(B,self.d_inner,CONV_KERNEL-1) or
                conv_old.device!=trans.device or conv_old.dtype!=trans.dtype):
                raise ValueError("bad explicit conv history")
            expected=torch.float64 if u.dtype==torch.float64 else torch.float32
            if (ssm_old.shape!=(B,self.d_inner,self.n_state) or
                ssm_old.device!=u.device or ssm_old.dtype!=expected):
                raise ValueError("bad explicit SSM state")
        conv_in=torch.cat((conv_old,trans),dim=-1)
        u=F.silu(self.conv(conv_in)).transpose(1,2)
        delta_low,b,c=self.dynamic(u).split((self.dt_rank,self.n_state,self.n_state),dim=-1)
        y,ssm_new=self.recurrence(u,delta_low,b,c,initial=ssm_old)
        y=self.out_proj(y.to(z.dtype)*F.silu(z))
        if return_state:return y,(conv_in[:,:,-(CONV_KERNEL-1):].contiguous(),ssm_new)
        return y


class BasicBlock(nn.Module):
    def __init__(self,d,inner):
        super().__init__()
        self.norm=M.BASE.b.RMSNorm(d)
        self.mixer=DiagonalSelectiveMixer(d,inner)
    def forward(self,x):
        return x+self.mixer(self.norm(x))


class BasicMambaLM(nn.Module):
    def __init__(self,vocab,inner):
        super().__init__()
        self.emb=nn.Embedding(vocab,D_MODEL)
        self.blocks=nn.ModuleList(BasicBlock(D_MODEL,inner) for _ in range(DEPTH))
        self.norm=M.BASE.b.RMSNorm(D_MODEL)
        self.lm_head=nn.Linear(D_MODEL,vocab,bias=False)
    def forward(self,x):
        h=self.emb(x)
        for block in self.blocks:h=block(h)
        return self.lm_head(self.norm(h))


def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if (name not in VARIANTS or vocab_size!=260 or target_params!=250000 or
        not isinstance(max_seq_len,int) or max_seq_len<1):
        raise ValueError("first screen only byte V260, target250k, valid context")
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        p1=M.BASE.count_parameters(BasicMambaLM(vocab_size,1))
        p2=M.BASE.count_parameters(BasicMambaLM(vocab_size,2))
    step=p2-p1
    if step<=0 or p1>target_params:raise ValueError("core does not fit budget")
    inner=max(1,1+round((target_params-p1)/step))
    m=BasicMambaLM(vocab_size,inner)
    p=M.BASE.count_parameters(m)
    if p!=sum(q.numel() for q in m.parameters() if q.requires_grad) or abs(p/target_params-1)>.01:
        raise ValueError("parameter budget mismatch")
    m.config=dict(variant=name,source_ref="standalone_mamba_style_normalized_zoh",
        upstream_pin=M.BASE.PIN,reviewed_ssm_source_sha256=REVIEWED_SHA,
        vocab_size=vocab_size,target_params=target_params,parameters=p,d_model=D_MODEL,
        d_inner=inner,n_layers=DEPTH,n_loops=1,tied_embeddings=False,n_spinors=0,n_experts=0,
        ssm_state=N_STATE,dt_rank=DT_RANK,conv_kernel=CONV_KERNEL,max_seq_len=max_seq_len,
        ssm_scan="scalar_affine_doubling_reference",ssm_state_reset="fresh_per_block_call",
        shell="independent_prenorm_residual_ssm_blocks_no_ffn_or_attention")
    return m
