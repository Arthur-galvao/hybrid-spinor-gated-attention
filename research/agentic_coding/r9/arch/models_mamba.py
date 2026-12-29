"""Spinor × selective diagonal SSM, CPU/autograd reference (not official Mamba).
Replaces only the Green/EMA field in pinned base_v2 spinor layers. Matched
control moves dt input-dependence from state transition to readout gate.
No external kernels, model data, training or hidden mutable recurrent state.
"""
from __future__ import annotations
import hashlib
import importlib.util
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS=("spinor_ssm_selective","spinor_ssm_read_control")
PINS={
    "models.py":"84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891",
    "upstream/hybrid_attention_benchmark.py":"1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c",
    "upstream/nns.py":"0c6bf41c521c9d5c0bcf284c7f5ac017c2ee50251381e455aa2beec4aafc6567",
    "upstream/nns_v3.py":"9a5c07f436c6c8675a6c223e76f2aa0bfbf037d4f852c3c437f2609ad4fe6ee1",
}
N_STATE=4
def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def _baseline_dir():
    here=Path(__file__).resolve()
    for parent in here.parents:
        for base in (parent/"r2"/"arch",parent/"r1"/"arch",
                     parent/"spinor-r8-recovery"/"research"/"agentic_coding"/"r2"/"arch"):
            if all((base/k).is_file() and _sha(base/k)==v for k,v in PINS.items()):
                return base
    raise FileNotFoundError("pinned R1/R2 baseline arch source not found in sibling repository")
def _load_baseline():
    base=_baseline_dir()
    name="_r9_mamba_pinned_spinor_base"
    module=sys.modules.get(name)
    if module is None:
        spec=importlib.util.spec_from_file_location(name,base/"models.py")
        module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        try:spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    if _sha(Path(module.__file__))!=PINS["models.py"]:
        raise ValueError("imported baseline does not match pin")
    for mod in ("hybrid_attention_benchmark","nns","nns_v3"):
        source=Path(sys.modules[mod].__file__)
        if _sha(source)!=PINS[f"upstream/{mod}.py"]:
            raise ValueError("imported upstream module pin mismatch: "+mod)
    return module
BASE=_load_baseline()


def associative_scan(a,b,initial=None):
    """Inclusive affine recurrence s_t=a_t*s_(t-1)+b_t.

    a[B,T,K,N,1], b[B,T,K,N,3], initial optional [B,K,N,3]. Out [B,T,K,N,3].
    Uses associative doubling, no cumsum division/log singularity. O(log T)
    parallel stages, O(T log T) actual arithmetic and autograd tape.
    """
    if a.ndim!=5 or b.ndim!=5 or a.shape[:-1]!=b.shape[:-1] or a.shape[-1]!=1 or b.shape[-1]!=3 or b.size(1)<1:
        raise ValueError("invalid affine recurrence shape")
    if a.dtype!=b.dtype or a.device!=b.device:raise ValueError("dtype/device mismatch")
    if initial is not None:
        if initial.shape!=b[:,0].shape or initial.dtype!=b.dtype or initial.device!=b.device:raise ValueError("invalid initial state")
        # fold initial into first affine write exactly; all subsequent positions
        # propagate it via scanned transitions (or reset a_t=0).
        b=torch.cat((b[:,:1]+a[:,:1]*initial[:,None],b[:,1:]),dim=1)
    step=1
    while step<b.shape[1]:
        old_a,old_b=a,b
        a=torch.cat((old_a[:,:step],old_a[:,step:]*old_a[:,:-step]),dim=1)
        b=torch.cat((old_b[:,:step],old_b[:,step:]+old_a[:,step:]*old_b[:,:-step]),dim=1)
        step*=2
    return b


class SpinorDiagonalSSM(nn.Module):
    """Input-dependent B,C,dt with stable real diagonal A in spinor coordinates.

    All three axes share state coefficients; input projections on S² need not
    be rotation invariant. Control B,C remain input-dependent, but dt's learned
    content gate instead modulates readout. Both arms have identical parameters.
    """
    def __init__(self,k,n_state=N_STATE,mode="selective"):
        super().__init__()
        if k<1 or n_state<1 or mode not in ("selective","read_control"):
            raise ValueError("invalid selective SSM configuration")
        self.k=k;self.n_state=n_state;self.mode=mode
        # decay rates λ=exp(log_rate)>0, initial timescales spanning 4x.
        self.log_rate=nn.Parameter(torch.linspace(math.log(.25),math.log(1.),n_state).repeat(k,1))
        # Positive step, initially ~0.3–0.8 for varied channels.
        self.dt_bias=nn.Parameter(torch.linspace(-1.,.2,k).unsqueeze(-1))
        # One content projection shared across spin channels. All params active.
        self.content=nn.Linear(3,1+2*n_state)
        nn.init.normal_(self.content.weight,std=.05)
        nn.init.zeros_(self.content.bias)

    def coefficients(self,s,reset=None):
        if s.ndim!=4 or s.shape[2:]!=(self.k,3) or s.size(1)<1:
            raise ValueError("expected nonempty [B,T,K,3] spin directions")
        if reset is not None and (reset.shape!=s.shape[:2] or reset.dtype!=torch.bool or reset.device!=s.device):
            raise ValueError("reset must be bool [B,T] on input device")
        # FP32 recurrence (FP64 accepted for numerical tests), stable positive
        # rates and bounded content projections. This is not Mamba native CUDA.
        dtype=torch.float64 if s.dtype==torch.float64 else torch.float32
        x=s.to(dtype)
        step,b,c=self.content(x).split((1,self.n_state,self.n_state),dim=-1)
        gate=torch.tanh(step)
        prior=self.dt_bias.to(dtype)
        dt=F.softplus(prior+gate) if self.mode=="selective" else F.softplus(prior).expand_as(step)
        # Bound log-rate to keep exp finite; configured initial values strictly
        # inside the bounds; no artificial clamp on valid decay probabilities.
        rate=self.log_rate.to(dtype).clamp(-8.,6.).exp()
        exponent=-dt*rate
        retention=exponent.exp().unsqueeze(-1)
        # Exact ZOH for continuous y'=-λ y+λ B u, not Mamba's approximate ΔB.
        gain=(-torch.expm1(exponent)).unsqueeze(-1)
        # Initialization near constant B/C; nonzero content weights permit grad.
        basis=1/math.sqrt(self.n_state)
        b=(basis+.5*torch.tanh(b)).unsqueeze(-1)
        c=(basis+.5*torch.tanh(c)).unsqueeze(-1)
        write=gain*b*x.unsqueeze(-2)
        if reset is not None:
            # Clear history before applying current write. Reset does not change
            # the current write coefficient (as starting from zero).
            retention=retention.masked_fill(reset[:,:,None,None,None],0.)
        read_gate=1+.5*gate if self.mode=="read_control" else torch.ones_like(gate)
        return retention,write,c,read_gate

    def forward(self,s,reset=None,initial=None,return_state=False):
        a,b,c,g=self.coefficients(s,reset)
        m=associative_scan(a,b,initial=initial)
        y=((m*c).sum(dim=-2)*g).to(s.dtype)
        return (y,m[:,-1]) if return_state else y


class FieldSpinorLayer(BASE.b.CausalSpinorS2Layer):
    """Transplant frozen spinor layer's registered components, replace EMA."""
    def __init__(self,old,mode):
        nn.Module.__init__(self)
        self.d=old.d;self.k=old.k;self.mode=old.mode
        if self.mode!="1d":raise ValueError("causal 1D baseline required")
        self.grid_h=old.grid_h;self.grid_w=old.grid_w
        self.norm=old.norm;self.to_spin=old.to_spin;self.to_field=old.to_field
        self.to_damp=old.to_damp;self.out_proj=old.out_proj;self.local_conv=old.local_conv
        # Old log_decay is intentionally NOT retained (dead parameter).
        self.memory=SpinorDiagonalSSM(self.k,N_STATE,mode=mode)
    def _causal_ema(self,s):
        # Fresh initial memory each layer call, no carry between batch records
        # or recurrent depth iterations. Full LM's existing GQA remains causal.
        return self.memory(s)


def _make(name,vocab,width,d=80,k=16,n_loops=2):
    mode="selective" if name=="spinor_ssm_selective" else "read_control"
    m=BASE._make("spinor",vocab,d,k,n_loops,width,32)
    for attr in ("spin1","spin2","spin3"):
        setattr(m,attr,FieldSpinorLayer(getattr(m,attr),mode))
    return m


def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    """Fixed D80/K16/2 loops, exact iso-parameter FFN width reconciliation."""
    if name not in VARIANTS or vocab_size!=260 or target_params!=250000 or not isinstance(max_seq_len,int) or max_seq_len<1:
        raise ValueError("first screen restricted to byte V260, target250k, valid context")
    d=80;k=16;loops=2
    with torch.random.fork_rng(devices=[]),torch.device("meta"):
        p1=BASE.count_parameters(_make(name,vocab_size,1,d,k,loops))
        p2=BASE.count_parameters(_make(name,vocab_size,2,d,k,loops))
    slope=p2-p1
    if slope<=0 or p1>target_params:raise ValueError("budget cannot fit core")
    width=max(1,1+round((target_params-p1)/slope))
    m=_make(name,vocab_size,width,d,k,loops)
    params=BASE.count_parameters(m)
    if params!=sum(p.numel() for p in m.parameters() if p.requires_grad) or abs(params/target_params-1)>.01:
        raise ValueError("trainable parameter budget mismatch")
    m.config=dict(variant=name,upstream_pin=BASE.PIN,vocab_size=vocab_size,
                  target_params=target_params,parameters=params,d_model=d,n_spinors=k,
                  n_loops=loops,d_exp=width,n_experts=4,max_seq_len=max_seq_len,
                  tied_embeddings=False,ssm_state=N_STATE,
                  ssm_mode="selective" if name.endswith("selective") else "read_control",
                  ssm_scan="affine_doubling_reference",ssm_state_reset="fresh_per_layer_call")
    return m
