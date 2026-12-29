"""R17 matched normalized additive (non-precessional) update control.

Replace ONLY the three native cross-product/LLG-style update equations in
HexODE overwrite. Keep projected triplet normalization and learned field,
local convolution/causal EMA, damping projection, final normalization and
output projection. This is NOT removal of all S² structure.
"""
from pathlib import Path
import hashlib,torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
PINS={'hexode_local_global.py':'a9f04653dca6a7fc2f978b63a2bf1b0dbc3b9f184e72071cf52b5f87c5a8f493',
      'delta_spinor.py':'b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b'}
if any(hashlib.sha256((HERE/f).read_bytes()).hexdigest()!=h for f,h in PINS.items()):raise ValueError('matched source drift')
from hexode_local_global import build_model as build_core,count
from delta_spinor import base
VARIANT='hexode_local_global_overwrite_additive'


def normalized_additive(s,H_eff,alpha):
    """Fixed, untuned Euclidean update with matched triplet normalization.
    .5 field step retains the original outer step coefficient; .25 damping
    prefactor retains the native auxiliary coefficient. Alpha in [0,.3]
    modulates field and state; no cross product or tangent projection.
    Exact cancellation yields zero via the same eps-normalize convention.
    """
    return F.normalize((1.-.25*alpha)*s+.5*(1.+alpha)*H_eff,dim=-1,eps=1e-6)


class NormalizedAdditiveLayer(base.b.CausalSpinorS2Layer):
    """Identical parameter graph and field calculation, only update changed."""
    def fields(self,x):
        B,L,_=x.shape;h=self.norm(x)
        s=F.normalize(self.to_spin(h).view(B,L,self.k,3),dim=-1,eps=1e-6)
        if self.mode!='1d':raise ValueError('only causal 1D mode in matched experiment')
        s_c=s.reshape(B,L,3*self.k).transpose(1,2)
        loc=self.local_conv(s_c)[:,:,:L].transpose(1,2).view(B,L,self.k,3)
        ema=self._causal_ema(s)
        H_eff=self.to_field(h).view(B,L,self.k,3)+loc+ema
        alpha=.3*torch.sigmoid(self.to_damp(h)).unsqueeze(-1)
        return s,H_eff,alpha
    def forward(self,x):
        B,L,_=x.shape;s,H_eff,alpha=self.fields(x)
        return self.out_proj(normalized_additive(s,H_eff,alpha).reshape(B,L,3*self.k))


def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64):
    if name!=VARIANT:raise ValueError('unknown matched normalized additive arm')
    m=build_core('hexode_local_global_overwrite',vocab_size,target_params,max_seq_len)
    p=count(m);old_transforms=list(m.representation.transforms)
    # The original builder is called first, then the exact native state is
    # copied into replacement modules under fork_rng. No changed seed stream.
    with torch.random.fork_rng(devices=[]):
        for i,old in enumerate(old_transforms):
            if type(old) is not base.b.CausalSpinorS2Layer or old.mode!='1d':raise ValueError('native transform topology drift')
            new=NormalizedAdditiveLayer(old.d,old.k,mode='1d').to(device=old.to_spin.weight.device,dtype=old.to_spin.weight.dtype)
            new.load_state_dict(old.state_dict(),strict=True)
            m.representation.transforms[i]=new
    if count(m)!=p or p!=250096:raise ValueError('exact matched parameter budget failed')
    m.config=dict(m.config,variant=name,initialization_reference='hexode_local_global_overwrite',
        representation_update='normalized additive non-precessional',native_cross_product_update=False,
        native_triplet_normalization_retained=True,unique_representation_transforms=3,
        executed_representation_stages_per_sample=3,executed_native_rotation_stages_per_sample=0,
        representation_stage_parameters=count(m.representation),
        update_equation='normalize((1-.25*alpha)*s + .5*(1+alpha)*H_eff), alpha=.3*sigmoid(damp(h))',
        note='Same seeded tensors, three representation stages and eight LFM invocations. S2 normalization, field projections/EMA/K3, damping and output projections retained. Compare exact LLG-style cross/precession update bundle vs fixed normalized direct additive field; radial response and field gain differ, not isolated removal of all geometry. No change to overwrite A/B routing, attention or decoder. Fewer elementwise cross operations; no iso-FLOPs or clock claim.')
    return m
