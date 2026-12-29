"""Hybrid of user's parallel Spinor H idea and separated A/B state routing.

Matched serial9 reference versus 3 parallel frames × 3 independent learned
native transforms. Same exact parameters/initializer, same nine executions
per sample, identical downstream separated local/global two-pass state map.
No assertion of independent reasoning, quality, equivalent clock or physics.
"""
from pathlib import Path
import hashlib,torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
CORE_PIN='a9f04653dca6a7fc2f978b63a2bf1b0dbc3b9f184e72071cf52b5f87c5a8f493'
if hashlib.sha256((HERE/'hexode_local_global.py').read_bytes()).hexdigest()!=CORE_PIN:raise ValueError('matched HexODE-inspired source drift')
from hexode_local_global import build_model as core,count
from lfm_h_parallel import agreement_fusion
VARIANTS=('hexode_h_serial9','hexode_h_consensus')

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64):
    if name not in VARIANTS:raise ValueError('unknown merged architecture arm')
    m=core('hexode_local_global_separate',vocab_size,target_params,max_seq_len)
    r=m.representation;p=count(m)
    parallel=name=='hexode_h_consensus'
    r.cycles=1 if parallel else 3
    r.fusion='consensus' if parallel else None
    if count(m)!=p:raise ValueError('unexpected parameter change')
    m.config=dict(m.config,variant=name,initialization_reference='hexode_local_global_separate',
        executed_spinor_stages_per_sample=9,spinor_cycles_per_branch=r.cycles,branches=3 if parallel else 1,
        branch_fusion=r.fusion,branch_frames_deg=[0,120,-120] if parallel else None,agreement_temperature=.25 if parallel else None,
        native_spinor_module_calls=3 if parallel else 9,
        count_definition='nine representation-transform executions per sample, then eight LFM layer invocations',
        note='Bundle parallel path+consensus versus serial9, same three independent module weight sets and full state initialization, same downstream separated A/B local/global two-pass recurrence. Stage execution counts match, batch shapes and serial depth do not; no claim that agreement is correctness or confidence. No board physics, universal contraction or clock equivalence.')
    return m

@torch.no_grad()
def latent_diagnostics(model,x):
    """Synthetic aggregate-only residual spread, no raw activations returned.
    Same-token unrotated residual differences from branch origin, not semantics.
    This function is not a ranking metric and does not change model state.
    """
    r=model.representation;h=model.emb(x);z=r.branch_deltas(h).float();mix,w,s=agreement_fusion(z,'consensus');mean=z.mean(2);energy=z.square().sum(-1).mean(-1)
    spread=(z-mean[:,:,None]).square().sum(-1).mean(-1)/energy.clamp_min(1e-12)
    deviation=(mix-mean).norm(dim=-1)/energy.clamp_min(1e-12).sqrt()
    return dict(positions=x.numel(),mean_pair_cosine=float(s.mean()),mean_normalized_spread=float(spread.mean()),
        mean_effective_lanes=float((1/w.square().sum(-1)).mean()),mean_max_weight=float(w.max(-1).values.mean()),
        mean_fusion_deviation=float(deviation.mean()),zero_energy_positions=int((energy<=1e-12).sum()))
