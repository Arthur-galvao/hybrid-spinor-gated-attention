"""LFM-H: three latent frames × three shared Spinor stages, then one LFM block.

Exact serial9:1 trainable tensors; parameter-free agreement vs uniform fusion.
Orthogonal recurrent paths are computational, not epistemic/quantum reasoning.
"""
from pathlib import Path
import hashlib,math,torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PINS={"lfm_spinor.py":"40093a79a9592a97051b2b664ba64b756ba1f4c926b4bd210cf6070389e41d5b",
      "lfm3_reference.py":"b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c"}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if any(sha(HERE/f)!=h for f,h in PINS.items()):raise ValueError("reviewed LFM/Spinor source drift")
from lfm_spinor import SpinorLFMUnit,build_model as build_serial,base

VARIANTS=("lfm_h_consensus","lfm_h_mean")
PHASES=(0,1,-1)
TEMPERATURE=.25


def rotate_pairs(x,phase):
    """Fixed direct product of 2D rotations by phase*120 degrees.
    Inverse is phase -> -phase. Orthogonal, determinant +1; even D required.
    The zero phase returns x itself. All nonzero inputs have distinct frames.
    """
    if x.shape[-1]%2 or phase not in PHASES:raise ValueError("invalid frame")
    if phase==0:return x
    v=x.reshape(*x.shape[:-1],-1,2);a,b=v.unbind(-1)
    c=-.5;s=phase*math.sqrt(3.)*.5
    return torch.stack((c*a-s*b,s*a+c*b),-1).reshape_as(x)


def agreement_fusion(deltas,mode):
    """deltas[B,T,3,D], same-token agreement only; no sequence/batch pooling.
    Average off-diagonal cosine per branch, τ=.25, zero-safe normalization.
    Uniform control computes identical similarity but fixed weights 1/3.
    Return fused delta and diagnostic weights/scores; no claim of correctness.
    """
    if deltas.ndim!=4 or deltas.shape[2]!=3 or mode not in ("consensus","mean"):
        raise ValueError("invalid fusion input")
    z=deltas.float()
    unit=F.normalize(z,dim=-1,eps=1e-6)
    cosine=unit@unit.transpose(-1,-2)
    score=(cosine.sum(-1)-cosine.diagonal(dim1=-2,dim2=-1))/2.
    weights=(score/TEMPERATURE).softmax(-1) if mode=="consensus" else torch.full_like(score,1./3.)
    mixed=(weights.unsqueeze(-1)*z).sum(2).to(deltas.dtype)
    return mixed,weights,score


class ParallelSpinorLFMUnit(SpinorLFMUnit):
    """One shared native Spinor module across three frames, three depth steps
    per frame. B×3 vectorization gives independent lanes; native field starts
    anew at every invocation. One LFM conv decoder after same-token fusion.
    No hidden state or branch cache across calls.
    """
    def __init__(self,d,hidden_dim,mode="consensus",kind="conv"):
        if mode not in ("consensus","mean") or d%2:raise ValueError("invalid branch configuration")
        super().__init__(d,ratio=9,hidden_dim=hidden_dim,kind=kind)
        self.fusion_mode=mode

    def branch_deltas(self,h):
        if h.ndim!=3 or h.shape[-1]!=self.d:raise ValueError("expected [B,T,D]")
        B,T,D=h.shape
        # Independent branch axis folded into batch; no native operation mixes batches.
        start=torch.stack([rotate_pairs(h,p) for p in PHASES],dim=1).reshape(B*3,T,D)
        z=start
        for _ in range(3):z=z+self.spin_scale*self.spin(z)
        delta=(z-start).reshape(B,3,T,D)
        # Inverse transform only residual increments, so zero update gives exact h.
        return torch.stack([rotate_pairs(delta[:,j],-p) for j,p in enumerate(PHASES)],dim=2)

    def forward(self,h):
        delta=self.branch_deltas(h)
        update,_,_=agreement_fusion(delta,self.fusion_mode)
        return self.lfm(h+update)

    @torch.no_grad()
    def diagnostic(self,h,valid_mask=None):
        """Aggregate-only telemetry; optional explicit non-padding [B,T] mask.
        No per-token outputs or raw hidden tensors returned or persisted.
        """
        if valid_mask is None:
            valid_mask=torch.ones(h.shape[:2],dtype=torch.bool,device=h.device)
        if valid_mask.shape!=h.shape[:2] or valid_mask.dtype!=torch.bool or valid_mask.device!=h.device or not valid_mask.any():
            raise ValueError("invalid diagnostic mask")
        delta=self.branch_deltas(h)
        mixed,weights,scores=agreement_fusion(delta,self.fusion_mode)
        z=delta.float()[valid_mask]; weights=weights[valid_mask];scores=scores[valid_mask]
        energy=z.square().sum(-1).mean(-1)
        mean=z.mean(1)
        spread=(z-mean[:,None]).square().sum(-1).mean(-1)/energy.clamp_min(1e-12)
        deviation=(mixed.float()[valid_mask]-mean).norm(dim=-1)/energy.clamp_min(1e-12).sqrt()
        raw=F.normalize(h.float()[valid_mask][:,None]+z,dim=-1,eps=1e-6)
        cos=raw@raw.transpose(-1,-2)
        raw_agreement=(cos.sum(-1)-cos.diagonal(dim1=-2,dim2=-1))/2.
        ties=(weights==weights.max(-1,keepdim=True).values).float()
        selection=(ties/ties.sum(-1,keepdim=True)).mean(0)
        return dict(positions=int(valid_mask.sum()),mean_pair_cosine=float(scores.mean()),
                    mean_raw_state_cosine=float(raw_agreement.mean()),
                    mean_branch_delta_norm=float(z.norm(dim=-1).mean()),
                    mean_branch_delta_variance=float(z.var(dim=1,unbiased=False).mean()),
                    mean_normalized_spread=float(spread.mean()),
                    mean_fusion_deviation=float(deviation.mean()),
                    mean_weight_entropy=float((-(weights*weights.clamp_min(1e-12).log()).sum(-1)).mean()),
                    mean_effective_lanes=float((1/weights.square().sum(-1)).mean()),
                    mean_max_weight=float(weights.max(-1).values.mean()),
                    branch_rms_energy=z.square().mean(dim=(0,2)).sqrt().tolist(),
                    mean_weights=weights.mean(0).tolist(),tie_adjusted_selection=selection.tolist(),
                    zero_energy_positions=int((energy<=1e-12).sum()))


def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if name not in VARIANTS or vocab_size!=260 or target_params!=250000:
        raise ValueError("first screen locked to byte260/250k")
    m=build_serial("spinor_lfm3_9to1",vocab_size,target_params,max_seq_len)
    old=m.unit
    mode="consensus" if name=="lfm_h_consensus" else "mean"
    with torch.random.fork_rng(devices=[]):
        unit=ParallelSpinorLFMUnit(old.d,old.hidden_dim,mode,kind=old.kind)
        unit.load_state_dict(old.state_dict(),strict=True)
    m.unit=unit
    p=base.count_parameters(m)
    if p!=250040 or p!=sum(z.numel() for z in m.parameters() if z.requires_grad):
        raise ValueError("serial9 parameter equality failed")
    m.config=dict(m.config,variant=name,initialization_reference="spinor_lfm3_9to1",
                  fusion_mode=mode,agreement_temperature=TEMPERATURE,
                  branch_frames_deg=[0,120,-120],branch_count=3,spinor_stages_per_branch=3,
                  native_spinor_calls_with_folded_batch=3,executed_spinor_stages_per_sample=9,
                  branch_weight_shared=True,additional_trainable_parameters=0,
                  note="Exact serial9 trainable tensor initialization; 3 independent latent paths ×3 shared S2 updates then one conv LFM, same total executed stages per sample but different batched shape and fusion. Agreement not confidence; no efficiency claim.")
    return m
