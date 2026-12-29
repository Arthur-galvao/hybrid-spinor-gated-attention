"""R9 isolated Spinor geometry and attention-free recurrence controls.

Same exact base_v2 tensor graph, parameters and seeded initial state_dict.
No new weights; do not use this as proof of novelty or efficient kernels.
"""
from pathlib import Path
import sys,torch
from torch.nn import functional as F

R2=Path(__file__).resolve().parents[2]/"r2"
sys.path.insert(0,str(R2/"arch"))
import models as r1
b=r1.b
VARIANTS=("spinor_no_global","spinor_tangent")


def normalized_gated_ema(q,k,v):
    """Input-gated causal normalized EMA of values (no pairwise scores).
    q,k,v shape B,T,H,Dh, FP32 arithmetic and per-call zero state.
    m_t=a_t m_(t-1)+(1-a_t)v_t; z_t=a_t z_(t-1)+(1-a_t).
    Normalizing mass removes startup attenuation and keeps the read a
    weighted average; 2*sigmoid(q) is a centered elementwise read gate.
    Parallel doubling reference: O(T log T) work, not a fused scan.
    """
    if q.shape!=k.shape or q.shape!=v.shape or q.ndim!=4 or q.shape[1]<1:
        raise ValueError("incompatible recurrent inputs")
    with torch.autocast(device_type=q.device.type,enabled=False):
        a=k.float().sigmoid()
        w=1-a
        m=r1.selective_scan(a,w*v.float())
        z=r1.selective_scan(a,w)
        y=2*q.float().sigmoid()*m/z.clamp_min(1e-6)
    return y.to(v.dtype)


class RecurrentGQA(b.StandardGQA):
    """Replace only pairwise attention operation, keep GQA projections/RoPE."""
    def forward(self,x,base_latent=None):
        B,L,_=x.shape
        h=self.norm(x)
        q=b.apply_partial_rope(self.wq(h).view(B,L,self.n_heads,self.dh).transpose(1,2),self.dh)
        k=b.apply_partial_rope(self.wk(h).view(B,L,self.n_kv_heads,self.dh).transpose(1,2),self.dh)
        v=self.wv(h).view(B,L,self.n_kv_heads,self.dh).transpose(1,2)
        rep=self.n_heads//self.n_kv_heads
        k,v=k.repeat_interleave(rep,1),v.repeat_interleave(rep,1)
        y=normalized_gated_ema(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
        return self.wo(y.reshape(B,L,self.n_heads*self.dh))


class RecurrentTALA(b.GatedTALA):
    """Reuse base/stage latents, QK norm, RoPE, output gate and all weights."""
    def forward(self,x,base_latent):
        B,L,_=x.shape
        h=self.norm(x);s=self.to_stage(h)
        q=self.q_norm(self.wq(h).view(B,L,self.n_heads,self.dh).transpose(1,2))
        k=self.k_norm((self.wb_k(base_latent)+self.ws_k(s)).view(B,L,self.n_heads,self.dh).transpose(1,2))
        v=(self.wb_v(base_latent)+self.ws_v(s)).view(B,L,self.n_heads,self.dh).transpose(1,2)
        q=b.apply_partial_rope(q,self.rope_dim);k=b.apply_partial_rope(k,self.rope_dim)
        y=normalized_gated_ema(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
        return self.wo(y.reshape(B,L,self.n_heads*self.dh)*self.wg(h).sigmoid())


def direct_tangent_step(s,H,alpha):
    """Remove cross-product rotation while matching tangent increment magnitude.
    Original u=-.5(s×H)-.75 alpha (s×(s×H)).
    For r=||s||>0, P_s H = H-(s·H)s/r². The two original terms are orthogonal,
    of lengths .5*r||P_s H|| and .75*alpha*r²||P_s H||.
    Direct step has the same combined magnitude but points along P_s H.
    Tiny r² guard is deliberate; exact arithmetic equivalence is conditional.
    """
    r=torch.linalg.vector_norm(s,dim=-1,keepdim=True)
    tangent=H-(s*H).sum(-1,keepdim=True)*s/r.square().clamp_min(1e-12)
    scale=r*torch.sqrt(0.25+(0.75*alpha*r).square())
    return scale*tangent


class TangentSpinorLayer(b.CausalSpinorS2Layer):
    """Identical fields, damping, normalization and params; only update direction."""
    def forward(self,x):
        if self.mode!="1d":raise ValueError("causal 1D-only geometry ablation")
        B,L,_=x.shape
        h=self.norm(x)
        s=F.normalize(self.to_spin(h).view(B,L,self.k,3),dim=-1,eps=1e-6)
        loc=self.local_conv(s.reshape(B,L,3*self.k).transpose(1,2))[:,:,:L]
        loc=loc.transpose(1,2).view(B,L,self.k,3)
        H=self.to_field(h).view(B,L,self.k,3)+loc+self._causal_ema(s)
        alpha=0.3*self.to_damp(h).sigmoid().unsqueeze(-1)
        out=F.normalize(s+direct_tangent_step(s,H,alpha),dim=-1,eps=1e-6)
        return self.out_proj(out.reshape(B,L,3*self.k))


def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if name not in VARIANTS:raise ValueError("unknown geometry ablation")
    if vocab_size!=260 or target_params!=250000:
        raise ValueError("R9 geometry screen locked to byte260/250k")
    m=r1.build_model("spinor",vocab_size,target_params,max_seq_len)
    # Replacements are constructed inside fork_rng: same global RNG trajectory
    # as base model, and copied parameters are exact, not reinitialized.
    with torch.random.fork_rng(devices=[]):
        if name=="spinor_no_global":
            for attr in ("pre","post"):
                old=getattr(m,attr)
                new=RecurrentGQA(old.d,old.n_heads,old.n_kv_heads,causal=True)
                new.load_state_dict(old.state_dict(),strict=True);setattr(m,attr,new)
            old=m.attn
            new=RecurrentTALA(old.d,old.d_base,old.d_stage,old.n_heads,causal=True)
            new.load_state_dict(old.state_dict(),strict=True);m.attn=new
        else:
            for attr in ("spin1","spin2","spin3"):
                old=getattr(m,attr)
                new=TangentSpinorLayer(old.d,old.k,mode="1d")
                new.load_state_dict(old.state_dict(),strict=True);setattr(m,attr,new)
    m.config=dict(m.config,variant=name,
                  geometry="direct_tangent" if name=="spinor_tangent" else "original_S2",
                  context_mixer="normalized_gated_ema_all" if name=="spinor_no_global" else "original_TALA+GQA")
    if r1.count_parameters(m)!=249692:raise ValueError("unexpected matched parameter budget")
    return m
