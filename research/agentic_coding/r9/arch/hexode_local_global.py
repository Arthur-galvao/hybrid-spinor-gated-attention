"""HexODE-inspired separated local/global latent state versus overwrite.

No game board, solver, pretrained weights or imported HexODE code. Causal
language model implementing a tiny finite, damped triangular state map.
HexODE monograph's ExactXAXB retained A->A and B->B; RuleB instead fed B
into A. We test this routing contrast at identical parameter/step budgets.
"""
from pathlib import Path
import hashlib,torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
RATIO_PIN='4e164ccdb0572fbe8bb00fe87bf19e0842d4216adb1704c72f1763461ee9e911'
if hashlib.sha256((HERE/'lfm3_mini_spinor_ratios.py').read_bytes()).hexdigest()!=RATIO_PIN:raise ValueError('ratio family source drift')
from lfm3_mini_spinor_ratios import SpinorRatioLM,build_model as build_ratio,count

HEXODE_COMMIT='e62e94ab0b183ff630d902e62c436748659ec076'
HEXODE_MONOGRAPH_BLOB='fc389007c66df17434bdcd56ecdacaa832551848'
VARIANTS=('hexode_local_global_separate','hexode_local_global_overwrite')
PASSES=2
DAMP=.5

def bounded(x):
    """Per-token smooth RMS bound <1. No norm across positions or samples."""
    z=x.float();return (z*torch.rsqrt(1+z.square().mean(-1,keepdim=True))).to(x.dtype)

class HexLocalGlobalLM(SpinorRatioLM):
    def __init__(self,vocab,d,hidden,max_seq_len,mode):
        if mode not in ('separate','overwrite'):raise ValueError('invalid state routing')
        super().__init__(vocab,d,hidden,cycles=1,fusion=None,max_seq_len=max_seq_len)
        self.routing=mode
    def initial_states(self,x):
        # Three independent native representation transforms, executed once.
        u=bounded(self.representation(self.emb(x)))
        return u,u,u
    def step(self,a,b,u):
        """Fixed triangular update in candidate; opposite-subspace overwrite control.
        Every layer used, identical ops and shape except chosen previous local state.
        Both streams use own untied C/attention operators, tied only over depth.
        """
        local=a if self.routing=='separate' else b
        an=bounded(self.layers[1](self.layers[0](.5*(local+u))))
        an=(1-DAMP)*local+DAMP*an
        bn=bounded(self.layers[3](self.layers[2](.5*(b+an))))
        bn=(1-DAMP)*b+DAMP*bn
        return an,bn
    def forward(self,x):
        if x.ndim!=2 or not 1<=x.shape[1]<=self.max_seq_len:raise ValueError('invalid input shape or context')
        a,b,u=self.initial_states(x)
        for _ in range(PASSES):a,b=self.step(a,b,u)
        return F.linear(self.norm(b),self.emb.weight)


def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64):
    if name not in VARIANTS:raise ValueError('unknown HexODE-inspired arm')
    with torch.random.fork_rng(devices=[]),torch.device('meta'):
        prior=build_ratio('lfm3_mini_spinor_3to1',vocab_size,target_params,max_seq_len)
        cfg=prior.config
    m=HexLocalGlobalLM(vocab_size,cfg['d_model'],cfg['hidden_dim'],max_seq_len,name.rsplit('_',1)[-1]);p=count(m)
    if p!=cfg['parameters'] or abs(p/target_params-1)>.01:raise ValueError('exact matched budget failed')
    m.config=dict(cfg,variant=name,hexode_commit=HEXODE_COMMIT,hexode_monograph_blob=HEXODE_MONOGRAPH_BLOB,
        state_routing=m.routing,depth_passes=PASSES,damping=DAMP,executed_lfm_layers_per_sample=PASSES*4,
        executed_spinor_stages_per_sample=3,inserted_after_layer=None,count_definition='three representation stages once, eight LFM layer invocations per full forward',spinor_placement='representation seed before both local/global stages',
        local_stage=['conv','sliding_attention'],global_stage=['conv','full_attention'],
        state_reset='A=B=u for each full causal sequence; no cross-sequence warm state',
        recurrence='u=RMSbounded(Spinor3(embedding)); q=A or B; A_next=(q+RMSbounded(local((q+u)/2)))/2; B_next=(B+RMSbounded(global((B+A_next)/2)))/2',
        note='Inspired by source ExactXAXB vs RuleB state routing, not a reproduction; bounded RMS state does not imply contractivity. Two shared depth passes, no game/geometry/quantization/solver. Both variants equal exact parameter initialization and executed layer shapes; no claim equal clock.')
    return m
