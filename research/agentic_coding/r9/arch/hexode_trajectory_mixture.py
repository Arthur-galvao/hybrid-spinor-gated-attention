"""R18 fixed K=3 phase-conjugated native HexODE trajectories; shared graph."""
from pathlib import Path
import hashlib,math,torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
PINS={'hexode_local_global.py':'a9f04653dca6a7fc2f978b63a2bf1b0dbc3b9f184e72071cf52b5f87c5a8f493',
      'lfm_h_parallel.py':'dddff48363b1b540edbffb1be90beaf2b74d98ebfeaba7753b3f91bcb1af44b4'}
if any(hashlib.sha256((HERE/f).read_bytes()).hexdigest()!=h for f,h in PINS.items()):raise ValueError('native/rotation source drift')
from hexode_local_global import build_model as build_core,PASSES,count
from lfm_h_parallel import rotate_pairs,PHASES
NAMES=('hexode_trajectory_mean_ce','hexode_trajectory_mix_nll')
K=3

class TrajectoryLM(nn.Module):
    """One shared representation, three conjugate paths, one shared tied head.
    The batch dimension is folded B*K, no inter-lane state interaction."""
    def __init__(self,core):
        super().__init__();self.core=core;self.max_seq_len=core.max_seq_len
        self.config=dict(core.config,variant='hexode_trajectory_k3_shared',trajectory_phases_deg=[0,120,-120],trajectory_count=K,
            shared_representation=True,shared_recurrence=True,shared_tied_coda=True,executed_lfm_layers_per_sample=24,
            executed_spinor_stages_per_sample=3,phase_conjugation='rotate bounded native source once per path, inverse rotate final B before coda',
            note='Same exact graph, phases, parameters and shapes for objective arms; 3x per-token recurrence/coda lanes versus R17, no R17 cost comparison or inference gain claim.')
    def forward(self,x):
        if x.ndim!=2 or not 1<=x.shape[1]<=self.max_seq_len:raise ValueError('invalid context')
        _,_,u=self.core.initial_states(x)
        B,T,D=u.shape
        u=torch.stack([rotate_pairs(u,p) for p in PHASES],dim=1).reshape(B*K,T,D)
        a=b=u
        for _ in range(PASSES):a,b=self.core.step(a,b,u)
        b=b.reshape(B,K,T,D)
        b=torch.stack([rotate_pairs(b[:,j],-p) for j,p in enumerate(PHASES)],dim=1)
        return F.linear(self.core.norm(b),self.core.emb.weight)

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64):
    if name not in NAMES:raise ValueError('unknown R18 objective arm')
    m=TrajectoryLM(build_core('hexode_local_global_overwrite',vocab_size,target_params,max_seq_len))
    if count(m)!=250096:raise ValueError('parameter drift')
    return m

def log_probabilities(logits):
    if logits.ndim!=4 or logits.shape[1]<1:raise ValueError('expected [B,K,T,V]')
    return logits.float().log_softmax(dim=-1)

def mixture_log_probs(logits):
    logp=log_probabilities(logits)
    return torch.logsumexp(logp,dim=1)-math.log(logits.shape[1])

def objective_terms(logits,y):
    logp=log_probabilities(logits)
    if y.shape!=logits.shape[:1]+logits.shape[2:3]:raise ValueError('target shape')
    gold=logp.gather(-1,y[:,None,:,None].expand(-1,logits.shape[1],-1,-1)).squeeze(-1)
    mean=-gold.mean()
    mix=-(torch.logsumexp(gold,dim=1)-math.log(logits.shape[1])).mean()
    return mean,mix,logp,gold

@torch.no_grad()
def diagnostics(logp,gold):
    k=gold.shape[1]
    rlog=gold.log_softmax(dim=1);r=rlog.exp()
    ent=-(r*rlog).sum(1);mean_entropy=float(ent.mean())
    pmean=torch.logsumexp(logp,dim=1)-math.log(k)
    jsd=(logp.exp()*(logp-pmean[:,None])).sum(-1).mean()
    jgap=(torch.logsumexp(gold,dim=1)-math.log(k)-gold.mean(1)).mean()
    return {'jensen_gap_nats':float(jgap),'responsibility_entropy_nats':mean_entropy,
            'normalized_responsibility_entropy':mean_entropy/math.log(k) if k>1 else 1.,
            'mean_effective_k':float(ent.exp().mean()),'mean_max_responsibility':float(r.max(1).values.mean()),
            'mean_min_responsibility':float(r.min(1).values.mean()),'predictive_jsd_nats':float(jsd)}
