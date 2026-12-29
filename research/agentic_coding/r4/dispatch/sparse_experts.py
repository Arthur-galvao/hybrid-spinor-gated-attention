"""Opt-in reuse of the pinned upstream sparse top-k implementation.

The benchmark's Experts subclass overrides the sparse implementation and
computes all experts for static graph shape. This intervention restores the
already existing upstream dispatch without changing weights or router.
Nothing here claims a novel routing architecture or measured speedup.
"""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
FAMILY=HERE.parent
R1=(FAMILY.parent/'r1') if (FAMILY.parent/'r1').is_dir() else (FAMILY.parent/'spinor-r1')
sys.path.insert(0,str(R1/'arch'))
from models import build_model,count_parameters
from nns import Experts
from hybrid_attention_benchmark import CompactMoEFFN

class SparseExperts(Experts):
    def forward(self,x):
        # Same top-2 contract as Experts (which hardcodes 2).
        if self.top_k!=2: raise ValueError('dense reference only supports top-2')
        return CompactMoEFFN.forward(self,x)

def restore_sparse(model):
    """Replace only Experts instances; preserve state_dict names and Parameter objects.

    No model-level streaming/compilation guarantee: data-dependent nonzero and
    expert loop can cause GPU synchronization/shape churn. Do not automatically
    promote or use for non-finite inputs (dense evaluates inactive experts).
    """
    count=0
    for module in model.modules():
        if type(module) is Experts:
            module.__class__=SparseExperts
            count+=1
    if not count:raise ValueError('no override Experts found')
    return count

def theoretical_expert_matmul_flops(tokens,d,d_exp,n_experts=4,top_k=2):
    if min(tokens,d,d_exp,n_experts,top_k)<1 or top_k>n_experts:raise ValueError('shape')
    # SwiGLU gate/up and down, convention 2 FLOPs per multiply-add.
    return {'dense':6*tokens*d*d_exp*n_experts,'sparse':6*tokens*d*d_exp*top_k}
