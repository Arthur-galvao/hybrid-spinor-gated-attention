"""Minimal opt-in fix for pinned dense Experts mixed-dtype scatter.

Under autocast, router weights may be BF16 while residual x and gate are FP32.
torch.scatter requires source and destination dtype equality. Preserve the
gate's original x dtype and routing softmax result, cast only scatter source.
CPU autocast validation is not a ROCm or GPU compatibility claim.
"""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
FAMILY=Path(__file__).resolve().parents[1]
R1=FAMILY.parent/('r1' if (FAMILY.parent/'r1').is_dir() else 'spinor-r1')
sys.path.insert(0,str(R1/'arch'))
sys.path.insert(0,str(R1/'arch'/'upstream'))
from nns import Experts

class AutocastSafeExperts(Experts):
 def forward(self,x):
    weights,idx=self.router(x).topk(2,dim=-1)
    gate=torch.zeros_like(x[...,:self.n_experts])
    gate=gate.scatter(-1,idx,weights.softmax(-1).to(gate.dtype))
    flat=x.flatten(0,1)
    z=F.silu(flat@self.w_gate)*(flat@self.w_up)
    y=(z@self.w_down).transpose(0,1)
    return (y*gate.flatten(0,1).unsqueeze(-1)).sum(1).view_as(x)

def enable_safe_scatter(model):
    n=0
    for module in model.modules():
        if type(module) is Experts:
            module.__class__=AutocastSafeExperts;n+=1
    if not n:raise ValueError('no pinned dense Experts found')
    return n

from nns_v3 import CellsV3
class AutocastSafeCells(CellsV3):
    def forward(self,layer,x,state,layer_idx):
        if not torch.is_autocast_enabled(x.device.type):
            return CellsV3.forward(self,layer,x,state,layer_idx)
        # This optional path supports standard AMP with FP32 parameter storage.
        if self.origin.dtype!=torch.float32:
            raise ValueError('mixed precision safe cell expects FP32 stored weights')
        with torch.autocast(device_type=x.device.type,enabled=False):
            return CellsV3.forward(self,layer,x.float(),None if state is None else state.float(),layer_idx)

def enable_amp_reference(model):
    experts=enable_safe_scatter(model);cells=0
    for module in model.modules():
        if type(module) is CellsV3:
            module.__class__=AutocastSafeCells;cells+=1
    return experts,cells
