"""Diagram-aligned NNT pass grids of independent LFM-Spinor hybrid cells.

One square = one H macrocell. Two full 2x2 NNT grids with peer-readout
messages vs one single 2x4 NNT grid. Same eight H tensors, same two passes,
unit RMS after every cell, input reinjected at every pass, top mean readout.
No extra attention or trainable communication; no state shared across rows.
"""
from pathlib import Path
import hashlib
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
MACRO_PIN='40093a79a9592a97051b2b664ba64b756ba1f4c926b4bd210cf6070389e41d5b'
if hashlib.sha256((HERE/'lfm_spinor.py').read_bytes()).hexdigest()!=MACRO_PIN:raise ValueError('reviewed macrocell source drift')
from lfm_spinor import SpinorLFMUnit,LFM_PIN,OFFICIAL_REVISION

D=40;ROWS=2;COLS=4;PASSES=2;CELLS=ROWS*COLS
RATIOS=(3,6,9)
TOPOLOGIES=('single','multi')
VARIANTS=tuple(f'nnt_passgrid_{top}_{r}to1' for top in TOPOLOGIES for r in RATIOS)
PIN='4380e39a1a0fb084e73ba3581a5e90a83f515098'

def count(m):return sum(p.numel() for p in m.parameters())

def unit_rms(h):
    """Non-affine approximate unit RMS per token (epsilon keeps zero finite)."""
    gain=(h.float().square().mean(dim=-1,keepdim=True)+1e-6).rsqrt().to(h.dtype)
    return h*gain

class PassGridLM(nn.Module):
    def __init__(self,vocab,d,ratio,hidden_dim,topology):
        super().__init__()
        if topology not in TOPOLOGIES or ratio not in RATIOS:raise ValueError('fixed diagram topology/ratio')
        self.topology=topology;self.ratio=ratio;self.passes=PASSES;self.d=d
        self.emb=nn.Embedding(vocab,d)
        # Frozen indexing: row 0 bottom, row 1 top. Independent tensor sets
        # for all 8 squares. Reused across passes, NOT across distinct squares.
        self.cells=nn.ModuleList([SpinorLFMUnit(d,ratio,hidden_dim,kind='conv') for _ in range(CELLS)])
        self.lm_head=nn.Linear(d,vocab,bias=False)

    @staticmethod
    def index(row,col):return row*COLS+col

    def previous_neighbor_message(self,prev,row,col):
        """Prior-pass same-position lateral neighbors; multi adds peer-grid top mean.
        Averaging components gives matched scale convention/no trainable edges.
        The multi graph removes the cross-grid direct lateral edge and adds a
        peer top-readout virtual neighbor. No time shifting or future read.
        """
        if self.topology=='single':
            idx=[self.index(row,k) for k in (col-1,col+1) if 0<=k<COLS]
            parts=[prev[k] for k in idx]
        else:
            group=col//2;lo=2*group;hi=lo+2
            idx=[self.index(row,k) for k in (col-1,col+1) if lo<=k<hi]
            parts=[prev[k] for k in idx]
            peer_cols=range(2*(1-group),2*(1-group)+2)
            parts.append(torch.stack([prev[self.index(ROWS-1,k)] for k in peer_cols],dim=0).mean(dim=0))
        return torch.stack(parts,dim=0).mean(dim=0)

    def grid_pass(self,base,prev):
        """One explicit bottom-up pass. All lateral/peer/self terms previous-pass.
        Vertical below state is the current pass, so the two rows form a causal
        depth order. All tensors have [B,T,D], communication is token-aligned.
        """
        if len(prev)!=CELLS or any(t.shape!=base.shape for t in prev):raise ValueError('grid state shape')
        current=[]
        for row in range(ROWS):
            for col in range(COLS):
                i=self.index(row,col)
                below=current[self.index(row-1,col)] if row else torch.zeros_like(base)
                msg=self.previous_neighbor_message(prev,row,col)
                current.append(unit_rms(self.cells[i](base+below+prev[i]+msg)))
        return tuple(current)

    def forward_states(self,x):
        base=self.emb(x);state=tuple(torch.zeros_like(base) for _ in range(CELLS))
        for _ in range(self.passes):state=self.grid_pass(base,state)
        return state

    def forward(self,x):
        state=self.forward_states(x)
        # Single: top row mean. Multi: mean of two grid top means (both size2),
        # algebraically identical to all four top cells' arithmetic mean.
        top=torch.stack(state[-COLS:],dim=0).mean(dim=0)
        return self.lm_head(top)

def calibrate(vocab,d,ratio,target,topology):
    with torch.random.fork_rng(devices=[]),torch.device('meta'):
        p1=count(PassGridLM(vocab,d,ratio,1,topology));p2=count(PassGridLM(vocab,d,ratio,2,topology))
    slope=p2-p1
    if p1>target or slope!=CELLS*3*d:raise ValueError('fixed overhead or FFN slope')
    width=max(1,1+round((target-p1)/slope));return width,p1+(width-1)*slope

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=256):
    if name not in VARIANTS or vocab_size!=260 or target_params!=250000 or max_seq_len<1:raise ValueError('screen locked to six byte260/250k variants')
    top='multi' if '_multi_' in name else 'single';ratio=int(name.split('_')[-1].split('to')[0])
    width,expected=calibrate(vocab_size,D,ratio,target_params,top)
    m=PassGridLM(vocab_size,D,ratio,width,top);p=count(m)
    if p!=expected or p!=sum(v.numel() for v in m.parameters() if v.requires_grad) or abs(p/target_params-1)>.01:raise ValueError('parameter count drift')
    m.config=dict(variant=name,upstream_pin=PIN,lfm3_official_revision=OFFICIAL_REVISION,macrocell_source_sha256=MACRO_PIN,lfm_primitive_source_sha256=LFM_PIN,
                  vocab_size=vocab_size,target_params=target_params,parameters=p,param_delta_pct=100*(p/target_params-1),d_model=D,n_spinors=max(4,round(D/5)),n_loops=PASSES,d_exp=width,n_experts=0,max_seq_len=max_seq_len,tied_embeddings=False,
                  topology=top,grid_shapes=[[2,4]] if top=='single' else [[2,2],[2,2]],nnt_grids=1 if top=='single' else 2,independent_h_cells=CELLS,passes=PASSES,cell_parameter_counts=[count(c) for c in m.cells],
                  spinor_lfm_execution_ratio=[ratio,1],total_spinor_executions=CELLS*PASSES*ratio,total_lfm_executions=CELLS*PASSES,weights_shared_across_passes=True,weights_shared_between_cells=False,within_macro_spinor_weights_shared=True,
                  input_reinjected_each_pass=True,own_previous_pass_state=True,vertical_below_current_pass=True,same_token_lateral_previous_pass=True,inter_grid_peer_top_previous_pass=(top=='multi'),message_parameters=0,unit_rms_affine=False,top_readout='arithmetic_mean',outer_attention='none',lfm_kind='conv',state_reset='all_zero_per_forward')
    return m
