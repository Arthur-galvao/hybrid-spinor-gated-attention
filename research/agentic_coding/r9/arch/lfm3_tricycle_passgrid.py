"""Corrected two-pass NNT grids with full LFM tri-hybrid + 3 distinct Spinors.

One H per square: Conv → local GQA → three independent native S² transforms
→ Conv → global GQA. Eight independently weighted H cells, exact approved
pass-grid recurrence, P2, tied global vocabulary embedding/readout. Only
3:1 serial cycle registered: no automatic larger ratios, branching or fit.
"""
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PINS={'lfm3_mini_spinor_ratios.py':'4e164ccdb0572fbe8bb00fe87bf19e0842d4216adb1704c72f1763461ee9e911',
      'lfm3_mini.py':'632a461bd461409cb910bc55db9d452dcf6d8f2580b6c4cd99b2f24b81a1aef5',
      'lfm3_reference.py':'b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c',
      'lfm_nnt_passgrid.py':'0f6276c508d2f8c20c30761a118ae5c8e130e611bee3eaa08fda44201ede8043'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if any(sha(HERE/f)!=v for f,v in PINS.items()):raise ValueError('reviewed component drift')
from lfm3_mini_spinor_ratios import SpinorRepresentationUnit,SCHEDULE,WINDOW,HEADS,KV,KERNEL,OFFICIAL_REVISION,base
from lfm3_reference import LFM3Block,parameter_count
from lfm_nnt_passgrid import PassGridLM,CELLS,PASSES,COLS

VARIANTS=('nnt_tricycle_single_3to1','nnt_tricycle_multi_3to1')
D=32;CYCLES=1

def count(m):return sum(p.numel() for p in m.parameters() if p.requires_grad)

class TriCycleH(nn.Module):
    """One independent H with all tri-hybrid layers, true explicit attention."""
    def __init__(self,d,hidden):
        super().__init__()
        if d%16 or hidden<1:raise ValueError('corrected LFM width constraints')
        self.layers=nn.ModuleList([LFM3Block(d,hidden,kind=k,num_heads=HEADS,num_kv_heads=KV,window=WINDOW,kernel_size=KERNEL) for k in SCHEDULE])
        self.representation=SpinorRepresentationUnit(d,cycles=CYCLES,fusion=None)
    def forward(self,h):
        for i,layer in enumerate(self.layers):
            h=layer(h)
            if i==1:h=self.representation(h)
        return h

class TriCycleGrid(PassGridLM):
    """Inherit exact approved graph methods; construct corrected H and tied head.
    No old Conv-only H is instantiated (even transiently). Same geometry and
    P2 between all arms; outer RMS-unit per H/mean top readout inherited.
    """
    def __init__(self,vocab,d,hidden,topology,max_seq_len):
        nn.Module.__init__(self)
        if topology not in ('single','multi') or d%16 or max_seq_len<1:raise ValueError('grid config')
        self.topology=topology;self.ratio=3;self.passes=PASSES;self.d=d;self.max_seq_len=max_seq_len
        self.emb=nn.Embedding(vocab,d)
        self.cells=nn.ModuleList([TriCycleH(d,hidden) for _ in range(CELLS)])
        # Exact same style as MiniLFM: LFM linear/conv + embedding init .02,
        # independent per full module-name streams; native Spinor defaults.
        # Different cell paths ensure distinct draws, identical across graph.
        if self.emb.weight.device.type!='meta':
            seed=torch.initial_seed()
            for name,module in self.named_modules():
                if '.representation' in name or not isinstance(module,(nn.Linear,nn.Embedding,nn.Conv1d)):continue
                key=int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],'little')
                gen=torch.Generator(device=module.weight.device);gen.manual_seed((seed+key)%2**64)
                nn.init.normal_(module.weight,mean=0.,std=.02,generator=gen)
                if getattr(module,'bias',None) is not None:nn.init.zeros_(module.bias)
    def forward(self,x):
        if x.ndim!=2 or not 1<=x.shape[1]<=self.max_seq_len:raise ValueError('expected [B,T] within context')
        state=self.forward_states(x)
        top=torch.stack(state[-COLS:],dim=0).mean(dim=0)
        return F.linear(top,self.emb.weight)

def calibrate(vocab,d,target,topology,max_seq_len=64):
    with torch.random.fork_rng(devices=[]),torch.device('meta'):
        p1=count(TriCycleGrid(vocab,d,1,topology,max_seq_len));p2=count(TriCycleGrid(vocab,d,2,topology,max_seq_len))
    slope=p2-p1
    if p1>target or slope!=CELLS*len(SCHEDULE)*3*d:raise ValueError('fixed overhead or FFN slope')
    width=max(1,1+round((target-p1)/slope))
    return width,p1+(width-1)*slope

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64):
    if name not in VARIANTS or vocab_size!=260 or target_params!=250000 or max_seq_len<1:raise ValueError('first corrected grid locked to byte/word260 and 250k')
    top='multi' if '_multi_' in name else 'single';width,expected=calibrate(vocab_size,D,target_params,top,max_seq_len)
    m=TriCycleGrid(vocab_size,D,width,top,max_seq_len);p=count(m)
    cell_counts=[count(h) for h in m.cells];lfm_counts=[count(z) for z in m.cells[0].layers];rep_count=count(m.cells[0].representation)
    if p!=expected or abs(p/target_params-1)>.01 or p!=sum(cell_counts)+vocab_size*D or lfm_counts!=[parameter_count(D,width,k,HEADS,KV,KERNEL) for k in SCHEDULE] or cell_counts!=[sum(lfm_counts)+rep_count]*CELLS:raise ValueError('formula/model parameter drift')
    m.config=dict(variant=name,upstream_pin=base.PIN,lfm3_official_revision=OFFICIAL_REVISION,component_pins=PINS,vocab_size=vocab_size,target_params=target_params,parameters=p,param_delta_pct=100*(p/target_params-1),d_model=D,n_spinors=m.cells[0].representation.k,n_loops=PASSES,d_exp=width,hidden_dim=width,n_experts=0,max_seq_len=max_seq_len,tied_embeddings=True,
                  topology=top,grid_shapes=[[2,4]] if top=='single' else [[2,2],[2,2]],nnt_grids=1 if top=='single' else 2,independent_h_cells=CELLS,passes=PASSES,cell_parameter_counts=cell_counts,lfm_layer_types=list(SCHEDULE),lfm_layer_counts_per_h=lfm_counts,representation_parameters_per_h=rep_count,unique_spinor_transforms_per_h=3,inserted_after_layer=1,
                  spinor_to_lfm_tricycle_execution_ratio=[3,1],total_spinor_executions=CELLS*PASSES*3,total_lfm_decoder_layer_executions=CELLS*PASSES*len(SCHEDULE),executed_conv_layers=CELLS*PASSES*2,executed_local_gqa_layers=CELLS*PASSES,executed_global_gqa_layers=CELLS*PASSES,
                  num_attention_heads=HEADS,num_key_value_heads=KV,sliding_window=WINDOW,conv_kernel=KERNEL,weights_shared_across_passes=True,weights_shared_between_cells=False,spinor_transforms_independent_per_h=True,
                  input_reinjected_each_pass=True,own_previous_pass_state=True,vertical_below_current_pass=True,same_token_lateral_previous_pass=True,inter_grid_peer_top_previous_pass=(top=='multi'),message_parameters=0,unit_rms_affine=False,top_readout='arithmetic_mean_tied_embedding',outer_attention='none; local and global present inside every H',state_reset='all_zero_per_forward',lfm_weight_init='normal(.02), distinct full module-name streams; native Spinor defaults',capacity_note='D32 FFN calibrated narrow; full four-layer tri-cycle retained, no official model reproduction. Topology matched, not same capacity allocation as pure corrected LFM.')
    return m

def budget_probe():
    """Count-only alternatives at min hidden1 for D16/D32/D48 and feasible widths."""
    out={}
    for d in (16,32,48):
        with torch.random.fork_rng(devices=[]),torch.device('meta'):
            p=count(TriCycleGrid(260,d,1,'single',64))
        q={'minimum_params_ffn1':p,'fits_fixed_overhead':p<=250000}
        if p<=250000:
            i,n=calibrate(260,d,250000,'single');q.update(hidden_dim=i,params=n,ffn_to_d=i/d)
        out[str(d)]=q
    return out
