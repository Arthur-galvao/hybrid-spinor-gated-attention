"""Anchor-free recurrent multi-node NNT latent representation experiment.
Original NNT motif: causal pre/coda attention, Spinor+SwiGLU, full-state
Mars-style same-token messages, gated node readout. This tiny proxy shares
cell weights across 4 distinct node states and two depth rounds; no LFM.
No auxiliary token or repeated initial embedding injection in either arm.
"""
from pathlib import Path
import hashlib,math,torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
PIN='b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b'
if hashlib.sha256((HERE/'delta_spinor.py').read_bytes()).hexdigest()!=PIN:raise ValueError('native source drift')
from delta_spinor import base
VARIANTS=('nnt_shared_persistent','nnt_shared_pooled_overwrite')
D,C,K,I,M,ROUNDS=96,4,19,479,16,2
NNT_SOURCE_BLOB_SHA256='e4483badce9b0ada2f6a00649eabf76f483730dd4ba827214a7f4793b64987f4'

def bound(x):
    z=x.float();return (z*torch.rsqrt(1+z.square().mean(-1,keepdim=True))).to(x.dtype)

class SharedCell(nn.Module):
    def __init__(self):
        super().__init__();self.spin=base.b.CausalSpinorS2Layer(D,K,mode='1d');self.res_scale=nn.Parameter(torch.tensor(1.));self.norm=base.b.RMSNorm(D)
        self.w_gate=nn.Linear(D,I,bias=False);self.w_up=nn.Linear(D,I,bias=False);self.w_down=nn.Linear(I,D,bias=False)
    def forward(self,x):
        x=x+self.res_scale*self.spin(x);h=self.norm(x)
        return x+self.w_down(F.silu(self.w_gate(h))*self.w_up(h))

class SameTokenCoupler(nn.Module):
    """Independent reimplementation of original MarsBlockCoupler dataflow.
    Only the node axis mixes; no future time or cross-batch message passing.
    """
    def __init__(self):
        super().__init__();self.norm=base.b.RMSNorm(D);self.q=nn.Linear(D,M,bias=False);self.k=nn.Linear(D,M,bias=False);self.v=nn.Linear(D,D,bias=False)
        self.edges=nn.Parameter(torch.randn(C,C)*.1);self.log_scale=nn.Parameter(torch.tensor(math.log(1/math.sqrt(M))));self.gate=nn.Parameter(torch.zeros(C))
    def forward(self,states):
        h=self.norm(states);q,k,v=self.q(h),self.k(h),self.v(h)
        scores=self.log_scale.exp().clamp(.1,5)*torch.einsum('btim,btjm->btij',q,k)+self.edges
        msg=torch.einsum('btij,btjd->btid',scores.softmax(-1),v)
        return states+self.gate.sigmoid().view(1,1,C,1)*msg

class SharedStateNNT(nn.Module):
    def __init__(self,vocab,max_seq_len,overwrite):
        super().__init__();self.max_seq_len=max_seq_len;self.overwrite=float(overwrite)
        self.emb=nn.Embedding(vocab,D);self.pre=base.b.StandardGQA(D,4,2,causal=True);self.prelude_norm=base.b.RMSNorm(D)
        self.in_gates=nn.Parameter(torch.randn(C,D)*.05);self.cell=SharedCell();self.coupler=SameTokenCoupler()
        self.read_logits=nn.Linear(D,1,bias=False);self.read_bias=nn.Parameter(torch.zeros(C))
        self.post=base.b.StandardGQA(D,4,2,causal=True);self.coda_norm=base.b.RMSNorm(D)
        if self.emb.weight.device.type!='meta':
            seed=torch.initial_seed()
            for name,layer in self.named_modules():
                if name.startswith('cell.spin') or not isinstance(layer,(nn.Linear,nn.Embedding)):continue
                key=int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],'little');g=torch.Generator(device=layer.weight.device);g.manual_seed((seed+key)%2**64)
                nn.init.normal_(layer.weight,std=.02,generator=g)
                if getattr(layer,'bias',None) is not None:nn.init.zeros_(layer.bias)
    def initial_states(self,x):
        h=self.emb(x);h=self.prelude_norm(h+self.pre(h))
        return bound(h[:,:,None]+self.in_gates[None,None])
    def route(self,states,round_idx):
        # Both paths compute same operations; first pass exactly identical.
        # No real input token is dropped or reinserted; pooled control discards
        # node-specific previous contrast but restores fixed node identity.
        pooled=states.mean(2,keepdim=True)+self.in_gates[None,None]
        a=self.overwrite if round_idx>0 else 0.
        return bound((1-a)*states+a*pooled)
    def step(self,states,round_idx):
        src=self.route(states,round_idx);B,T,N,D_=src.shape
        flat=src.permute(0,2,1,3).reshape(B*N,T,D_)
        local=bound(self.cell(flat)).reshape(B,N,T,D_).permute(0,2,1,3)
        proposed=bound(self.coupler(local))
        return .5*src+.5*proposed
    def read(self,states):
        w=(self.read_logits(states).squeeze(-1)+self.read_bias).softmax(-1)
        return (states*w.unsqueeze(-1)).sum(2)
    def forward(self,x):
        if x.ndim!=2 or not 1<=x.shape[1]<=self.max_seq_len:raise ValueError('invalid input shape/context')
        state=self.initial_states(x)
        for i in range(ROUNDS):state=self.step(state,i)
        h=self.read(state);return F.linear(self.coda_norm(h+self.post(h)),self.emb.weight)

def build_model(name,vocab_size=260,target_params=250000,max_seq_len=64):
    if name not in VARIANTS or vocab_size!=260 or target_params!=250000:raise ValueError('locked first pilot')
    m=SharedStateNNT(vocab_size,max_seq_len,name==VARIANTS[1]);p=sum(t.numel() for t in m.parameters() if t.requires_grad)
    if p!=250123 or abs(p/target_params-1)>.01:raise ValueError(f'parameter mismatch {p}')
    m.config=dict(variant=name,upstream_pin=base.PIN,nnt_blocks_source_sha256=NNT_SOURCE_BLOB_SHA256,d_model=D,n_spinors=K,ffn_hidden=I,nodes=C,depth_rounds=ROUNDS,shared_cell=True,cell_visits=C*ROUNDS,parameters=p,vocab_size=vocab_size,target_params=target_params,max_seq_len=max_seq_len,tied_embeddings=True,artificial_anchor_tokens=0,initial_input_reinjection=False,overwrite_node_state=bool(m.overwrite),message_dim=M,causal_pre_coda=True,stability='per-token RMS bound and fixed .5 damped proposal; not contraction',note='Same exact parameter/init and layer shapes. Persistent node contrast vs pooled overwrite+fixed node offsets after first depth round. One shared cell reduces independent parameter specialization relative to original NNT. No LFM3 cell, cross-sequence state, mental thought or semantic-divergence claim.')
    return m
