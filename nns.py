"""Small recurrent models with a common prelude and coda."""
import torch
from torch import nn
from torch.nn import functional as F
import hybrid_attention_benchmark as b

VARIANTS = ('loop','base','isolated4','linear4','mars4','mars9','macro9')


class Experts(b.CompactMoEFFN):
    # Static shapes for CUDA graphs. Compute all experts, mix only the top two.
    def forward(self, x):
        weights, idx = self.router(x).topk(2, dim=-1)
        gate = torch.zeros_like(x[..., :self.n_experts])
        gate = gate.scatter(-1, idx, weights.softmax(-1))
        flat = x.flatten(0,1)
        z = F.silu(flat @ self.w_gate) * (flat @ self.w_up)
        y = (z @ self.w_down).transpose(0,1)
        return (y * gate.flatten(0,1).unsqueeze(-1)).sum(1).view_as(x)


class Cells(nn.Module):
    """One persistent unit vector per token, cell and spin channel."""
    def __init__(self, variant, k):
        super().__init__()
        self.kind = variant
        self.c = c = int(variant[-1])
        self.origin = nn.Parameter(torch.randn(k,c,3)*.35)
        if not variant.startswith('isolated'):
            self.edges = nn.Parameter(torch.randn(c,c)*.1)
            self.value = nn.Linear(3,3,bias=False)
        if variant.startswith(('mars','macro')):
            self.query = nn.Linear(3,3,bias=False)
        if variant == 'macro9':
            self.coarse = nn.Linear(3,3,bias=False)

    def forward(self, layer, x, state):
        h = layer.norm(x)
        B,L,D = h.shape
        s = F.normalize(layer.to_spin(h).view(B,L,-1,1,3) +
                        (self.origin if state is None else state), dim=-1)
        avg = s.mean(-2)
        if layer.mode == '1d':
            local = layer.local_conv(avg.flatten(2).transpose(1,2))[...,:L]
            field = local.transpose(1,2).reshape_as(avg) + layer._causal_ema(avg)
        else:
            grid = avg.flatten(2).transpose(1,2).reshape(B,-1,9,9)
            field = (layer.conv3(grid)+.5*layer.conv3d(grid)).flatten(2).transpose(1,2).reshape_as(avg)
        H = (field + layer.to_field(h).reshape_as(avg)).unsqueeze(-2)
        if self.kind == 'linear4':
            H = H + self.edges @ self.value(s)
        elif not self.kind.startswith('isolated'):
            scores = self.query(s) @ s.transpose(-1,-2) + self.edges
            H = H + scores.softmax(-1) @ self.value(s)
            if self.kind == 'macro9':
                rows = F.normalize(s.unflatten(-2,(3,3)).mean(-2),dim=-1)
                att = (self.query(rows) @ rows.transpose(-1,-2)).softmax(-1)
                H = H + (att @ self.coarse(rows)).repeat_interleave(3,dim=-2)
        alpha = .3*layer.to_damp(h).sigmoid()[...,None,None]
        torque = torch.linalg.cross(s,H)
        state = F.normalize(s-.5*torque-.75*alpha*torch.linalg.cross(s,torque),dim=-1)
        return x + layer.out_proj(state.mean(-2).flatten(2)), state


class Model(b.UnifiedLoopedModel):
    expert_layer = Experts

    def __init__(self, variant, task, vocab, width):
        maze = task == 'maze'
        loop = variant == 'loop'
        super().__init__('looped_transformer' if loop else 'hybrid_gated_tala',
                         '2d_maze' if maze else '1d_'+task, vocab,
                         {'lm':vocab,'maze':1,'mqar':16}[task],80,4 if maze else 2,
                         n_spinors=16,n_experts=4,d_exp=width)
        self.pre = b.StandardGQA(80,causal=not maze)
        self.post = b.StandardGQA(80,causal=not maze)
        self.cells = None if variant in ('loop','base') else Cells(variant,16)

    def forward(self,x):
        maze = self.task_mode == '2d_maze'
        h = self.in_proj(x)+self.pos_emb if maze else self.emb(x)
        h0 = h = self.prelude_norm(h+self.pre(h))
        latent = self.base_latent_proj(h) if self.base_latent_proj is not None else None
        state = None
        for r in range(self.n_loops):
            if r:
                h = h + .5*self.inj_gate.sigmoid()*h0
            if self.arch == 'looped_transformer':
                h = h+self.attn1(h)
                h = h+self.ffn1(self.ffn1_norm(h))
                h = h+self.attn2(h)
                h = h+self.ffn2(self.ffn2_norm(h))
            else:
                for layer in (self.spin1,self.spin2,self.spin3):
                    if self.cells is None:
                        h = h+layer(h)
                    else:
                        h,state = self.cells(layer,h,state)
                h = h+self.attn(h,latent)
                h = h+self.ffn(self.ffn_norm(h))
        y = self.lm_head(self.coda_norm(h+self.post(h)))
        return y.squeeze(-1) if maze else y


def build(variant,task,vocab):
    assert variant in (*VARIANTS, 'isolated9')
    with torch.random.fork_rng(devices=[]):
        n = Model(variant,task,vocab,1).count_params()
    width = 1+round((250000-n)/(1920 if variant=='loop' else 960))
    model = Model(variant,task,vocab,width)
    assert abs(model.count_params()-250000)<2500
    return model
