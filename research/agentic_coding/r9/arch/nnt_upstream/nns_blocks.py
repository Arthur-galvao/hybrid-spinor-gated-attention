"""True multi-block NNT architectures (~250k params total).

Unlike nns.py / nns_v3.py (where 4 or 9 "cells" are tiny 3D vectors inside a
single shared Cells module), here every NNT is an independent neural block with
its OWN weights (own RMSNorm, CausalSpinorS2Layer, and SwiGLU FFN). No weights
are shared across blocks.

Two topologies, both keeping the same ~250k parameter budget and the same
prelude/coda GQA interface as nns.py for apples-to-apples comparison:
- nnt_grid4: 4 distinct NNT blocks operating on their own states and exchanging
  full hidden-state messages via learned Mars-style dynamic coupling (edges +
  scaled dot-product attention over block summaries), with gated residual fusion.
- nnt_stack: a "normal LLM"-style stack of distinct, non-weight-shared NNT
  blocks (no loop repetition of the same block), totaling ~250k params.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import hybrid_attention_benchmark as b

BLOCK_VARIANTS = ("nnt_grid4", "nnt_stack")


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.norm = b.RMSNorm(d)
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class NNTBlock(nn.Module):
    """One self-contained NNT block: own Spinor S^2 layer + own SwiGLU FFN."""

    def __init__(
        self,
        d: int,
        n_spinors: int,
        ffn_hidden: int,
        mode: str = "1d",
        grid_h: int = 9,
        grid_w: int = 9,
    ):
        super().__init__()
        self.spin = b.CausalSpinorS2Layer(
            d, n_spinors=n_spinors, mode=mode, grid_h=grid_h, grid_w=grid_w
        )
        self.ffn = SwiGLU(d, ffn_hidden)
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.res_scale * self.spin(x)
        x = x + self.ffn(x)
        return x


class MarsBlockCoupler(nn.Module):
    """Dynamic Mars-style message passing across full hidden states of C blocks."""

    def __init__(self, n_blocks: int, d: int, msg_dim: int = 16):
        super().__init__()
        self.n_blocks = n_blocks
        self.norm = b.RMSNorm(d)
        self.q = nn.Linear(d, msg_dim, bias=False)
        self.k = nn.Linear(d, msg_dim, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.edges = nn.Parameter(torch.randn(n_blocks, n_blocks) * 0.1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(msg_dim))))
        self.gate = nn.Parameter(torch.zeros(n_blocks))

    def forward(self, states: list[torch.Tensor]) -> list[torch.Tensor]:
        # states: list of C tensors, each (B, L, D)
        stacked = torch.stack(states, dim=2)  # (B, L, C, D)
        h = self.norm(stacked)
        q = self.q(h)  # (B, L, C, M)
        k = self.k(h)  # (B, L, C, M)
        v = self.v(h)  # (B, L, C, D)
        scale = self.log_scale.exp().clamp(0.1, 5.0)
        scores = scale * torch.einsum("blcm,bldm->blcd", q, k) + self.edges
        weights = scores.softmax(dim=-1)
        msgs = torch.einsum("blcd,bldf->blcf", weights, v)
        g = self.gate.sigmoid().view(1, 1, self.n_blocks, 1)
        out = stacked + g * msgs
        return [out[:, :, i, :] for i in range(self.n_blocks)]


class MultiBlockNNT(nn.Module):
    def __init__(
        self,
        variant: str,
        task: str,
        vocab: int,
        d_model: int,
        ffn_hidden: int,
        n_blocks: int = 4,
        n_spinors: int = 8,
    ):
        super().__init__()
        assert variant in BLOCK_VARIANTS, variant
        self.variant = variant
        self.task = task
        self.d_model = d_model
        self.n_blocks = n_blocks
        maze = task == "maze"
        mode = "2d" if maze else "1d"
        out_dim = {"lm": vocab, "maze": 1, "mqar": 16}[task]

        if maze:
            self.in_proj = nn.Linear(vocab, d_model, bias=False)
            self.pos_emb = nn.Parameter(torch.randn(1, 81, d_model) * 0.02)
        else:
            self.emb = nn.Embedding(vocab, d_model)

        self.pre = b.StandardGQA(d_model, causal=not maze)
        self.prelude_norm = b.RMSNorm(d_model)

        # Every block has completely independent weights — NO weight sharing.
        self.blocks = nn.ModuleList(
            [
                NNTBlock(d_model, n_spinors=n_spinors, ffn_hidden=ffn_hidden, mode=mode)
                for _ in range(n_blocks)
            ]
        )

        if variant == "nnt_grid4":
            self.in_gates = nn.Parameter(torch.randn(n_blocks, d_model) * 0.05)
            self.coupler = MarsBlockCoupler(n_blocks, d_model, msg_dim=16)
            self.read_logits = nn.Linear(d_model, 1, bias=False)
            self.read_bias = nn.Parameter(torch.zeros(n_blocks))

        self.post = b.StandardGQA(d_model, causal=not maze)
        self.coda_norm = b.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, out_dim, bias=False)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def block_param_counts(self) -> list[int]:
        return [sum(p.numel() for p in blk.parameters()) for blk in self.blocks]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maze = self.task == "maze"
        h = self.in_proj(x) + self.pos_emb if maze else self.emb(x)
        h = self.prelude_norm(h + self.pre(h))

        if self.variant == "nnt_stack":
            for blk in self.blocks:
                h = blk(h)
        else:
            # 4 distinct NNT blocks run on distinct projections of the prelude state,
            # pass full hidden-state messages via MarsBlockCoupler, and fuse by
            # learned input-dependent gated readout.
            states = [
                h + self.in_gates[i].view(1, 1, -1) for i in range(self.n_blocks)
            ]
            states = [blk(s) for blk, s in zip(self.blocks, states, strict=True)]
            states = self.coupler(states)
            stacked = torch.stack(states, dim=2)  # (B, L, C, D)
            w = (
                self.read_logits(stacked).squeeze(-1) + self.read_bias
            ).softmax(dim=-1)
            h = (w.unsqueeze(-1) * stacked).sum(dim=2)

        y = self.lm_head(self.coda_norm(h + self.post(h)))
        return y.squeeze(-1) if maze else y


def build_blocks(variant: str, task: str, vocab: int) -> MultiBlockNNT:
    """Tune SwiGLU hidden width so total params sit tightly around 250k."""
    assert variant in BLOCK_VARIANTS, variant
    d_model = 80
    n_blocks = 4
    n_spinors = 8

    # Measure base overhead and marginal cost per unit of ffn_hidden.
    with torch.random.fork_rng(devices=[]):
        p0 = MultiBlockNNT(
            variant, task, vocab, d_model, ffn_hidden=16, n_blocks=n_blocks, n_spinors=n_spinors
        ).count_params()
        p1 = MultiBlockNNT(
            variant, task, vocab, d_model, ffn_hidden=32, n_blocks=n_blocks, n_spinors=n_spinors
        ).count_params()
    slope = (p1 - p0) / 16.0
    ffn_hidden = max(16, round(16 + (250000 - p0) / slope))
    model = MultiBlockNNT(
        variant,
        task,
        vocab,
        d_model,
        ffn_hidden=ffn_hidden,
        n_blocks=n_blocks,
        n_spinors=n_spinors,
    )
    assert abs(model.count_params() - 250000) < 2500, (
        variant,
        task,
        model.count_params(),
        ffn_hidden,
    )
    return model
