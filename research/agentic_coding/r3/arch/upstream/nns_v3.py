"""Improved ~250k-parameter recurrent architectures (v3).

Fixes key bottlenecks identified in the blind review of nns.py while keeping
nns.py and existing results_v2/*.pt checkpoints 100% untouched:
- loop_gated: fair Transformer baseline with QK-Norm and G1 sigmoid output gate.
- base_v2: Hybrid TALA with per-spin-layer residual scaling.
- spin_gated4: 4-cell Mars v2 with selective state update gate (for distractor
  robustness), gated cell readout (replaces blind mean(-2) bottleneck), scaled
  cell attention with learnable temperature, and per-layer specialization.
- macro9_v2: 9-cell Macro v2 with dedicated query_coarse (fixes query reuse)
  plus all spin_gated4 upgrades.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

import hybrid_attention_benchmark as b
from nns import Experts, Model as BaseModel

V3_VARIANTS = ("loop_gated", "base_v2", "spin_gated4", "macro9_v2")


class GatedStandardGQA(b.StandardGQA):
    """StandardGQA upgraded with QK-Norm and a G1 sigmoid output gate."""

    def __init__(self, d_model: int, causal: bool = True):
        super().__init__(d_model, causal=causal)
        self.q_norm = b.RMSNorm(self.dh)
        self.k_norm = b.RMSNorm(self.dh)
        self.wg = nn.Linear(d_model, self.n_heads * self.dh, bias=False)

    def forward(
        self, x: torch.Tensor, base_latent: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.norm(x)
        q = self.q_norm(self.wq(h).view(B, L, self.n_heads, self.dh)).transpose(1, 2)
        k = self.k_norm(self.wk(h).view(B, L, self.n_kv_heads, self.dh)).transpose(1, 2)
        v = self.wv(h).view(B, L, self.n_kv_heads, self.dh).transpose(1, 2)
        if self.causal:
            q = b.apply_partial_rope(q, self.dh)
            k = b.apply_partial_rope(k, self.dh)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        y = y.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.dh)
        return self.wo(y * self.wg(h).sigmoid())


class CellsV3(nn.Module):
    """Upgraded spinor cell block: selective update + gated readout + scaled attn."""

    def __init__(self, variant: str, k: int, d_model: int, n_layers: int = 3):
        super().__init__()
        self.kind = variant
        self.c = c = 9 if variant == "macro9_v2" else 4
        self.origin = nn.Parameter(torch.randn(k, c, 3) * 0.35)
        self.edges = nn.Parameter(torch.randn(c, c) * 0.1)
        self.value = nn.Linear(3, 3, bias=False)
        self.query = nn.Linear(3, 3, bias=False)
        # Learnable temperature initialized to 1/sqrt(3)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(3.0))))

        # Selective state update gate (lets the cell ignore/damp distractor tokens)
        self.to_update = nn.Linear(d_model, k, bias=True)
        nn.init.zeros_(self.to_update.weight)
        nn.init.constant_(self.to_update.bias, 0.5)

        # Learned gated readout across cells instead of blind uniform mean(-2)
        self.read_score = nn.Linear(3, 1, bias=False)
        self.read_bias = nn.Parameter(torch.zeros(k, c))

        # Per-spin-layer output scaling so spin1/spin2/spin3 can specialize
        self.layer_scale = nn.Parameter(torch.ones(n_layers))

        if variant == "macro9_v2":
            # Dedicated coarse query instead of reusing fine self.query
            self.query_coarse = nn.Linear(3, 3, bias=False)
            self.coarse = nn.Linear(3, 3, bias=False)
            self.coarse_gate = nn.Parameter(torch.tensor(0.0))

    def _aggregate(self, s: torch.Tensor) -> torch.Tensor:
        # s: (B, L, K, C, 3) -> (B, L, K, 3)
        logits = self.read_score(s).squeeze(-1) + self.read_bias
        w = logits.softmax(dim=-1)
        return (w.unsqueeze(-1) * s).sum(dim=-2)

    def forward(
        self, layer: nn.Module, x: torch.Tensor, state: torch.Tensor | None, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = layer.norm(x)
        B, L, _ = h.shape
        prev = self.origin if state is None else state
        s = F.normalize(layer.to_spin(h).view(B, L, -1, 1, 3) + prev, dim=-1)
        agg = self._aggregate(s)

        if layer.mode == "1d":
            local = layer.local_conv(agg.flatten(2).transpose(1, 2))[..., :L]
            field = local.transpose(1, 2).reshape_as(agg) + layer._causal_ema(agg)
        else:
            grid = agg.flatten(2).transpose(1, 2).reshape(B, -1, 9, 9)
            field = (
                (layer.conv3(grid) + 0.5 * layer.conv3d(grid))
                .flatten(2)
                .transpose(1, 2)
                .reshape_as(agg)
            )

        H = (field + layer.to_field(h).reshape_as(agg)).unsqueeze(-2)
        scale = self.log_scale.exp().clamp(0.1, 5.0)
        scores = scale * (self.query(s) @ s.transpose(-1, -2)) + self.edges
        H = H + scores.softmax(-1) @ self.value(s)

        if self.kind == "macro9_v2":
            rows = F.normalize(s.unflatten(-2, (3, 3)).mean(-2), dim=-1)
            att = (scale * (self.query_coarse(rows) @ rows.transpose(-1, -2))).softmax(-1)
            coarse_msg = (att @ self.coarse(rows)).repeat_interleave(3, dim=-2)
            H = H + self.coarse_gate.sigmoid() * coarse_msg

        alpha = 0.3 * layer.to_damp(h).sigmoid()[..., None, None]
        torque = torch.linalg.cross(s, H)
        cand = F.normalize(
            s - 0.5 * torque - 0.75 * alpha * torch.linalg.cross(s, torque), dim=-1
        )
        # Selective update between previous state and LLG candidate
        u = self.to_update(h).sigmoid()[..., None, None]
        new_state = F.normalize((1.0 - u) * s + u * cand, dim=-1)
        readout = self._aggregate(new_state).flatten(2)
        return x + self.layer_scale[layer_idx] * layer.out_proj(readout), new_state


class ModelV3(BaseModel):
    expert_layer = Experts

    def __init__(self, variant: str, task: str, vocab: int, width: int):
        maze = task == "maze"
        loop = variant == "loop_gated"
        super().__init__(
            "loop" if loop else "base",
            task,
            vocab,
            width,
        )
        self.v3_variant = variant
        if loop:
            self.attn1 = GatedStandardGQA(80, causal=not maze)
            self.attn2 = GatedStandardGQA(80, causal=not maze)
        else:
            self.spin_scales = nn.Parameter(torch.ones(3))
        self.cells_v3 = (
            None if variant in ("loop_gated", "base_v2") else CellsV3(variant, 16, 80, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maze = self.task_mode == "2d_maze"
        h = self.in_proj(x) + self.pos_emb if maze else self.emb(x)
        h0 = h = self.prelude_norm(h + self.pre(h))
        latent = self.base_latent_proj(h) if self.base_latent_proj is not None else None
        state = None
        for r in range(self.n_loops):
            if r:
                h = h + 0.5 * self.inj_gate.sigmoid() * h0
            if self.arch == "looped_transformer":
                h = h + self.attn1(h)
                h = h + self.ffn1(self.ffn1_norm(h))
                h = h + self.attn2(h)
                h = h + self.ffn2(self.ffn2_norm(h))
            else:
                for idx, layer in enumerate((self.spin1, self.spin2, self.spin3)):
                    if self.cells_v3 is None:
                        h = h + self.spin_scales[idx] * layer(h)
                    else:
                        h, state = self.cells_v3(layer, h, state, idx)
                h = h + self.attn(h, latent)
                h = h + self.ffn(self.ffn_norm(h))
        y = self.lm_head(self.coda_norm(h + self.post(h)))
        return y.squeeze(-1) if maze else y


def build_v3(variant: str, task: str, vocab: int) -> ModelV3:
    assert variant in V3_VARIANTS, variant
    with torch.random.fork_rng(devices=[]):
        n = ModelV3(variant, task, vocab, 1).count_params()
    step = 1920 if variant == "loop_gated" else 960
    width = max(1, 1 + round((250000 - n) / step))
    model = ModelV3(variant, task, vocab, width)
    assert abs(model.count_params() - 250000) < 2500, (
        variant,
        task,
        model.count_params(),
    )
    return model
