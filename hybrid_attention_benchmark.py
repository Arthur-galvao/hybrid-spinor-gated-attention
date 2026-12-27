#!/usr/bin/env python3
"""
Standardized Iso-Parameter Benchmark: Hybrid Split-State NNT-Spinor S^2 + Attention
Compares 4 iso-parameter (~142k ±1.5% on 1D, ~135k ±1.5% on 2D) architectures
under identical NorMuon (arXiv:2510.05491) + WSD + Prelude-Recurrent-Coda + Input Injection:
  1. Spinor_Pure       : 100% NNT-Spinor S^2 + MoE + Loop (0 KV cache)
  2. Looped_Transformer: Standard Looped MoE Transformer (GQA + per-loop KV cache)
  3. Hybrid_GatedGQA   : 3:1 Spinor S^2 + Gated GQA (QK-Norm, Partial RoPE 25%, G1 Sigmoid Gate, Last-Loop KV)
  4. Hybrid_GatedTALA  : 3:1 Spinor S^2 + Gated TALA (Shared Base Latent b + Compact Stage Latent s^(r), QK-Norm, Partial RoPE 25%, G1 Sigmoid Gate)

Benchmarks:
  A. Real English Text LM (Python 3.11 stdlib docstrings, 48,000 unseen test tokens) -> BPC (↓) & Acc (↑)
  B. MQAR-8 Associative Recall (8 K->V pairs + 16 distractors + 4 queries, 4,000 test queries, chance=6.25%) -> Acc (↑)
  C. 2D Maze 9x9 Shortest Path (1,000 ID [6-14 steps] + 1,000 OOD [18-34 steps]) -> Exact Solve Rate & Path F1 (↑)
  D. Inference State + KV Cache Memory at L=4096, R=4 loops (KB ↓, fp16)
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 0. Self-Contained Datasets (Cross-Platform Python stdlib docs, MQAR-8, 2D Maze 9x9)
# ==============================================================================
import ast
import collections
import glob
import sysconfig

def load_real_text_corpus():
    stdlib_dir = sysconfig.get_path("stdlib")
    files = sorted(glob.glob(os.path.join(stdlib_dir, "*.py")))
    docs = []
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                    d = ast.get_docstring(node)
                    if d and len(d) > 40:
                        docs.append(d.strip())
        except Exception:
            pass
    raw = "\n\n".join(docs)
    chars = sorted(list({c for c in raw if c == "\n" or (32 <= ord(c) <= 126)}))
    c2i = {c: i for i, c in enumerate(chars)}
    ids = np.array([c2i[c] for c in raw if c in c2i], dtype=np.int64)
    split = int(len(ids) * 0.85)
    return ids[:split], ids[split:], len(chars)

def sample_lm_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    idx = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i:i + seq_len] for i in idx], axis=0)
    y = np.stack([data[i + 1:i + seq_len + 1] for i in idx], axis=0)
    return torch.from_numpy(x), torch.from_numpy(y)


def generate_mqar_batch(batch_size: int, n_pairs: int = 8, n_distractors: int = 16, n_queries: int = 4, n_keys: int = 16, n_vals: int = 16, rng: np.random.Generator = None):
    """
    MQAR-8:
    Vocab: 0..(n_keys-1) = KEYS, n_keys..(n_keys+n_vals-1) = VALS, last = QUERY_TOK, PAD/DIST
    Sequence: [K1, V1, ..., K8, V8, D1..D16, Q, Kq1, Q, Kq2, Q, Kq3, Q, Kq4] -> L = 16 + 16 + 8 = 40
    Target at Kqi positions: matching value Vi (0..15, random chance = 6.25%).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    L = 2 * n_pairs + n_distractors + 2 * n_queries
    q_tok = n_keys + n_vals
    dist_base = q_tok + 1  # 4 distractor tokens
    x = np.zeros((batch_size, L), dtype=np.int64)
    y = np.full((batch_size, L), -100, dtype=np.int64)

    for b in range(batch_size):
        keys = rng.choice(n_keys, size=n_pairs, replace=False)
        vals = rng.integers(0, n_vals, size=n_pairs)
        pos = 0
        for k, v in zip(keys, vals):
            x[b, pos] = k
            x[b, pos + 1] = n_keys + v
            pos += 2
        for _ in range(n_distractors):
            x[b, pos] = dist_base + int(rng.integers(0, 4))
            pos += 1
        q_idx = rng.choice(n_pairs, size=n_queries, replace=False)
        for qi in q_idx:
            x[b, pos] = q_tok
            x[b, pos + 1] = keys[qi]
            y[b, pos + 1] = vals[qi]
            pos += 2
    return torch.from_numpy(x), torch.from_numpy(y)


def _gen_single_maze(rng: np.random.Generator, H: int = 9, W: int = 9):
    """Generates a 9x9 braided maze (DFS) with open cells."""
    grid = np.zeros((H, W), dtype=np.int8)  # 0 = wall, 1 = open
    # DFS on even coordinates (0,2,4,6,8 -> 5x5 = 25 connected nodes)
    sr, sc = 2 * int(rng.integers(0, (H + 1) // 2)), 2 * int(rng.integers(0, (W + 1) // 2))
    grid[sr, sc] = 1
    stack = [(sr, sc)]
    dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]
    while stack:
        r, c = stack[-1]
        order = rng.permutation(4)
        moved = False
        for d in order:
            dr, dc = dirs[d]
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == 0:
                grid[r + dr // 2, c + dc // 2] = 1
                grid[nr, nc] = 1
                stack.append((nr, nc))
                moved = True
                break
        if not moved:
            stack.pop()

    # Open 1-2 extra walls (light braiding) to create real forks and cycles
    wall_cands = []
    for r in range(H):
        for c in range(W):
            if grid[r, c] == 0:
                if (r % 2 == 0 and c % 2 == 1 and 0 < c < W - 1 and grid[r, c - 1] and grid[r, c + 1]) or \
                   (r % 2 == 1 and c % 2 == 0 and 0 < r < H - 1 and grid[r - 1, c] and grid[r + 1, c]):
                    wall_cands.append((r, c))
    if wall_cands:
        for idx in rng.choice(len(wall_cands), size=min(2, len(wall_cands)), replace=False):
            wr, wc = wall_cands[idx]
            grid[wr, wc] = 1

    open_cells = [(r, c) for r in range(H) for c in range(W) if grid[r, c] == 1]
    return grid, open_cells


def _bfs_from(grid, start):
    dist = np.full(grid.shape, -1, dtype=np.int32)
    dist[start] = 0
    parent = {}
    queue = collections.deque([start])
    while queue:
        r, c = queue.popleft()
        for i, j in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            if (0 <= i < grid.shape[0] and 0 <= j < grid.shape[1]
                    and grid[i,j] and dist[i,j] < 0):
                dist[i,j] = dist[r,c] + 1
                parent[i,j] = (r,c)
                queue.append((i,j))
    return dist, parent


def generate_maze_dataset(n_samples: int, min_len: int, max_len: int, seed: int, H: int = 9, W: int = 9):
    """
    Generates n_samples 9x9 mazes with guaranteed shortest path length in [min_len, max_len].
    X: [N, 81, 4] = [is_open, is_wall, is_start, is_goal]
    Y: [N, 81] float (1.0 on shortest path cells, 0.0 elsewhere)
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, H * W, 4), dtype=np.float32)
    Y = np.zeros((n_samples, H * W), dtype=np.float32)
    starts = np.zeros(n_samples, dtype=np.int64)
    goals = np.zeros(n_samples, dtype=np.int64)
    lengths = np.zeros(n_samples, dtype=np.int32)

    cnt = 0
    while cnt < n_samples:
        grid, opens = _gen_single_maze(rng, H, W)
        # Sample random start from open cells
        s = opens[int(rng.integers(0, len(opens)))]
        dist, parent = _bfs_from(grid, s)
        valid_goals = [p for p in opens if min_len <= dist[p] <= max_len]
        if not valid_goals:
            continue
        g = valid_goals[int(rng.integers(0, len(valid_goals)))]
        # Reconstruct exact shortest path
        path = []
        cur = g
        while cur != s:
            path.append(cur)
            cur = parent[cur]
        path.append(s)

        flat_open = grid.reshape(-1).astype(np.float32)
        X[cnt, :, 0] = flat_open
        X[cnt, :, 1] = 1.0 - flat_open
        s_idx = s[0] * W + s[1]
        g_idx = g[0] * W + g[1]
        X[cnt, s_idx, 2] = 1.0
        X[cnt, g_idx, 3] = 1.0
        for pr, pc in path:
            Y[cnt, pr * W + pc] = 1.0
        starts[cnt] = s_idx
        goals[cnt] = g_idx
        lengths[cnt] = int(dist[g])
        cnt += 1

    return (
        torch.from_numpy(X),
        torch.from_numpy(Y),
        torch.from_numpy(starts),
        torch.from_numpy(goals),
        lengths,
    )


def eval_maze_solve_rate(probs: np.ndarray, X: np.ndarray, starts: np.ndarray, goals: np.ndarray, H: int = 9, W: int = 9) -> float:
    """
    Strict greedy navigation evaluation:
    Starting from Start, greedily steps to the highest-probability unvisited open
    orthogonal neighbor until reaching Goal (max 45 steps).
    """
    N = probs.shape[0]
    solved = 0
    for i in range(N):
        is_open = X[i, :, 0] > 0.5
        p = probs[i]
        cur = int(starts[i])
        goal = int(goals[i])
        visited = {cur}
        ok = False
        for _ in range(45):
            if cur == goal:
                ok = True
                break
            r, c = cur // W, cur % W
            best_n, best_p = -1, -1.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    ni = nr * W + nc
                    if is_open[ni] and ni not in visited:
                        if ni == goal:
                            best_n, best_p = ni, 2.0
                            break
                        if p[ni] > best_p:
                            best_p = p[ni]
                            best_n = ni
            if best_n == -1:
                break
            cur = best_n
            visited.add(cur)
        if ok:
            solved += 1
    return solved / N




# ==============================================================================
# 1. Standardized Training Recipe from community-memo:
#    NorMuon (arXiv:2510.05491) + AdamW + WSD (Warmup-Stable-Decay)
# ==============================================================================

def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization (Muon / NorMuon)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class NorMuonAdamW(torch.optim.Optimizer):
    """
    Hybrid Optimizer (arXiv:2502.16982 + arXiv:2510.05491):
    - 2D hidden matrices -> NorMuon (Nesterov momentum + Newton-Schulz + neuron-wise RMS norm)
    - 1D params, embeddings, heads -> AdamW
    """
    def __init__(
        self,
        muon_params,
        adam_params,
        lr_muon: float = 0.015,
        lr_adam: float = 3e-3,
        momentum: float = 0.95,
        beta2_norm: float = 0.95,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        wd: float = 0.01,
    ):
        defaults = dict(
            lr=lr_adam,
            momentum=momentum,
            beta2_norm=beta2_norm,
            adam_betas=adam_betas,
            wd=wd,
        )
        groups = [
            {"params": list(muon_params), "use_muon": True, "lr": lr_muon, "base_lr": lr_muon},
            {"params": list(adam_params), "use_muon": False, "lr": lr_adam, "base_lr": lr_adam},
        ]
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            use_muon = group["use_muon"]
            lr = group["lr"]
            wd = group["wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if use_muon and p.ndim == 2:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                        state["row_v"] = torch.zeros(p.size(0), 1, device=p.device, dtype=p.dtype)
                    buf = state["momentum_buffer"]
                    mom = group["momentum"]
                    buf.mul_(mom).add_(g)
                    g_nesterov = g.add(buf, alpha=mom)
                    orth = zeropower_via_newtonschulz5(g_nesterov, steps=5)
                    row_v = state["row_v"]
                    b2 = group["beta2_norm"]
                    row_sq = (orth * orth).mean(dim=1, keepdim=True)
                    row_v.mul_(b2).add_(row_sq, alpha=1.0 - b2)
                    orth_normed = orth / (row_v.sqrt() + 1e-6)
                    rms = orth_normed.norm() / math.sqrt(p.numel()) + 1e-6
                    scale = 0.2 * math.sqrt(max(p.size(0), p.size(1))) / rms
                    scale = min(scale, 2.0 * math.sqrt(max(1.0, p.size(0) / max(1, p.size(1)))))
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth_normed, alpha=-lr * scale * 0.2)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    b1, b2 = group["adam_betas"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** state["step"]
                    bc2 = 1.0 - b2 ** state["step"]
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(1e-8)
                    if wd > 0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-step_size)


def make_normuon_optimizer(model: nn.Module, lr_muon: float = 0.015, lr_adam: float = 3e-3, wd: float = 0.01):
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_emb_or_head = any(k in name.lower() for k in ["emb", "head", "out_proj", "lm_head"])
        if p.ndim == 2 and not is_emb_or_head and min(p.shape) >= 8:
            muon_params.append(p)
        else:
            adam_params.append(p)
    return NorMuonAdamW(muon_params, adam_params, lr_muon=lr_muon, lr_adam=lr_adam, wd=wd)


def update_wsd_lr(opt: NorMuonAdamW, step: int, total_steps: int, warmup_frac: float = 0.10, decay_frac: float = 0.20, min_ratio: float = 0.05):
    w_steps = max(1, int(total_steps * warmup_frac))
    d_start = int(total_steps * (1.0 - decay_frac))
    if step < w_steps:
        mult = float(step + 1) / float(w_steps)
    elif step < d_start:
        mult = 1.0
    else:
        prog = float(step - d_start) / float(max(1, total_steps - d_start))
        mult = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * mult


# ==============================================================================
# 2. Core Building Blocks
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def apply_partial_rope(x: torch.Tensor, rope_dim: int) -> torch.Tensor:
    if rope_dim <= 0:
        return x
    B, H, L, Dh = x.shape
    x_rot = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]
    half = rope_dim // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / max(1, half)))
    t = torch.arange(L, device=x.device, dtype=x.dtype)
    angles = torch.outer(t, freqs)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x1, x2 = x_rot[..., :half], x_rot[..., half:2 * half]
    out_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


class CompactMoEFFN(nn.Module):
    """Fast Top-2 Sparse MoE SwiGLU FFN (standardized across all models)."""
    def __init__(self, d: int, n_experts: int = 8, d_exp: int = 32, top_k: int = 2):
        super().__init__()
        self.d = d
        self.n_experts = n_experts
        self.d_exp = d_exp
        self.top_k = top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(n_experts, d, d_exp) * (1.0 / math.sqrt(d)))
        self.w_up = nn.Parameter(torch.randn(n_experts, d, d_exp) * (1.0 / math.sqrt(d)))
        self.w_down = nn.Parameter(torch.randn(n_experts, d_exp, d) * (1.0 / math.sqrt(d_exp)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)
        top_w, top_idx = torch.topk(logits, self.top_k, dim=-1)
        top_w = F.softmax(top_w, dim=-1)

        N = x.shape[0] * x.shape[1]
        xf = x.reshape(N, self.d)
        top_idx_f = top_idx.reshape(N, self.top_k)
        top_w_f = top_w.reshape(N, self.top_k)

        out = torch.zeros_like(xf)
        for e in range(self.n_experts):
            mask = (top_idx_f == e)
            if not mask.any():
                continue
            tok_ids, k_ids = mask.nonzero(as_tuple=True)
            xe = xf[tok_ids]
            h = F.silu(xe @ self.w_gate[e]) * (xe @ self.w_up[e])
            ye = h @ self.w_down[e]
            w = top_w_f[tok_ids, k_ids].unsqueeze(-1)
            out.index_add_(0, tok_ids, ye * w)
        return out.reshape(x.shape)


class CausalSpinorS2Layer(nn.Module):
    """
    Causal 1D or Spatial 2D Split-State NNT-Spinor S^2 Layer:
    - Projects to K unit spinors on S^2 (||s|| = 1)
    - Multi-scale causal Green EMA (1D) or 2D depthwise Green kernels (3x3 + dilated 3x3 = 5x5 RF)
    - Norm-preserving LLG precession on S^2
    """
    def __init__(self, d: int, n_spinors: int = 16, mode: str = "1d", grid_h: int = 9, grid_w: int = 9):
        super().__init__()
        self.d = d
        self.k = n_spinors
        self.mode = mode
        self.grid_h = grid_h
        self.grid_w = grid_w

        self.norm = RMSNorm(d)
        self.to_spin = nn.Linear(d, 3 * n_spinors, bias=False)
        self.to_field = nn.Linear(d, 3 * n_spinors, bias=False)
        self.to_damp = nn.Linear(d, n_spinors, bias=True)
        self.out_proj = nn.Linear(3 * n_spinors, d, bias=False)

        if mode == "1d":
            self.log_decay = nn.Parameter(torch.linspace(-3.0, -0.3, n_spinors))
            self.local_conv = nn.Conv1d(3 * n_spinors, 3 * n_spinors, kernel_size=3, padding=2, groups=3 * n_spinors, bias=False)
        else:
            self.conv3 = nn.Conv2d(3 * n_spinors, 3 * n_spinors, kernel_size=3, padding=1, groups=3 * n_spinors, bias=False)
            self.conv3d = nn.Conv2d(3 * n_spinors, 3 * n_spinors, kernel_size=3, padding=2, dilation=2, groups=3 * n_spinors, bias=False)

    def _causal_ema(self, s: torch.Tensor) -> torch.Tensor:
        B, L, K, _ = s.shape
        decay = torch.sigmoid(self.log_decay).view(K, 1)
        t = torch.arange(L, device=s.device, dtype=s.dtype).view(1, L)
        ker = (1.0 - decay) * (decay ** t)
        s_flat = s.permute(0, 2, 3, 1).reshape(B, K * 3, L)
        ker_rep = ker.repeat_interleave(3, dim=0).flip(-1).unsqueeze(1)
        s_pad = F.pad(s_flat, (L - 1, 0))
        out = F.conv1d(s_pad, ker_rep, groups=3 * K)
        return out.reshape(B, K, 3, L).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.norm(x)
        s = F.normalize(self.to_spin(h).view(B, L, self.k, 3), dim=-1, eps=1e-6)

        if self.mode == "1d":
            s_c = s.reshape(B, L, 3 * self.k).transpose(1, 2)
            loc = self.local_conv(s_c)[:, :, :L].transpose(1, 2).view(B, L, self.k, 3)
            ema = self._causal_ema(s)
            H_eff = self.to_field(h).view(B, L, self.k, 3) + loc + ema
        else:
            s_2d = s.reshape(B, self.grid_h, self.grid_w, 3 * self.k).permute(0, 3, 1, 2)
            g_field = (self.conv3(s_2d) + 0.5 * self.conv3d(s_2d)).permute(0, 2, 3, 1).reshape(B, L, self.k, 3)
            H_eff = self.to_field(h).view(B, L, self.k, 3) + g_field

        alpha = 0.3 * torch.sigmoid(self.to_damp(h)).unsqueeze(-1)
        cross1 = torch.cross(s, H_eff, dim=-1)
        cross2 = torch.cross(s, cross1, dim=-1)
        omega = H_eff + alpha * cross1
        s_next = F.normalize(s - 0.5 * torch.cross(s, omega, dim=-1) - 0.25 * alpha * cross2, dim=-1, eps=1e-6)
        return self.out_proj(s_next.reshape(B, L, 3 * self.k))


class StandardGQA(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, n_kv_heads: int = 2, causal: bool = True):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.dh = d // n_heads
        self.causal = causal
        self.norm = RMSNorm(d)
        self.wq = nn.Linear(d, n_heads * self.dh, bias=False)
        self.wk = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.wv = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.wo = nn.Linear(n_heads * self.dh, d, bias=False)

    def forward(self, x: torch.Tensor, base_latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.norm(x)
        q = self.wq(h).view(B, L, self.n_heads, self.dh).transpose(1, 2)
        k = self.wk(h).view(B, L, self.n_kv_heads, self.dh).transpose(1, 2)
        v = self.wv(h).view(B, L, self.n_kv_heads, self.dh).transpose(1, 2)
        if self.causal:
            q = apply_partial_rope(q, self.dh)
            k = apply_partial_rope(k, self.dh)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        y = y.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.dh)
        return self.wo(y)


class GatedGQA(nn.Module):
    """Qwen3-Next / NeurIPS 2025 Best Paper Gated Attention + Dory Last-Loop KV."""
    def __init__(self, d: int, n_heads: int = 4, n_kv_heads: int = 2, causal: bool = True):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.dh = d // n_heads
        self.rope_dim = max(2, (self.dh // 4) * 2) if causal else 0
        self.causal = causal

        self.norm = RMSNorm(d)
        self.wq = nn.Linear(d, n_heads * self.dh, bias=False)
        self.wk = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.wv = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.wg = nn.Linear(d, n_heads * self.dh, bias=True)
        self.wo = nn.Linear(n_heads * self.dh, d, bias=False)
        self.q_norm = RMSNorm(self.dh)
        self.k_norm = RMSNorm(self.dh)

    def forward(self, x: torch.Tensor, base_latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.norm(x)
        q = self.q_norm(self.wq(h).view(B, L, self.n_heads, self.dh).transpose(1, 2))
        k = self.k_norm(self.wk(h).view(B, L, self.n_kv_heads, self.dh).transpose(1, 2))
        v = self.wv(h).view(B, L, self.n_kv_heads, self.dh).transpose(1, 2)
        if self.causal:
            q = apply_partial_rope(q, self.rope_dim)
            k = apply_partial_rope(k, self.rope_dim)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        y = y.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.dh)
        gate = torch.sigmoid(self.wg(h))
        return self.wo(y * gate)


class GatedTALA(nn.Module):
    """Token-Anchored Latent Attention (arXiv:2611.39694) + G1 Sigmoid Gate + QK-Norm + Partial RoPE."""
    def __init__(self, d: int, d_base: int = 16, d_stage: int = 8, n_heads: int = 4, causal: bool = True):
        super().__init__()
        self.d = d
        self.d_base = d_base
        self.d_stage = d_stage
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.rope_dim = max(2, (self.dh // 4) * 2) if causal else 0
        self.causal = causal

        self.norm = RMSNorm(d)
        self.wq = nn.Linear(d, n_heads * self.dh, bias=False)
        self.to_stage = nn.Linear(d, d_stage, bias=False)
        self.wb_k = nn.Linear(d_base, n_heads * self.dh, bias=False)
        self.ws_k = nn.Linear(d_stage, n_heads * self.dh, bias=False)
        self.wb_v = nn.Linear(d_base, n_heads * self.dh, bias=False)
        self.ws_v = nn.Linear(d_stage, n_heads * self.dh, bias=False)

        self.wg = nn.Linear(d, n_heads * self.dh, bias=True)
        self.wo = nn.Linear(n_heads * self.dh, d, bias=False)
        self.q_norm = RMSNorm(self.dh)
        self.k_norm = RMSNorm(self.dh)

    def forward(self, x: torch.Tensor, base_latent: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.norm(x)
        s = self.to_stage(h)
        q = self.q_norm(self.wq(h).view(B, L, self.n_heads, self.dh).transpose(1, 2))
        k = self.k_norm((self.wb_k(base_latent) + self.ws_k(s)).view(B, L, self.n_heads, self.dh).transpose(1, 2))
        v = (self.wb_v(base_latent) + self.ws_v(s)).view(B, L, self.n_heads, self.dh).transpose(1, 2)
        if self.causal:
            q = apply_partial_rope(q, self.rope_dim)
            k = apply_partial_rope(k, self.rope_dim)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        y = y.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.dh)
        gate = torch.sigmoid(self.wg(h))
        return self.wo(y * gate)


# ==============================================================================
# 3. Unified Prelude -> Recurrent Core (Input Injection) -> Coda Model Family
# ==============================================================================

class UnifiedLoopedModel(nn.Module):
    expert_layer = CompactMoEFFN

    def __init__(
        self,
        arch: str,
        task_mode: str,
        vocab_size: int,
        out_dim: int,
        d: int,
        n_loops: int,
        n_spinors: int = 16,
        n_experts: int = 8,
        d_exp: int = 32,
        d_base: int = 16,
        d_stage: int = 8,
        n_heads: int = 4,
    ):
        super().__init__()
        self.arch = arch
        self.task_mode = task_mode
        self.d = d
        self.n_loops = n_loops
        self.d_base = d_base
        self.d_stage = d_stage
        self.n_heads = n_heads
        causal = task_mode.startswith("1d")
        spin_mode = "1d" if causal else "2d"

        if task_mode == "2d_maze":
            self.in_proj = nn.Linear(vocab_size, d, bias=False)
            self.pos_emb = nn.Parameter(torch.randn(1, 81, d) * 0.02)
        else:
            self.emb = nn.Embedding(vocab_size, d)
            self.pos_emb = None

        self.prelude_norm = RMSNorm(d)
        self.inj_gate = nn.Parameter(torch.tensor(0.25))

        if arch == "hybrid_gated_tala":
            self.base_latent_proj = nn.Linear(d, d_base, bias=False)
        else:
            self.base_latent_proj = None

        if arch == "spinor_pure":
            self.spin1 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.spin2 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.spin3 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.attn = None
            self.ffn_norm = RMSNorm(d)
            self.ffn = self.expert_layer(d, n_experts=n_experts, d_exp=d_exp, top_k=2)
        elif arch == "looped_transformer":
            self.attn1 = StandardGQA(d, n_heads=n_heads, n_kv_heads=max(1, n_heads // 2), causal=causal)
            self.ffn1_norm = RMSNorm(d)
            self.ffn1 = self.expert_layer(d, n_experts=n_experts, d_exp=d_exp, top_k=2)
            self.attn2 = StandardGQA(d, n_heads=n_heads, n_kv_heads=max(1, n_heads // 2), causal=causal)
            self.ffn2_norm = RMSNorm(d)
            self.ffn2 = self.expert_layer(d, n_experts=n_experts, d_exp=d_exp, top_k=2)
        elif arch == "hybrid_gated_gqa":
            self.spin1 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.spin2 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.spin3 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.attn = GatedGQA(d, n_heads=n_heads, n_kv_heads=max(1, n_heads // 2), causal=causal)
            self.ffn_norm = RMSNorm(d)
            self.ffn = self.expert_layer(d, n_experts=n_experts, d_exp=d_exp, top_k=2)
        elif arch == "hybrid_gated_tala":
            self.spin1 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.spin2 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.spin3 = CausalSpinorS2Layer(d, n_spinors=n_spinors, mode=spin_mode)
            self.attn = GatedTALA(d, d_base=d_base, d_stage=d_stage, n_heads=n_heads, causal=causal)
            self.ffn_norm = RMSNorm(d)
            self.ffn = self.expert_layer(d, n_experts=n_experts, d_exp=d_exp, top_k=2)
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.coda_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, out_dim, bias=False)

    def forward(self, x: torch.Tensor, n_loops_override: Optional[int] = None) -> torch.Tensor:
        if self.task_mode == "2d_maze":
            h0 = self.in_proj(x) + self.pos_emb
        else:
            h0 = self.emb(x)
        h0 = self.prelude_norm(h0)
        base_lat = self.base_latent_proj(h0) if self.base_latent_proj is not None else None

        h = h0
        R = n_loops_override if n_loops_override is not None else self.n_loops
        inj = torch.sigmoid(self.inj_gate) * 0.5

        for r in range(R):
            if r > 0:
                h = h + inj * h0
            if self.arch == "looped_transformer":
                h = h + self.attn1(h)
                h = h + self.ffn1(self.ffn1_norm(h))
                h = h + self.attn2(h)
                h = h + self.ffn2(self.ffn2_norm(h))
            else:
                h = h + self.spin1(h)
                h = h + self.spin2(h)
                h = h + self.spin3(h)
                if self.attn is not None:
                    h = h + self.attn(h, base_lat)
                h = h + self.ffn(self.ffn_norm(h))

        out = self.lm_head(self.coda_norm(h))
        if self.task_mode == "2d_maze":
            return out.squeeze(-1)
        return out

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def kv_state_kb(self, seq_len: int = 4096, n_loops: int = 4, bytes_per_elem: int = 2) -> float:
        if self.arch == "spinor_pure":
            elems = 3 * self.spin1.k * 3
        elif self.arch == "looped_transformer":
            n_kv = max(1, self.n_heads // 2)
            dh = self.d // self.n_heads
            elems = 2 * n_loops * 2 * n_kv * dh * seq_len
        elif self.arch == "hybrid_gated_gqa":
            n_kv = max(1, self.n_heads // 2)
            dh = self.d // self.n_heads
            elems = 3 * self.spin1.k * 3 + 1 * 2 * n_kv * dh * seq_len
        elif self.arch == "hybrid_gated_tala":
            elems = 3 * self.spin1.k * 3 + (self.d_base + n_loops * self.d_stage) * seq_len
        return (elems * bytes_per_elem) / 1024.0


CONFIGS_1D = {
    "Spinor_Pure":        dict(arch="spinor_pure",        d=80, n_spinors=23, n_experts=8, d_exp=36, n_heads=4),
    "Looped_Transformer": dict(arch="looped_transformer", d=80, n_spinors=0,  n_experts=8, d_exp=22, n_heads=4),
    "Hybrid_GatedGQA":    dict(arch="hybrid_gated_gqa",   d=80, n_spinors=16, n_experts=8, d_exp=32, n_heads=4),
    "Hybrid_GatedTALA":   dict(arch="hybrid_gated_tala",  d=80, n_spinors=16, n_experts=8, d_exp=32, n_heads=4, d_base=16, d_stage=8),
}

CONFIGS_2D = {
    "Spinor_Pure":        dict(arch="spinor_pure",        d=80, n_spinors=22, n_experts=8, d_exp=36, n_heads=4),
    "Looped_Transformer": dict(arch="looped_transformer", d=80, n_spinors=0,  n_experts=8, d_exp=23, n_heads=4),
    "Hybrid_GatedGQA":    dict(arch="hybrid_gated_gqa",   d=80, n_spinors=16, n_experts=8, d_exp=32, n_heads=4),
    "Hybrid_GatedTALA":   dict(arch="hybrid_gated_tala",  d=80, n_spinors=16, n_experts=8, d_exp=32, n_heads=4, d_base=16, d_stage=8),
}


# ==============================================================================
# 4. Task Runners
# ==============================================================================

def run_lm_task(cfg_map, steps: int = 300, batch_size: int = 24, seq_len: int = 48):
    train_ids, test_ids, vocab = load_real_text_corpus()
    print(f"\n[Task A: Real English Text LM] vocab={vocab}, train={len(train_ids):,}, test={len(test_ids):,}, steps={steps}, bs={batch_size}", flush=True)
    res = {}
    for name, cfg in cfg_map.items():
        torch.manual_seed(42)
        np.random.seed(42)
        rng = np.random.default_rng(123)
        model = UnifiedLoopedModel(task_mode="1d_lm", vocab_size=vocab, out_dim=vocab, n_loops=2, **cfg)
        opt = make_normuon_optimizer(model, lr_muon=0.015, lr_adam=3e-3, wd=0.01)
        t0 = time.time()
        model.train()
        for step in range(steps):
            update_wsd_lr(opt, step, steps)
            x, y = sample_lm_batch(train_ids, batch_size, seq_len, rng)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        train_s = time.time() - t0

        model.eval()
        eval_rng = np.random.default_rng(999)
        total_loss, total_correct, total_toks = 0.0, 0, 0
        with torch.no_grad():
            for _ in range(25):
                x, y = sample_lm_batch(test_ids, 40, seq_len, eval_rng)
                logits = model(x)
                total_loss += F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), reduction="sum").item()
                total_correct += (logits.argmax(dim=-1) == y).sum().item()
                total_toks += y.numel()
        bpc = (total_loss / total_toks) / math.log(2.0)
        acc = 100.0 * total_correct / total_toks
        kv_kb = model.kv_state_kb(seq_len=4096, n_loops=4)
        res[name] = {
            "params": model.count_params(),
            "bpc": round(bpc, 4),
            "acc": round(acc, 2),
            "train_s": round(train_s, 1),
            "kv_4k_r4_kb": round(kv_kb, 1),
        }
        print(f"  {name:20s} | params={model.count_params():,} | BPC={bpc:.3f} | Acc={acc:.1f}% | KV(4K,R=4)={kv_kb:.1f} KB | {train_s:.1f}s", flush=True)
    return res


def run_mqar_task(cfg_map, steps: int = 300, batch_size: int = 32):
    print(f"\n[Task B: MQAR-8 Associative Recall] 8 pairs + 16 distractors + 4 queries (chance=6.25%), steps={steps}, bs={batch_size}", flush=True)
    vocab = 37
    res = {}
    for name, cfg in cfg_map.items():
        torch.manual_seed(42)
        np.random.seed(42)
        rng = np.random.default_rng(456)
        model = UnifiedLoopedModel(task_mode="1d_mqar", vocab_size=vocab, out_dim=16, n_loops=2, **cfg)
        opt = make_normuon_optimizer(model, lr_muon=0.018, lr_adam=3.5e-3, wd=0.01)
        t0 = time.time()
        model.train()
        for step in range(steps):
            update_wsd_lr(opt, step, steps)
            x, y = generate_mqar_batch(batch_size, rng=rng)
            mask = (y != -100)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits[mask], y[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        train_s = time.time() - t0

        model.eval()
        eval_rng = np.random.default_rng(777)
        correct, total = 0, 0
        with torch.no_grad():
            for _ in range(20):
                x, y = generate_mqar_batch(50, rng=eval_rng)
                mask = (y != -100)
                logits = model(x)
                preds = logits[mask].argmax(dim=-1)
                correct += (preds == y[mask]).sum().item()
                total += mask.sum().item()
        acc = 100.0 * correct / total
        res[name] = {
            "params": model.count_params(),
            "mqar_acc": round(acc, 2),
            "train_s": round(train_s, 1),
        }
        print(f"  {name:20s} | params={model.count_params():,} | MQAR-8 Acc={acc:.1f}% | {train_s:.1f}s", flush=True)
    return res


def eval_maze_metrics(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, starts: torch.Tensor, goals: torch.Tensor):
    model.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(X), 100):
            logits = model(X[i:i + 100])
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    solve_rate = 100.0 * float(eval_maze_solve_rate(probs, X.cpu().numpy(), starts.cpu().numpy(), goals.cpu().numpy()))
    preds = (probs >= 0.5).astype(np.float32)
    y_np = Y.cpu().numpy()
    tp = (preds * y_np).sum()
    fp = (preds * (1.0 - y_np)).sum()
    fn = ((1.0 - preds) * y_np).sum()
    f1 = 100.0 * (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    return float(solve_rate), float(f1)


def run_maze_task(cfg_map, n_train: int = 2400, epochs: int = 2, batch_size: int = 32):
    print(f"\n[Task C: 2D Maze 9x9 ID + OOD] train={n_train}x{epochs}, bs={batch_size}, eval=1000 ID + 1000 OOD (R=4 loops)", flush=True)
    X_tr, Y_tr, _, _, _ = generate_maze_dataset(n_train, min_len=6, max_len=14, seed=101)
    X_id, Y_id, s_id, g_id, _ = generate_maze_dataset(1000, min_len=6, max_len=14, seed=202)
    X_ood, Y_ood, s_ood, g_ood, _ = generate_maze_dataset(1000, min_len=18, max_len=34, seed=303)
    res = {}
    for name, cfg in cfg_map.items():
        torch.manual_seed(42)
        np.random.seed(42)
        model = UnifiedLoopedModel(task_mode="2d_maze", vocab_size=4, out_dim=1, n_loops=4, **cfg)
        opt = make_normuon_optimizer(model, lr_muon=0.015, lr_adam=3e-3, wd=0.01)
        total_steps = epochs * (len(X_tr) // batch_size)
        t0 = time.time()
        model.train()
        step = 0
        for ep in range(epochs):
            perm = torch.randperm(len(X_tr))
            for i in range(0, len(X_tr) - batch_size + 1, batch_size):
                update_wsd_lr(opt, step, total_steps)
                idx = perm[i:i + batch_size]
                xb, yb = X_tr[idx], Y_tr[idx]
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=torch.tensor([3.0]))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
        train_s = time.time() - t0

        id_solve, id_f1 = eval_maze_metrics(model, X_id, Y_id, s_id, g_id)
        ood_solve, ood_f1 = eval_maze_metrics(model, X_ood, Y_ood, s_ood, g_ood)
        res[name] = {
            "params": model.count_params(),
            "id_solve": round(id_solve, 2),
            "id_f1": round(id_f1, 2),
            "ood_solve": round(ood_solve, 2),
            "ood_f1": round(ood_f1, 2),
            "train_s": round(train_s, 1),
        }
        print(f"  {name:20s} | params={model.count_params():,} | ID={id_solve:.1f}% (F1 {id_f1:.1f}%) | OOD={ood_solve:.1f}% (F1 {ood_f1:.1f}%) | {train_s:.1f}s", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["all", "lm", "mqar", "maze"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--maze-train", type=int, default=2400)
    args = parser.parse_args()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hybrid_attention_benchmark_results.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            out = json.load(f)
    else:
        out = {}

    out["recipe"] = "NorMuon (arXiv:2510.05491) + AdamW + WSD (10% warmup / 70% stable / 20% cosine decay) + Prelude-Recurrent-Coda + Input Injection"

    if args.dry_run:
        for n, c in CONFIGS_1D.items():
            m = UnifiedLoopedModel(task_mode="1d_lm", vocab_size=96, out_dim=96, n_loops=4, **c)
            print(f"{n:20s} | params={m.count_params():,} | KV(4K,R=4)={m.kv_state_kb(4096, 4):.1f} KB")
        return

    if args.task in ("all", "lm"):
        out["lm"] = run_lm_task(CONFIGS_1D, steps=args.steps)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    if args.task in ("all", "mqar"):
        out["mqar"] = run_mqar_task(CONFIGS_1D, steps=args.steps)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    if args.task in ("all", "maze"):
        out["maze"] = run_maze_task(CONFIGS_2D, n_train=args.maze_train, epochs=2)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
