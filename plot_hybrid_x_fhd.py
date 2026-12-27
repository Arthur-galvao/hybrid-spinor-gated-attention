#!/usr/bin/env python3
"""
Generates an X/Twitter-ready 16:9 QHD (2560x1440) English benchmark chart
from hybrid_attention_benchmark_results.json — zero overlap, crisp dark-mode design.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "hybrid_attention_benchmark_results.json")
OUT_PATH = os.path.join(BASE_DIR, "hybrid_spinor_attention_benchmark_x_fhd.png")

with open(DATA_PATH, "r") as f:
    data = json.load(f)

MODELS = ["Looped_Transformer", "Spinor_Pure", "Hybrid_GatedGQA", "Hybrid_GatedTALA"]
LABELS = ["Looped\nTransformer", "Spinor S²\nPure (0 KV)", "3:1 Spinor +\nGated GQA", "3:1 Spinor +\nGated TALA"]
COLORS = {
    "Looped_Transformer": "#F87171",  # Coral Red
    "Spinor_Pure":        "#FBBF24",  # Amber
    "Hybrid_GatedGQA":    "#34D399",  # Emerald
    "Hybrid_GatedTALA":   "#22D3EE",  # Electric Cyan
}

BG = "#0D1117"
PANEL = "#161B22"
BORDER = "#30363D"
TEXT = "#F0F6FC"
MUTED = "#9CA3AF"
GRID = "#21262D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER,
    "axes.linewidth": 1.0,
    "xtick.color": TEXT,
    "ytick.color": MUTED,
})

# 12.8 x 7.2 inches @ 200 DPI = 2560 x 1440 (16:9 QHD / FHD+)
fig = plt.figure(figsize=(12.8, 7.2), dpi=200, facecolor=BG)

# Clean Header (no colliding legend pills)
fig.text(
    0.055, 0.955,
    "Hybrid Spinor S² + Gated Attention: Iso-Parameter Benchmark",
    color=TEXT, fontsize=20, fontweight="bold", ha="left", va="top"
)
fig.text(
    0.055, 0.902,
    "3:1 Spinor-to-Attention Ratio  ·  ~135k–142k Params (±1%)  ·  Standardized NorMuon + WSD + Prelude–Loop–Coda",
    color=MUTED, fontsize=10.5, ha="left", va="top"
)

# 2x2 Grid with generous spacing
gs = fig.add_gridspec(2, 2, left=0.065, right=0.965, top=0.825, bottom=0.11, wspace=0.18, hspace=0.38)

def style_ax(ax, title, badge, badge_color=MUTED):
    ax.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(BORDER)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, color=TEXT, fontsize=11.8, fontweight="bold", loc="left", pad=12)
    ax.text(
        1.0, 1.05, badge, transform=ax.transAxes,
        color=badge_color, fontsize=8.8, fontweight="bold", ha="right", va="bottom"
    )

x = np.arange(len(MODELS))
bar_cols = [COLORS[m] for m in MODELS]

# ------------------------------------------------------------------
# Panel 1: Real English Text LM (BPC ↓ Lower is better)
# ------------------------------------------------------------------
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, "1. English Text LM (48k Unseen Tokens)", "BPC  ↓ Lower is better", "#34D399")
bpcs = [data["lm"][m]["bpc"] for m in MODELS]
accs = [data["lm"][m]["acc"] for m in MODELS]
bars1 = ax1.bar(x, bpcs, width=0.55, color=bar_cols, edgecolor="none", zorder=3)
ax1.set_ylim(2.70, 3.44)
ax1.set_xticks(x)
ax1.set_xticklabels(LABELS, fontsize=8.8, fontweight="semibold")
ax1.set_ylabel("Bits per Character (BPC)", color=MUTED, fontsize=9)
for b, bpc, acc in zip(bars1, bpcs, accs):
    ax1.text(
        b.get_x() + b.get_width() / 2, bpc + 0.018,
        f"{bpc:.3f}\n({acc:.1f}% acc)",
        ha="center", va="bottom", color=TEXT, fontsize=8.5, fontweight="bold", linespacing=1.15
    )

# ------------------------------------------------------------------
# Panel 2: MQAR-8 Associative Recall (% ↑ Higher is better)
# ------------------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, "2. MQAR-8 Recall (4,000 Queries)", "Exact Acc %  ↑ Higher is better", "#22D3EE")
mqars = [data["mqar"][m]["mqar_acc"] for m in MODELS]
bars2 = ax2.bar(x, mqars, width=0.55, color=bar_cols, edgecolor="none", zorder=3)
ax2.axhline(6.25, color="#CBD5E1", linestyle=":", linewidth=1.3, zorder=4)
ax2.text(
    1.00, 7.4, "Random Chance (6.25%)",
    color="#E2E8F0", fontsize=7.8, ha="center", va="bottom", style="italic",
    bbox=dict(facecolor=PANEL, edgecolor="none", pad=1.5, alpha=0.9), zorder=5
)
ax2.set_ylim(0, 33.5)
ax2.set_xticks(x)
ax2.set_xticklabels(LABELS, fontsize=8.8, fontweight="semibold")
ax2.set_ylabel("Exact Recall Accuracy (%)", color=MUTED, fontsize=9)
for b, val in zip(bars2, mqars):
    if val < 7.0:
        ax2.text(
            b.get_x() + b.get_width() / 2, val * 0.50,
            f"{val:.1f}%",
            ha="center", va="center", color=BG, fontsize=9.2, fontweight="bold", zorder=5
        )
    else:
        ax2.text(
            b.get_x() + b.get_width() / 2, val + 0.7,
            f"{val:.1f}%",
            ha="center", va="bottom", color=TEXT, fontsize=9.5, fontweight="bold"
        )
ax2.annotate(
    "+7.6 pp vs Pure Transformer\n& fixes Spinor collapse",
    xy=(1.95, 25.0), xytext=(0.62, 26.8),
    color="#22D3EE", fontsize=8.4, fontweight="bold", ha="center",
    arrowprops=dict(arrowstyle="->", color="#22D3EE", lw=1.2, connectionstyle="arc3,rad=-0.12")
)

# ------------------------------------------------------------------
# Panel 3: 2D Maze 9x9 Shortest Path — ID & OOD Solve Rate (% ↑)
# ------------------------------------------------------------------
ax3 = fig.add_subplot(gs[1, 0])
style_ax(ax3, "3. 2D Maze 9×9 (R=4 Loops)", "Exact Solve %  ↑ Higher is better", "#22D3EE")
id_s = [data["maze"][m]["id_solve"] for m in MODELS]
ood_s = [data["maze"][m]["ood_solve"] for m in MODELS]
w = 0.34
b_id = ax3.bar(x - w / 2, id_s, width=w, color=bar_cols, alpha=0.95, label="In-Dist (6–14 steps)", zorder=3)
b_ood = ax3.bar(x + w / 2, ood_s, width=w, color=bar_cols, alpha=0.45, hatch="///", edgecolor=BG, linewidth=0.5, label="OOD (18–34 steps)", zorder=3)
ax3.set_ylim(0, 70)
ax3.set_xticks(x)
ax3.set_xticklabels(LABELS, fontsize=8.8, fontweight="semibold")
ax3.set_ylabel("Exact Maze Solve Rate (%)", color=MUTED, fontsize=9)
ax3.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.0, labelcolor=TEXT)
for b, val in zip(b_id, id_s):
    ax3.text(b.get_x() + b.get_width() / 2, val + 1.3, f"{val:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=8.3, fontweight="bold")
for b, val in zip(b_ood, ood_s):
    ax3.text(b.get_x() + b.get_width() / 2, val + 1.3, f"{val:.1f}%", ha="center", va="bottom", color="#D1D5DB", fontsize=8.1, fontweight="semibold")

# ------------------------------------------------------------------
# Panel 4: Inference KV + State Memory at L=4096, R=4 Loops (KB ↓)
# ------------------------------------------------------------------
ax4 = fig.add_subplot(gs[1, 1])
style_ax(ax4, "4. KV + State Memory (L=4096, R=4)", "KB (fp16, log)  ↓ Lower", "#34D399")
kvs = [data["lm"][m]["kv_4k_r4_kb"] for m in MODELS]
bars4 = ax4.bar(x, kvs, width=0.55, color=bar_cols, edgecolor="none", zorder=3)
ax4.set_yscale("log")
ax4.set_ylim(0.12, 55000)
ax4.set_xticks(x)
ax4.set_xticklabels(LABELS, fontsize=8.8, fontweight="semibold")
ax4.set_ylabel("Memory Footprint (KB, log)", color=MUTED, fontsize=9)
sub_notes = ["1.0× baseline", "O(1) state", "8.0× smaller", "13.3× smaller"]
for b, val, note in zip(bars4, kvs, sub_notes):
    lbl_val = f"{val:,.1f} KB" if val >= 10 else f"{val:.1f} KB"
    ax4.text(
        b.get_x() + b.get_width() / 2, val * 1.28,
        f"{lbl_val}\n({note})",
        ha="center", va="bottom", color=TEXT, fontsize=8.3, fontweight="bold", linespacing=1.15
    )

# Clean Footer (zero overlap)
fig.text(
    0.055, 0.025,
    "Recipe: NorMuon (2510.05491) + AdamW · WSD · Prelude–Loop–Coda · G1 Sigmoid Gate (NeurIPS '25) · TALA (2611.39694)",
    color=MUTED, fontsize=8.0, ha="left", va="bottom"
)
fig.text(
    0.965, 0.025,
    "Arthur Galvão · Iso-Param Eval",
    color=TEXT, fontsize=8.2, fontweight="semibold", ha="right", va="bottom"
)

plt.savefig(OUT_PATH, dpi=200, facecolor=BG)
plt.close(fig)
print(f"Saved clean X-ready QHD chart to {OUT_PATH}")