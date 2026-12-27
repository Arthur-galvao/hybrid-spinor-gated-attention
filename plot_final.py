"""Generate clean, readable Portuguese comparison charts across all 4 families:
- Looped Transformer (loop, loop_gated)
- MarsMV4-style v2 baselines (base, mars4, mars9, macro9, linear4, isolated4, isolated9)
- Improved v3 hybrids (base_v2, spin_gated4, macro9_v2)
- True independent multi-block NNTs (nnt_stack, nnt_grid4)
"""

import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT = Path("results_final")
OUT.mkdir(exist_ok=True)

FAMILY_OF = {
    "loop": "Transformer Loop",
    "loop_gated": "Transformer Loop",
    "base": "MarsMV4-style (v2)",
    "linear4": "MarsMV4-style (v2)",
    "mars4": "MarsMV4-style (v2)",
    "mars9": "MarsMV4-style (v2)",
    "isolated4": "MarsMV4-style (v2)",
    "isolated9": "MarsMV4-style (v2)",
    "macro9": "MarsMV4-style (v2)",
    "base_v2": "Melhorias (v3)",
    "spin_gated4": "Melhorias (v3)",
    "macro9_v2": "Melhorias (v3)",
    "nnt_stack": "Blocos NNT separados",
    "nnt_grid4": "Blocos NNT separados",
}

FAMILY_COLOR = {
    "Transformer Loop": "#6B7280",
    "MarsMV4-style (v2)": "#2563EB",
    "Melhorias (v3)": "#059669",
    "Blocos NNT separados": "#D97706",
}

LABEL = {
    "loop": "loop (Transformer)",
    "loop_gated": "loop_gated (QK-Norm+G1)",
    "base": "base (TALA v2)",
    "linear4": "linear4 (4 cel. fixas)",
    "mars4": "mars4 (4 cel. Mars)",
    "mars9": "mars9 (9 cel. Mars)",
    "isolated4": "isolated4 (4 cel. isol.)",
    "isolated9": "isolated9 (9 cel. isol.)",
    "macro9": "macro9 (9 cel. macro)",
    "base_v2": "base_v2 (escala/camada)",
    "spin_gated4": "spin_gated4 (v3 gate)",
    "macro9_v2": "macro9_v2 (v3 macro)",
    "nnt_stack": "nnt_stack (4 blocos)",
    "nnt_grid4": "nnt_grid4 (4 blocos grade)",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
})


def family_legend():
    return [
        Patch(facecolor=color, label=name)
        for name, color in FAMILY_COLOR.items()
    ]


def plot_mqar():
    data = json.loads(Path("results_calibrated/mqar_calibrated.json").read_text())
    g = str(data["selected_gaps"])
    scores = data["test"][g]["scores"]
    order = sorted(
        scores.keys(),
        key=lambda v: np.mean([r["all"] for r in scores[v]["seeds"]]),
    )
    y = np.arange(len(order))
    all_m = [np.mean([r["all"] for r in scores[v]["seeds"]]) for v in order]
    all_s = [np.std([r["all"] for r in scores[v]["seeds"]], ddof=1) for v in order]
    ng_m = [np.mean([r["no_gap"] for r in scores[v]["seeds"]]) for v in order]
    gp_m = [np.mean([r["gap"] for r in scores[v]["seeds"]]) for v in order]
    colors = [FAMILY_COLOR[FAMILY_OF[v]] for v in order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 7.6), sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08},
    )

    bars = ax1.barh(y, all_m, color=colors, height=0.68, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
    ax1.errorbar(all_m, y, xerr=all_s, fmt="none", ecolor="#334155", elinewidth=1.0, capsize=2.5, zorder=4)
    ax1.axvline(70.0, color="#DC2626", linestyle="--", linewidth=1.2, zorder=2, label="Alvo de calibração (70%)")
    for b, m, s in zip(bars, all_m, all_s):
        ax1.text(m + s + 1.0, b.get_y() + b.get_height() / 2, f"{m:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold", color="#0F172A")
    ax1.set_yticks(y)
    ax1.set_yticklabels([LABEL[v] for v in order], fontsize=9.5)
    ax1.set_xlim(0, 95)
    ax1.set_xlabel("Acerto total (%) — média ± DP amostral (n=3 seeds)")
    ax1.set_title(f"A. Geral calibrado (16 pares / {g} gaps, n=4.096)", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)

    ax2.scatter(gp_m, y, color="#DC2626", s=58, zorder=4, label="Com distração interna (gap)")
    ax2.scatter(ng_m, y, color="#2563EB", s=58, marker="s", zorder=4, label="Sem distração interna (no_gap)")
    for yi, gm, nm in zip(y, gp_m, ng_m):
        ax2.plot([gm, nm], [yi, yi], color="#64748B", linewidth=1.8, zorder=3)
        ax2.text(gm - 1.2, yi, f"{gm:.0f}", va="center", ha="right", fontsize=8, color="#991B1B")
        ax2.text(nm + 1.2, yi, f"{nm:.0f}", va="center", ha="left", fontsize=8, color="#1E40AF")
    ax2.set_xlim(22, 98)
    ax2.set_xlabel("Acerto por tipo de pergunta (%)")
    ax2.set_title("B. Efeito da distração dentro do par (gap vs no_gap)", pad=10)
    ax2.grid(axis="x", zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)

    fig.suptitle(
        "Memória Associativa (MQAR) — Calibrada em ~70% (14 modelos, ~250k params)",
        fontsize=14, fontweight="bold", y=0.98, color="#0F172A",
    )
    fig.legend(
        handles=family_legend(), loc="upper center", bbox_to_anchor=(0.5, 0.935),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5,
    )
    plt.subplots_adjust(left=0.20, right=0.97, top=0.84, bottom=0.10)
    out = OUT / "final_mqar_calibrated.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_maze():
    data = json.loads(Path("results_calibrated/maze_calibrated.json").read_text())
    d_cal = str(data["selected_length"])
    sc_cal = data["test"][d_cal]["scores"]
    sc_hard = data["test"]["20"]["scores"]

    order = sorted(sc_cal.keys(), key=lambda v: sc_cal[v]["mean"])
    y = np.arange(len(order))
    m16 = [sc_cal[v]["mean"] for v in order]
    s16 = [np.std(sc_cal[v]["seeds"], ddof=1) for v in order]
    m20 = [sc_hard[v]["mean"] for v in order]
    s20 = [np.std(sc_hard[v]["seeds"], ddof=1) for v in order]
    colors = [FAMILY_COLOR[FAMILY_OF[v]] for v in order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 7.6), sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.08},
    )

    bars1 = ax1.barh(y, m16, color=colors, height=0.68, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
    ax1.errorbar(m16, y, xerr=s16, fmt="none", ecolor="#334155", elinewidth=1.0, capsize=2.5, zorder=4)
    ax1.axvline(70.0, color="#DC2626", linestyle="--", linewidth=1.2, zorder=2, label="Alvo de calibração (70%)")
    for b, m, s in zip(bars1, m16, s16):
        ax1.text(m + s + 1.0, b.get_y() + b.get_height() / 2, f"{m:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold", color="#0F172A")
    ax1.set_yticks(y)
    ax1.set_yticklabels([LABEL[v] for v in order], fontsize=9.5)
    ax1.set_xlim(0, 88)
    ax1.set_xlabel("Taxa de resolução (%) — média ± DP amostral (n=3 seeds)")
    ax1.set_title(f"A. Calibrado (dist. = {d_cal}, n=1.536 mapas; eixo 0–88%)", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)

    bars2 = ax2.barh(y, m20, color=colors, height=0.68, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
    ax2.errorbar(m20, y, xerr=s20, fmt="none", ecolor="#334155", elinewidth=1.0, capsize=2.5, zorder=4)
    for b, m, s in zip(bars2, m20, s20):
        ax2.text(m + s + 0.8, b.get_y() + b.get_height() / 2, f"{m:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold", color="#0F172A")
    ax2.set_xlim(0, 56)
    ax2.set_xlabel("Taxa de resolução (%) — média ± DP amostral (n=3 seeds)")
    ax2.set_title("B. Stress extremo (dist. = 20, n=1.536 mapas; eixo 0–56%)", pad=10)
    ax2.grid(axis="x", zorder=0)

    fig.suptitle(
        "Labirintos 9×9 Inéditos — Calibrados em ~70% e Stress Extremo (14 modelos, ~250k params)",
        fontsize=14, fontweight="bold", y=0.98, color="#0F172A",
    )
    fig.legend(
        handles=family_legend(), loc="upper center", bbox_to_anchor=(0.5, 0.935),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5,
    )
    plt.subplots_adjust(left=0.20, right=0.97, top=0.84, bottom=0.10)
    out = OUT / "final_maze_calibrated.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def load_lm_speed():
    speeds = {}
    for root in ("results_v2", "results_v3", "results_blocks"):
        by_v = defaultdict(list)
        for p in glob.glob(f"{root}/lm_*.json"):
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
            if "examples_s" in r:
                by_v[r["variant"]].append(r["examples_s"])
        for v, xs in by_v.items():
            speeds[v] = float(np.mean(xs))
    return speeds


def plot_lm():
    limit_dir = Path("results_limit")
    if not limit_dir.exists():
        print("SKIP LM limit plot (results_limit missing)")
        return
    by_v = defaultdict(list)
    for p in sorted(limit_dir.glob("lm_*.json")):
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        by_v[r["variant"]].append(r)
    if not by_v:
        print("SKIP LM limit plot (no JSONs)")
        return

    order = sorted(
        by_v.keys(),
        key=lambda v: np.mean([r["test"]["bpc"] for r in by_v[v]]),
        reverse=True,  # worse on bottom, best (lowest BPC) on top
    )
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 7.4),
        gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.44},
    )

    # Panel A: learning curves (val BPC)
    cmap = plt.cm.tab10
    for idx, v in enumerate(reversed(order)):
        rs = by_v[v]
        steps = sorted({pt["step"] for r in rs for pt in r["curve"]})
        means = []
        valid_steps = []
        for st in steps:
            vals = [pt["bpc"] for r in rs for pt in r["curve"] if pt["step"] == st]
            if len(vals) == len(rs):
                valid_steps.append(st)
                means.append(np.mean(vals))
        lw = 2.4 if v in ("loop_gated", "spin_gated4", "nnt_stack", "loop") else 1.4
        alpha = 0.95 if lw > 2 else 0.72
        ax1.plot(valid_steps, means, label=f"{v}", color=FAMILY_COLOR[FAMILY_OF[v]] if v in ("loop", "spin_gated4", "nnt_stack") else cmap(idx % 10), linewidth=lw, alpha=alpha)
    ax1.axvline(2048, color="#64748B", linestyle=":", linewidth=1.1, label="Fim v2/v3 (2.048)")
    ax1.set_xlabel("Passos de treino (batch = 32)")
    ax1.set_ylabel("BPC de validação (menor = melhor)")
    ax1.set_title("A. Curvas de aprendizado (2.048 → 8.192 passos)", pad=10)
    ax1.grid(True, zorder=0)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=2)

    # Panel B: final test BPC bars
    y = np.arange(len(order))
    bpc_m = [np.mean([r["test"]["bpc"] for r in by_v[v]]) for v in order]
    bpc_s = [np.std([r["test"]["bpc"] for r in by_v[v]], ddof=1) for v in order]
    colors = [FAMILY_COLOR[FAMILY_OF[v]] for v in order]
    bars = ax2.barh(y, bpc_m, color=colors, height=0.66, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
    ax2.errorbar(bpc_m, y, xerr=bpc_s, fmt="none", ecolor="#334155", elinewidth=1.0, capsize=2.5, zorder=4)
    lo = max(1.0, min(bpc_m) - 0.12)
    hi = max(bpc_m) + 0.08
    ax2.set_xlim(lo, hi)
    for b, m, s, v in zip(bars, bpc_m, bpc_s, order):
        st_m = int(np.mean([r["best_step"] for r in by_v[v]]))
        ax2.text(m + s + 0.004, b.get_y() + b.get_height() / 2, f"{m:.4f} (step {st_m})", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax2.set_yticks(y)
    ax2.set_yticklabels([LABEL[v] for v in order], fontsize=9)
    ax2.set_xlabel(f"BPC de teste final (menor = melhor; eixo ampliado {lo:.2f}–{hi:.2f}) — DP amostral n=3")
    ax2.set_title("B. Teste final WikiText-2 (melhor val ≤ 8.192)", pad=10)
    ax2.grid(axis="x", zorder=0)

    fig.text(
        0.5, 0.012,
        "Nota: 10/11 modelos ainda melhoravam no passo 8.192 (Δ val > 0.005). Painel A usa cores distintas por modelo; Painel B usa cor por família. linear4, isolated4 e isolated9 omitidos nesta extensão.",
        ha="center", fontsize=8.0, color="#475569", style="italic",
    )

    fig.suptitle(
        "Linguagem em Inglês (WikiText-2 char) — Treino Estendido até 8.192 passos (~250k params)",
        fontsize=14, fontweight="bold", y=0.98, color="#0F172A",
    )
    fig.legend(
        handles=family_legend(), loc="upper center", bbox_to_anchor=(0.5, 0.935),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5,
    )
    plt.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.10)
    out = OUT / "final_lm_limit.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_tradeoff():
    mqar = json.loads(Path("results_calibrated/mqar_calibrated.json").read_text())
    maze = json.loads(Path("results_calibrated/maze_calibrated.json").read_text())
    g = str(mqar["selected_gaps"])
    d = str(maze["selected_length"])
    speeds = load_lm_speed()

    models = sorted(set(mqar["test"][g]["scores"]) & set(maze["test"][d]["scores"]) & set(speeds))
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    offsets = {
        "base": (-34, 8),
        "base_v2": (7, 4),
        "isolated9": (7, -11),
        "isolated4": (7, 5),
        "linear4": (7, 4),
        "nnt_stack": (-6, -15),
    }
    for v in models:
        x = speeds[v]
        mq = float(np.mean([r["all"] for r in mqar["test"][g]["scores"][v]["seeds"]]))
        mz = float(maze["test"][d]["scores"][v]["mean"])
        y = 0.5 * (mq + mz)
        c = FAMILY_COLOR[FAMILY_OF[v]]
        ax.scatter(x, y, s=110, color=c, edgecolor="#FFFFFF", linewidth=1.2, zorder=4)
        ox, oy = offsets.get(v, (7, 4))
        ax.annotate(
            v, (x, y), xytext=(ox, oy), textcoords="offset points",
            fontsize=9, fontweight="bold", color="#0F172A",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Velocidade no LM (exemplos/s, escala log — maior = mais rápido)")
    ax.set_ylabel(f"Média MQAR ({g}g) + Maze (len={d}) (%)")
    ax.set_title("Fronteira Qualidade × Velocidade (14 modelos, ~250k params)", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, which="both", zorder=0)
    ax.legend(handles=family_legend(), loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5)
    fig.text(
        0.5, 0.015,
        "Nota: velocidades do lote v3 (base_v2, spin_gated4, macro9_v2, loop_gated) medidas em FP32 puro (sem TF32); v2 e blocos NNT usaram TF32.",
        ha="center", fontsize=8.5, color="#475569", style="italic",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = OUT / "final_tradeoff.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_mqar()
    plot_maze()
    plot_lm()
    plot_tradeoff()
