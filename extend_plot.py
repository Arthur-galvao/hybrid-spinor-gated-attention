"""Gráficos, tabela e CSV do treino extra em inglês, do passo 2048 ao fim."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from v2_report import BLUE, GREEN, INK, MUTED, NAMES, number

ROOT = Path("results_extra")
SEEDS = (101, 102, 103)
START = 2048
STRIDE = 512
BASELINE = "loop"
VALUES = ("accuracy", "bpc", "loss")


def read_entry(root: Path, seed: int, variant: str) -> tuple[dict[int, dict[str, float]], float | None]:
    path = root / f"lm_{seed}_{variant}.json"
    raw = json.loads(path.read_text(encoding="utf8"))
    if "task" in raw:
        assert raw["task"] == "lm", path
    if "seed" in raw:
        assert raw["seed"] == seed, path
    if "variant" in raw:
        assert raw["variant"] == variant, path
    curve = raw["curve"]
    assert isinstance(curve, list) and curve, path
    out: dict[int, dict[str, float]] = {}
    steps: list[int] = []
    for item in curve:
        step = item["step"]
        assert isinstance(step, int) and not isinstance(step, bool), path
        vals = {k: float(item[k]) for k in VALUES}
        assert all(np.isfinite(v) for v in vals.values()), path
        assert 0 <= vals["accuracy"] <= 100, path
        assert step not in out, path
        out[step] = vals
        steps.append(step)
    assert steps[0] == START, path
    assert all(b - a == STRIDE for a, b in itertools.pairwise(steps)), path
    test_bpc = None
    if isinstance(raw.get("test"), dict) and "bpc" in raw["test"]:
        val = float(raw["test"]["bpc"])
        assert np.isfinite(val), path
        test_bpc = val
    return out, test_bpc


def read_curve(root: Path, seed: int, variant: str) -> dict[int, dict[str, float]]:
    curve, _ = read_entry(root, seed, variant)
    return curve


def load_with_test(
    root: Path,
) -> tuple[
    dict[str, dict[int, dict[int, dict[str, float]]]],
    dict[str, dict[int, float | None]],
]:
    """Lê os três treinos de cada modelo; o modelo de referência é obrigatório."""
    assert BASELINE in NAMES, "Referência ausente em v2_report.NAMES"
    curves: dict[str, dict[int, dict[int, dict[str, float]]]] = {}
    tests: dict[str, dict[int, float | None]] = {}
    for v in NAMES:
        curves[v] = {}
        tests[v] = {}
        for s in SEEDS:
            c, t = read_entry(root, s, v)
            curves[v][s] = c
            tests[v][s] = t
    return curves, tests


def load(root: Path) -> dict[str, dict[int, dict[int, dict[str, float]]]]:
    curves, _ = load_with_test(root)
    return curves


def aggregate(
    data: dict[str, dict[int, dict[int, dict[str, float]]]],
) -> dict[str, list[dict[str, float | int]]]:
    """Média por passo só quando os três treinos têm esse passo; sem estimativas."""
    out: dict[str, list[dict[str, float | int]]] = {}
    for variant, by_seed in data.items():
        common = sorted(set.intersection(*(set(by_seed[s]) for s in SEEDS)))
        assert common, variant
        rows: list[dict[str, float | int]] = []
        for step in common:
            row: dict[str, float | int] = {"step": step}
            for key in VALUES:
                vals = [by_seed[s][step][key] for s in SEEDS]
                row[f"{key}_media"] = float(np.mean(vals))
                row[f"{key}_min"] = min(vals)
                row[f"{key}_max"] = max(vals)
            rows.append(row)
        out[variant] = rows
    return out


def gains(
    agg: dict[str, list[dict[str, float | int]]],
    tests: dict[str, dict[int, float | None]] | None = None,
) -> list[dict[str, str | float | int | None]]:
    """Compara o início, o melhor passo e o último passo comum à referência."""
    ref = {int(r["step"]): float(r["bpc_media"]) for r in agg[BASELINE]}
    out: list[dict[str, str | float | int | None]] = []
    for variant, rows in agg.items():
        by_step = {int(r["step"]): r for r in rows}
        start = by_step[START]
        best = min(rows, key=lambda r: float(r["bpc_media"]))
        end = rows[-1]
        shared = sorted(set(by_step) & set(ref))
        assert shared, variant
        cmp_step = shared[-1]
        ref_bpc = ref[cmp_step]
        own_bpc = float(by_step[cmp_step]["bpc_media"])
        tvals = (
            [t for t in tests[variant].values() if t is not None]
            if tests and variant in tests
            else []
        )
        out.append(
            {
                "variant": variant,
                "name": NAMES[variant],
                "start_bpc": float(start["bpc_media"]),
                "best_step": int(best["step"]),
                "best_bpc": float(best["bpc_media"]),
                "drop": float(start["bpc_media"]) - float(best["bpc_media"]),
                "end_step": int(end["step"]),
                "end_bpc": float(end["bpc_media"]),
                "cmp_step": cmp_step,
                "ref_bpc": ref_bpc,
                "advantage": ref_bpc - own_bpc,
                "test_bpc": float(np.mean(tvals)) if len(tvals) == len(SEEDS) else None,
                "test_min": min(tvals) if len(tvals) == len(SEEDS) else None,
                "test_max": max(tvals) if len(tvals) == len(SEEDS) else None,
            }
        )
    return out


def export_csv(
    agg: dict[str, list[dict[str, float | int]]],
    summary: list[dict[str, str | float | int]],
    out: Path,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "ganhos.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp, delimiter=";")
        w.writerow(
            [
                "Modelo",
                "Bits/caractere no início (passo 2048)",
                "Passo com menor valor",
                "Menor bits/caractere",
                "Queda desde o início",
                "Último passo",
                "Bits/caractere no último passo",
                "Passo da comparação",
                "Bits/caractere da referência",
                "Vantagem sobre a referência",
                "Teste bits/caractere (média)",
                "Teste menor",
                "Teste maior",
            ]
        )
        for row in summary:
            w.writerow(
                [
                    row["name"],
                    number(float(row["start_bpc"]), 3),
                    row["best_step"],
                    number(float(row["best_bpc"]), 3),
                    number(float(row["drop"]), 3),
                    row["end_step"],
                    number(float(row["end_bpc"]), 3),
                    row["cmp_step"],
                    number(float(row["ref_bpc"]), 3),
                    number(float(row["advantage"]), 3),
                    number(float(row["test_bpc"]), 3) if row.get("test_bpc") is not None else "",
                    number(float(row["test_min"]), 3) if row.get("test_min") is not None else "",
                    number(float(row["test_max"]), 3) if row.get("test_max") is not None else "",
                ]
            )
    with (out / "curvas.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp, delimiter=";")
        w.writerow(
            [
                "Modelo",
                "Passo",
                "Média bits/caractere",
                "Menor bits/caractere",
                "Maior bits/caractere",
                "Média acerto (%)",
                "Média perda",
                "Treinos",
            ]
        )
        for variant, rows in agg.items():
            for r in rows:
                w.writerow(
                    [
                        NAMES[variant],
                        r["step"],
                        number(float(r["bpc_media"]), 3),
                        number(float(r["bpc_min"]), 3),
                        number(float(r["bpc_max"]), 3),
                        number(float(r["accuracy_media"]), 1),
                        number(float(r["loss_media"]), 3),
                        len(SEEDS),
                    ]
                )


def draw_table(
    fig: plt.Figure,
    summary: list[dict[str, str | float | int]],
    rect: tuple[float, float, float, float],
) -> None:
    ax = fig.add_axes(rect)
    ax.axis("off")
    headers = (
        "Modelo",
        "Início\nbits/car.",
        "Melhor\npasso",
        "Menor\nbits/car.",
        "Queda\ndesde 2048",
        "Último\npasso",
        "Passo\ncomum",
        "Teste\nbits/car.",
        "Ganho sobre\na referência",
    )
    widths = (0.25, 0.095, 0.082, 0.095, 0.10, 0.082, 0.082, 0.105, 0.109)
    xs = np.cumsum((0.0, *widths))
    header_h = 0.14
    row_h = (1 - header_h) / len(summary)
    best_drop = max(float(r["drop"]) for r in summary)
    advs = [
        float(r["advantage"]) for r in summary if r["variant"] != BASELINE
    ]
    best_adv = max(advs) if any(a > 0 for a in advs) else None

    ax.add_patch(
        Rectangle((0, 1 - header_h), 1, header_h, facecolor="#e4edf6", edgecolor="none")
    )
    for j, label in enumerate(headers):
        ax.text(
            xs[j] + (0.008 if j == 0 else widths[j] / 2),
            1 - header_h / 2,
            label,
            ha="left" if j == 0 else "center",
            va="center",
            fontsize=11.5,
            weight="bold",
            color=INK,
        )

    for i, row in enumerate(summary):
        y = 1 - header_h - (i + 1) * row_h
        bg = "#f5f8fc" if i % 2 else "white"
        ax.add_patch(Rectangle((0, y), 1, row_h, facecolor=bg, edgecolor="none"))
        ax.plot([0, 1], [y, y], color="#dce4eb", lw=0.8)
        cells = (
            str(row["name"]),
            number(float(row["start_bpc"]), 3),
            str(row["best_step"]),
            number(float(row["best_bpc"]), 3),
            number(float(row["drop"]), 3),
            str(row["end_step"]),
            str(row["cmp_step"]),
            number(float(row["test_bpc"]), 3)
            if row.get("test_bpc") is not None
            else number(float(row["ref_bpc"]), 3),
            number(float(row["advantage"]), 3),
        )
        for j, text in enumerate(cells):
            highlight = (j == 4 and float(row["drop"]) == best_drop and best_drop > 0) or (
                j == 8 and best_adv is not None and float(row["advantage"]) == best_adv
            )
            ax.text(
                xs[j] + (0.008 if j == 0 else widths[j] / 2),
                y + row_h / 2,
                text,
                ha="left" if j == 0 else "center",
                va="center",
                fontsize=11.5,
                color=GREEN if highlight else INK,
                weight="bold" if highlight or j == 0 else "normal",
            )


def plot(
    agg: dict[str, list[dict[str, float | int]]],
    summary: list[dict[str, str | float | int]],
    out: Path,
) -> None:
    fig = plt.figure(figsize=(19, 18), facecolor="white")
    fig.text(
        0.035,
        0.965,
        "Treino extra em inglês: do passo 2048 ao fim",
        fontsize=25,
        weight="bold",
        va="top",
    )
    fig.text(
        0.035,
        0.918,
        "Média dos treinos 101, 102 e 103   •   Quanto mais baixa a linha, melhor a previsão do próximo caractere",
        fontsize=14,
        color=MUTED,
        va="top",
    )

    gs = fig.add_gridspec(
        2, 4, top=0.835, bottom=0.46, left=0.065, right=0.97, hspace=0.52, wspace=0.27
    )
    handles: list[Artist] = []
    labels: list[str] = []
    axes = [fig.add_subplot(gs[i // 4, i % 4]) for i in range(len(NAMES))]
    for i, ((variant, rows), ax) in enumerate(zip(agg.items(), axes, strict=True)):
        xs = [int(r["step"]) for r in rows]
        ys = [float(r["bpc_media"]) for r in rows]
        lo = [float(r["bpc_min"]) for r in rows]
        hi = [float(r["bpc_max"]) for r in rows]
        span = max(max(hi) - min(lo), 0.05)
        span_x = max(xs[-1] - xs[0], STRIDE)
        band = ax.fill_between(
            xs,
            lo,
            hi,
            color=GREEN,
            alpha=0.15,
            linewidth=0,
            label="Faixa entre os três treinos",
        )
        (line,) = ax.plot(
            xs, ys, color=GREEN, lw=2.6, marker="o", ms=4.5, label="Média dos três treinos"
        )
        if not handles:
            handles = [line, band]
            labels = ["Média dos três treinos", "Faixa entre os três treinos"]
        if variant != BASELINE:
            ref = {int(r["step"]): float(r["bpc_media"]) for r in agg[BASELINE]}
            ref_xs = [s for s in xs if s in ref]
            (ref_line,) = ax.plot(
                ref_xs,
                [ref[s] for s in ref_xs],
                color=BLUE,
                lw=1.8,
                ls="--",
                label="Transformer em ciclos (referência)",
            )
            if len(handles) == 2:
                handles.append(ref_line)
                labels.append("Transformer em ciclos (referência)")

        best = min(rows, key=lambda r: float(r["bpc_media"]))
        bx, by = int(best["step"]), float(best["bpc_media"])
        ax.plot(bx, by, "o", ms=9, color=GREEN, mec="white", mew=1.2, zorder=5)
        above = by < min(lo) + 0.55 * (max(hi) - min(lo))
        ax.annotate(
            f"menor: {number(by, 3)}\npasso {bx}",
            xy=(bx, by),
            xytext=(0, 9 if above else -9),
            textcoords="offset points",
            ha="right" if bx == xs[-1] else ("left" if bx == xs[0] else "center"),
            va="bottom" if above else "top",
            fontsize=10,
            weight="bold",
            color=GREEN,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
        )
        ax.set_ylim(min(lo) - 0.14 * span, max(hi) + 0.28 * span)
        ax.set_xlim(xs[0] - 0.04 * span_x, xs[-1] + 0.04 * span_x)
        ax.set_title(NAMES[variant], loc="left", fontsize=13, weight="bold", pad=9)
        ax.grid(axis="y", color="#dce4eb", lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x)}"))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: number(x, 2)))
        ax.tick_params(length=0, pad=5, labelsize=10.5)
        if i % 4 == 0:
            ax.set_ylabel("bits/caractere", fontsize=11, color=MUTED, labelpad=6)
        if i // 4 == 1:
            ax.set_xlabel("passo", fontsize=11, color=MUTED, labelpad=6)

    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.88),
        ncol=3,
        frameon=False,
        fontsize=11.5,
    )
    fig.text(
        0.035,
        0.385,
        "Ganhos do treino extra (bits por caractere; menor é melhor)",
        fontsize=18,
        weight="bold",
        va="top",
    )
    draw_table(fig, summary, (0.035, 0.085, 0.93, 0.27))
    fig.text(
        0.035,
        0.055,
        "O ponto verde marca o passo com o menor valor de cada modelo. Queda e ganho positivos significam menos bits por caractere, ou seja, previsão melhor.",
        fontsize=11,
        color=MUTED,
        va="top",
    )
    fig.text(
        0.035,
        0.028,
        "A referência é o Transformer em ciclos, comparada no último passo comum a cada modelo. Só entram médias dos três treinos nos passos em que todos têm dados; nenhum valor faltante foi estimado.",
        fontsize=11,
        color=MUTED,
        va="top",
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "ganhos.png", dpi=148, facecolor="white")
    plt.close(fig)


def build(root: Path, out: Path) -> None:
    data, tests = load_with_test(root)
    agg = aggregate(data)
    summary = gains(agg, tests)
    export_csv(agg, summary, out)
    plot(agg, summary, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", type=Path, default=ROOT)
    parser.add_argument("--saida", type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.entrada, args.saida)


if __name__ == "__main__":
    main()
