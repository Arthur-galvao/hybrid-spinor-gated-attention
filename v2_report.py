"""Build a self-contained PT-BR report from completed checkpoints only."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator

from v2_run import SEEDS

ROOT = Path("results_v2")
NAMES = {
    "loop": "Transformer em ciclos",
    "base": "Híbrido TALA",
    "isolated4": "4 sem troca direta",
    "linear4": "4 com troca fixa",
    "mars4": "4 com troca dinâmica",
    "isolated9": "9 sem troca direta",
    "mars9": "9 com troca dinâmica",
    "macro9": "9 com grupos",
}
TASKS = {"lm": "Inglês", "mqar": "Memória", "maze": "Labirintos"}
INK = "#172e43"
MUTED = "#43596c"
BLUE = "#2153b0"
GREEN = "#007465"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)


def number(x, digits=1):
    return f"{x:.{digits}f}".replace(".", ",")


def read():
    data = {}
    distance = json.loads((ROOT / "distancia.txt").read_text())
    challenge = json.loads((ROOT / "desafio.txt").read_text())
    for task in TASKS:
        for v in NAMES:
            for seed in SEEDS:
                path = ROOT / f"{task}_{seed}_{v}.json"
                r = json.loads(path.read_text())
                assert path.with_suffix(".pt").stat().st_size > 900000
                assert (r["task"], r["seed"], r["variant"]) == (task, seed, v)
                assert len(r["curve"]) == 9 and r["curve"][-1]["step"] == r["steps"]
                assert (
                    min(r["curve"], key=lambda m: m["loss"])["step"] == r["best_step"]
                )
                if task == "mqar":
                    r["stress"] = json.loads(path.with_suffix(".stress").read_text())
                    r["missing"] = json.loads(path.with_suffix(".missing").read_text())
                    r["hard"] = challenge["scores"][v][SEEDS.index(seed)]
                if task == "maze":
                    r["medium"] = distance["scores"][v][SEEDS.index(seed)]
                data[task, v, seed] = r
    return data


def series(data):
    out = {}

    def add(key, task, title, unit, fn, description):
        vals = np.array([[fn(data[task, v, s]) for s in SEEDS] for v in NAMES])
        assert np.isfinite(vals).all()
        out[key] = {
            "title": title,
            "unit": unit,
            "values": vals.tolist(),
            "description": description,
        }

    challenge = json.loads((ROOT / "desafio.txt").read_text())
    rule = (
        f"{challenge['pairs']} pares e 64 distrações. Em {challenge['gaps']} pares, uma distração separa a chave do valor. "
        "A dificuldade foi escolhida na calibração. O teste usa 4.096 sequências novas."
    )
    add(
        "hard",
        "mqar",
        "Desafio · acerto por pergunta",
        "%",
        lambda r: r["hard"]["accuracy"],
        rule,
    )
    add(
        "hard_full",
        "mqar",
        "Desafio · 4 respostas certas",
        "%",
        lambda r: r["hard"]["all_four"],
        rule,
    )
    for i, dist in enumerate([16, 64]):
        for key, label, desc in [
            (
                "missing_confident_90",
                "Invenções confiantes",
                "A chave não está na lista. Percentual de respostas com probabilidade de pelo menos 90%. O modelo sempre precisa escolher um valor.",
            ),
            (
                "missing_accepted",
                "Invenções após filtro",
                "Fração de perguntas sem resposta que ainda passam pelo filtro. O limite foi calibrado para responder a cerca de 90% das perguntas válidas.",
            ),
            (
                "valid_coverage",
                "Válidas respondidas",
                "Perguntas com resposta que passaram pelo filtro. Mede o custo de permitir recusa.",
            ),
            (
                "valid_correct_accepted",
                "Válidas certas após filtro",
                "Percentual de todas as perguntas válidas que foram respondidas corretamente e passaram pelo filtro.",
            ),
        ]:
            add(
                key + str(dist),
                "mqar",
                f"{label} · {dist} distrações",
                "%",
                lambda r, idx=i, k=key: r["missing"][idx][k],
                desc + " São 2.048 perguntas por condição e rodada.",
            )
    add(
        "acc",
        "lm",
        "Inglês · próximo caractere",
        "%",
        lambda r: r["test"][0]["accuracy"],
        "WikiText-2. Cada rodada avaliou 327.680 previsões em trechos separados para teste.",
    )
    add(
        "bpc",
        "lm",
        "Inglês · bits por caractere",
        "bits",
        lambda r: r["test"][0]["bpc"],
        "Quanto menos bits por caractere, melhor o modelo prevê o texto, inclusive quando há várias continuações possíveis.",
    )
    for idx, name, dist in [(0, "short", 16), (1, "long", 64)]:
        add(
            name,
            "mqar",
            f"Memória · 8 pares e {dist} distrações",
            "%",
            lambda r, i=idx: r["test"][i]["accuracy"],
            "Oito valores distintos. Cada teste contém 2.048 sequências com quatro perguntas. Escolher ao acaso entre os oito valores vistos dá 12,5% em média.",
        )
    add(
        "full",
        "mqar",
        "Memória · 4 respostas certas",
        "%",
        lambda r: r["test"][1]["all_four"],
        "Porcentagem de sequências com as quatro respostas certas, após 64 distrações.",
    )
    for i, n in enumerate([8, 12, 16]):
        add(
            f"stress{n}",
            "mqar",
            f"Memória extra · {n} pares",
            "%",
            lambda r, i=i: r["stress"][i]["accuracy"],
            "Teste adicional com os pesos salvos e 64 distrações. As perguntas e as respostas são as mesmas para 8, 12 e 16 pares. O treino usou só 8 pares.",
        )
    distance = json.loads((ROOT / "distancia.txt").read_text())["length"]
    add(
        "medium",
        "maze",
        f"Labirintos · {distance} passos",
        "%",
        lambda r: r["medium"],
        "Distância selecionada com outros mapas para aproximar a melhor média de 70%. Teste em 1.536 mapas inéditos.",
    )
    for i, k, l in [(0, "id", "6 a 14"), (1, "ood", "18 a 34")]:
        add(
            k,
            "maze",
            f"Labirintos · {l} passos",
            "%",
            lambda r, i=i: r["test"][i]["accuracy"],
            "Taxa de chegada ao destino em 2.000 mapas inéditos de 9 × 9. No treino, os caminhos tinham de 6 a 14 passos.",
        )
    for task, name in TASKS.items():
        add(
            task + "_speed",
            task,
            name + " · exemplos por segundo",
            "ex/s",
            lambda r: r["examples_s"],
            "Velocidade de treino medida com um modelo por vez na RTX 5060 Ti, após a avaliação.",
        )
        add(
            task + "_mem",
            task,
            name + " · memória alocada",
            "MiB",
            lambda r: r["peak_mb"],
            "Aumento do pico de memória alocada pelo PyTorch ao preparar o treino. Exclui os dados comuns e o ambiente da GPU.",
        )
    return out


def export(metrics):
    with (ROOT / "medias.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            ["Medida", "Unidade", "Modelo", "Média", "Rodada 1", "Rodada 2", "Rodada 3"]
        )
        for m in metrics.values():
            for name, values in zip(NAMES.values(), m["values"], strict=True):
                w.writerow(
                    [
                        m["title"],
                        m["unit"],
                        name,
                        *[number(x, 5) for x in [np.mean(values), *values]],
                    ]
                )
    html = Path("v2_template.html").read_text(encoding="utf8")
    (ROOT / "painel.html").write_text(
        html.replace(
            "/*DATA*/", json.dumps([list(NAMES.values()), metrics], ensure_ascii=False)
        ),
        encoding="utf8",
    )


def dots(metrics, keys, file, title, subtitle):
    fig, axes = plt.subplots(3, 2, figsize=(18, 15))
    fig.subplots_adjust(
        left=0.16, right=0.925, top=0.84, bottom=0.085, hspace=0.5, wspace=0.65
    )
    fig.text(0.033, 0.945, title, fontsize=25, weight="bold")
    fig.text(0.033, 0.903, subtitle, color=MUTED, fontsize=14)
    for ax, key in zip(axes.flat, keys, strict=True):
        m = metrics[key]
        a = np.array(m["values"])
        mean = a.mean(1)
        lo, hi = a.min(), a.max()
        unit = m["unit"]
        d = {"%": 1, "bits": 3, "ex/s": 0, "MiB": 0}[unit]
        span = max(hi - lo, 0.5 if unit == "%" else 0.001)
        left = max(0, lo - 0.08 * span)
        right = hi + 0.08 * span
        if unit == "%" and hi > 99:
            right = 100 + 0.05 * span
        ax.set_xlim(left, right)
        ax.set_ylim(7.6, -0.6)
        ax.axvline(mean[0], color=BLUE, alpha=0.48, ls="--")
        ax.grid(axis="x", color="#dce4eb")
        ax.set_axisbelow(True)
        for i, (mu, raw) in enumerate(zip(mean, a, strict=True)):
            color = BLUE if not i else GREEN
            ax.hlines(i, min(raw), max(raw), color=color, lw=3, alpha=0.6)
            ax.scatter(raw, [i] * 3, color=color, alpha=0.55, s=14)
            ax.scatter(
                [mu], [i], s=79, color=color, zorder=4, edgecolor="white", lw=0.7
            )
            ax.text(
                1.02,
                i,
                number(mu, d) + ("%" if unit == "%" else ""),
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
                weight="bold",
                fontsize=12.5,
            )
        ax.set_yticks(range(8), list(NAMES.values()), fontsize=12)
        ax.xaxis.set_major_locator(MaxNLocator(5, prune="both"))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos, d=d: number(x, d)))
        ax.tick_params(length=0, pad=6)
        direction = (
            "↓ menor é melhor"
            if unit in ("bits", "MiB") or key.startswith("missing")
            else "↑ maior é melhor"
        )
        ax.set_title(
            m["title"] + "   " + direction,
            loc="left",
            fontsize=13,
            weight="bold",
            pad=12,
        )
    fig.text(
        0.033,
        0.027,
        "Azul = Transformer de referência. Os números 4 e 9 indicam células por posição. Cada painel usa uma escala própria. As faixas mostram variação entre treinos.",
        color=MUTED,
    )
    fig.savefig(ROOT / file, dpi=148)
    plt.close(fig)


def learning(data):
    fig, axes = plt.subplots(3, 1, figsize=(17, 14))
    fig.subplots_adjust(left=0.21, right=0.97, top=0.832, bottom=0.075, hspace=0.58)
    fig.text(
        0.035, 0.948, "Em que ponto cada modelo aprendeu?", fontsize=25, weight="bold"
    )
    fig.text(
        0.035,
        0.906,
        "Acerto na validação ao longo do treino   •   Média de três rodadas   •   Verde mais intenso indica maior acerto dentro da tarefa",
        fontsize=14,
        color=MUTED,
    )
    cmap = LinearSegmentedColormap.from_list("mint", ["#f2f6fb", "#b2e7de", "#007469"])
    for ax, (t, name) in zip(axes, TASKS.items(), strict=True):
        mat = np.array(
            [
                [[r["accuracy"] for r in data[t, v, s]["curve"]] for s in SEEDS]
                for v in NAMES
            ]
        ).mean(1)
        ax.imshow(mat, aspect="auto", cmap=cmap)
        ax.set_yticks(range(8), list(NAMES.values()), fontsize=13)
        steps = [r["step"] for r in data[t, "loop", SEEDS[0]]["curve"]]
        ax.set_xticks(range(9), ["Início"] + [str(s) for s in steps[1:]], fontsize=13)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=8)
        ax.set_title(
            name + "   /   nº de atualizações",
            loc="left",
            weight="bold",
            fontsize=17,
            pad=13,
        )
        for (i, j), val in np.ndenumerate(mat):
            col = "white" if val > mat.min() + 0.8 * np.ptp(mat) else INK
            ax.text(
                j,
                i,
                number(val) + "%",
                ha="center",
                va="center",
                color=col,
                weight="bold",
            )
    fig.text(
        0.035,
        0.027,
        "Na memória há 8 pares e 16 distrações. Os labirintos de validação têm caminhos de 6 a 14 passos. O teste final usa exemplos separados.",
        color=MUTED,
    )
    fig.savefig(ROOT / "aprendizado.png", dpi=148)
    plt.close(fig)


if __name__ == "__main__":
    data = read()
    ms = series(data)
    export(ms)
    dots(
        ms,
        ["short", "long", "stress12", "stress16", "hard", "hard_full"],
        "memoria.png",
        "Do treino com oito pares ao desafio",
        "Médias de três treinos   •   No desafio, distrações podem aparecer entre a chave e o valor   •   A última medida exige acertar as quatro perguntas",
    )
    dots(
        ms,
        [
            k + str(d)
            for k in (
                "missing_confident_90",
                "missing_accepted",
                "valid_correct_accepted",
            )
            for d in (16, 64)
        ],
        "alucinacao.png",
        "Quando a informação está ausente",
        "Topo = confiança de pelo menos 90%   •   Meio = invenções que passaram pelo filtro   •   Base = respostas certas preservadas entre as perguntas válidas",
    )
    dots(
        ms,
        ["acc", "bpc", "hard", "medium", "id", "ood"],
        "qualidade.png",
        "Resultado nos testes finais",
        "Ponto grande = média de três treinos   •   Traço = mínimo e máximo   •   Dados de teste separados da validação",
    )
    dots(
        ms,
        [t + k for t in TASKS for k in ("_speed", "_mem")],
        "custo.png",
        "Velocidade e uso de memória na RTX 5060 Ti",
        "Velocidade medida individualmente   •   Memória adicional alocada pelo PyTorch para o treino   •   Ponto grande = média de três treinos",
    )
    learning(data)
