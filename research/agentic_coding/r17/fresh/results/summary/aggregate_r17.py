#!/usr/bin/env python3
"""Aggregate the frozen R17 fresh paired reports. No training or inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev, median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

NATIVE = "hexode_local_global_overwrite"
ADDITIVE = NATIVE + "_additive"
SEEDS = [913, 914, 915, 916]
KEYS = ("bpc", "byte_correct", "word_exact", "train_seconds", "peak_process_rss_mib")
LABELS = {"native":"Nativo (Spinor)", "additive":"Aditivo normalizado"}
COLORS = {"native":"#146B8B", "additive":"#BD5B21"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
    "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor":"#A4ABB5", "axes.labelcolor":"#203144", "xtick.color":"#203144",
    "ytick.color":"#203144", "text.color":"#132942", "figure.facecolor":"white",
    "axes.facecolor":"white", "svg.fonttype":"none", "svg.hashsalt":"R17-gutenberg-20261230"
})
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def exact_close(x,y): return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10)
def stat(xs):
    return {"mean":mean(xs), "sample_sd":stdev(xs) if len(xs)>1 else None,
            "median":median(xs),"min":min(xs),"max":max(xs)}
def get_report(folder, name, seed, manifest):
    filename = name + ".json"
    p = folder / filename
    assert manifest[filename] == sha(p), f"report SHA mismatch: {p}"
    r = json.loads(p.read_bytes())
    c, t = r["config"], r["trace"]
    d, budget = t[-1]["dev"], r["actual_train_budget"]
    assert c["name"] == name and c["seed"] == seed
    assert c["steps"] == 1200 and c["batch"] == 8 and c["context"] == 64 and c["params"] == 250096
    assert c["torch"] == "2.16.0+cpu" and c["numpy"] == "2.3.5" and c["python"].startswith("3.12.16")
    assert c["train_ascii_bytes"] == 1991367 and c["train_stories"] == 2211
    assert c["dev_ascii_bytes"] == 216152 and c["dev_stories"] == 240 and c["validation_windows"] == 240
    assert c["data_hashes"]["stats.json"] == "ab1cc1c7f64dc032a5c4703693fed4f83e8aef0ce0442a9b6ba278048e9a3da4"
    assert c["validation_digest"] == "ec5442bf8fc3f2115a67ac30863d220a4e6aee6aa87f572d00ff4cb2b8997b3d"
    assert budget["updates"] == 1200 and budget["ascii_labels"] == 614400 and budget == c["sampler"]["1200"]
    assert [x["step"] for x in t] == [0,100,200,300,600,900,1200]
    for x in t[1:]: assert x["actual_budget"] == c["sampler"][str(x["step"])]
    assert d["ascii_labels"] == 15360 and d["word_n"] == 128 and c["word_tasks"] == 128
    assert exact_close(d["bpc"],d["nll_nats"]/math.log(2))
    assert exact_close(d["next_byte_accuracy"],d["next_byte_correct"]/15360)
    assert exact_close(d["word_exact_accuracy"],d["word_exact"]/128)
    assert all(math.isfinite(x) for x in [d["bpc"],r["train_seconds"],r["peak_process_rss_mib"]])
    assert r["source_data_rechecked"] and not r["gpu_vram_measured"]
    assert r["analytic_fp32_bytes"]["subtotal"] == 4001536
    return r, {"filename":filename, "sha256":sha(p), "review_sha256":c["review_sha256"],
        "bpc":d["bpc"], "byte_correct":d["next_byte_correct"], "byte_accuracy":d["next_byte_accuracy"],
        "word_exact":d["word_exact"],"word_accuracy":d["word_exact_accuracy"],
        "train_seconds":r["train_seconds"], "peak_process_rss_mib":r["peak_process_rss_mib"],
        "initialization_digest":c["initialization_digest"], "sampler_digest":budget["digest"],
        "unique_windows":budget["unique_windows"]}
def gather(inputs, seeds):
    rows=[]
    global_configs=None
    for seed in seeds:
        f=inputs/f"s{seed}"
        manifest=dict((s.split()[1],s.split()[0]) for s in (f/"SHA256SUMS.txt").read_text().splitlines() if s.strip())
        assert set(manifest)=={NATIVE+".json",ADDITIVE+".json"}
        a,n=get_report(f,NATIVE,seed,manifest)
        b,d=get_report(f,ADDITIVE,seed,manifest)
        keys=["seed","steps","batch","context","params","initialization_digest","sampler","data_hashes","validation_digest","python","torch","numpy","objective","lr"]
        assert all(a["config"][k]==b["config"][k] for k in keys), f"pair mismatch s{seed}"
        assert a["actual_train_budget"]==b["actual_train_budget"]
        conf={k:a["config"][k] for k in ["data_hashes","validation_digest","source_pins","steps","batch","context","params","torch","numpy","python","lr","objective"]}
        if global_configs is None: global_configs=conf
        else: assert conf==global_configs, f"global config differs s{seed}"
        rows.append({"seed":seed,"native":n,"additive":d,"delta_additive_minus_native":{k:d[k]-n[k] for k in KEYS}})
    return rows
def summarize(rows, commit):
    return {"study":"R17 fresh paired normalized-additive control on NLTK Gutenberg Selections",
        "source_results_commit":commit,
        "n_pairs":len(rows), "params_each":250096,"updates_each":1200,"train_ascii_labels_each":614400,
        "dev_ascii_labels_each":15360, "word_tasks_each":128, "analytic_fp32_param_grad_adam_bytes":4001536,
        "data_manifest_sha256":"ab1cc1c7f64dc032a5c4703693fed4f83e8aef0ce0442a9b6ba278048e9a3da4",
        "validation_digest":"ec5442bf8fc3f2115a67ac30863d220a4e6aee6aa87f572d00ff4cb2b8997b3d",
        "seeds":rows, "summary":{a:{k:stat([r[a][k] for r in rows]) for k in KEYS} for a in ("native","additive")},
        "paired_delta_additive_minus_native":{k:stat([r["delta_additive_minus_native"][k] for r in rows]) for k in KEYS},
        "bpc_wins":{"native":sum(r["delta_additive_minus_native"]["bpc"]>0 for r in rows),
            "additive":sum(r["delta_additive_minus_native"]["bpc"]<0 for r in rows),
            "ties":sum(r["delta_additive_minus_native"]["bpc"]==0 for r in rows)},
        "scope":{"gpu_vram_measured":False,"iso_flop_claim":False,"cross_corpus_comparison":False,
            "independent_final_test":False,"evaluation_spans_reused_across_seeds":True}}
def fmt(x,d=4): return f"{x:.{d}f}".replace(".",",")
def sgn(x,d=4): return ("+" if x>0 else "")+fmt(x,d)
def report(a, provisional):
    rows=a["seeds"]; n=a["n_pairs"]
    st=a["summary"]; p=a["paired_delta_additive_minus_native"]; w=a["bpc_wins"]
    d=p["bpc"]; winner="controle aditivo" if d["mean"]<0 else "Spinor nativo" if d["mean"]>0 else "nenhum braço"
    rel=100*d["mean"]/st["native"]["bpc"]["mean"]
    text=f"""# R17 — Spinor nativo vs. aditivo normalizado (corpus novo)
{'> RASCUNHO LOCAL: pares incompletos, não publicar.' if provisional else '> Resultado terminal emparelhado: quatro seeds, oito treinos novos.'}

## O que foi isolado

- **Nativo:** três transformações de representação Spinor, seguidas pelas duas passagens HexODE overwrite (Conv/SWA/Conv/GQA), conforme o [protocolo](../../PROTOCOL.md).
- **Controle aditivo:** mesmas projeções, normalização de triplas S², campo local + EMA, gate de amortecimento, pesos iniciais e topologia; a atualização nativa
  `normalize(s − 0,5 (s × H_eff) − 0,75 α s × (s × H_eff))`
  é substituída por `normalize((1 − 0,25 α) s + 0,5 (1+α) H_eff)`. Muda precessão, ganho e resposta radial conjuntamente; não retira toda geometria S² nem isola apenas o produto vetorial.
- Ambos têm 250.096 parâmetros, **três** estágios Spinor/aditivos e oito chamadas de camadas LFM por amostra; mesma forma, não necessariamente FLOPs ou latência.

## Corpus e protocolo

NLTK Gutenberg Selections ([proveniência](../../corpus/PROVENANCE.md)): seis obras no treino (1.991.367 caracteres ASCII, 2.211 segmentos), duas obras de autores distintos no desenvolvimento (216.152 caracteres, 240 segmentos). As janelas de desenvolvimento fixas somam 15.360 alvos de byte; 128 tarefas de continuação literal de palavra. A auditoria não encontrou duplicatas normalizadas de segmentos nem janelas exatas de 65 bytes de desenvolvimento nos prefixos de treino. Não se garante ausência de similaridade semântica.

Cada braço foi treinado do zero com 1.200 atualizações, lote 8 × contexto 64, 614.400 alvos/execução, mesmos sorteios e inicialização dentro de cada seed. AdamW, lr 0,003 (agenda herdada), vocabulário 260. PyTorch 2.16.0+cpu, Python 3.12.16 e NumPy 2.3.5. Fontes, dados, propostas e orçamentos foram auditados; os resultados abaixo são de desenvolvimento, sem seleção da melhor etapa e sem avaliação final independente. O corpus não é TinyStories, então não se comparam os valores absolutos às rodadas anteriores.

## Métrica primária: BPC final (menor é melhor)

| Seed | Nativo | Aditivo | Δ = aditivo − nativo | Menor BPC |
|---:|---:|---:|---:|---|
"""
    for r in rows:
        x,y=r["native"]["bpc"],r["additive"]["bpc"]; delta=y-x
        text+=f'| {r["seed"]} | {fmt(x,6)} | {fmt(y,6)} | {sgn(delta,6)} | {"Aditivo" if delta<0 else "Nativo" if delta>0 else "Empate"} |\n'
    text+=f"""| Média | {fmt(st["native"]["bpc"]["mean"],6)} | {fmt(st["additive"]["bpc"]["mean"],6)} | {sgn(d["mean"],6)} | {winner} |

Desvios-padrão amostrais de BPC por braço: {fmt(st["native"]["bpc"]["sample_sd"],6)} (nativo) e {fmt(st["additive"]["bpc"]["sample_sd"],6)} (aditivo). Desvio-padrão amostral dos deltas: **{fmt(d["sample_sd"],6)}** BPC; mediana {sgn(d["median"],6)}; extremos {sgn(d["min"],6)} a {sgn(d["max"],6)}. Diferença média relativa ao nativo {sgn(rel,3)}%; menor BPC em {w["native"]}/{n} seeds nativo, {w["additive"]}/{n} aditivo, {w["ties"]} empate(s). Diferenças positivas favorecem o nativo; negativas favorecem o aditivo.

![R17 BPC terminal por seed e deltas emparelhados](bpc_por_seed.svg)

## Métricas secundárias e custo medido em CPU

| Seed | Bytes corretos nativo / aditivo (de 15.360) | Palavras exatas nativo / aditivo (de 128) | Tempo nativo / aditivo (s) | RSS pico nativo / aditivo (MiB) |
|---:|---:|---:|---:|---:|
"""
    for r in rows:
        x,y=r["native"],r["additive"]
        text+=f'| {r["seed"]} | {x["byte_correct"]} / {y["byte_correct"]} | {x["word_exact"]} / {y["word_exact"]} | {fmt(x["train_seconds"],2)} / {fmt(y["train_seconds"],2)} | {fmt(x["peak_process_rss_mib"],2)} / {fmt(y["peak_process_rss_mib"],2)} |\n'
    text+="| Média | "+" / ".join(fmt(st[z]["byte_correct"]["mean"],2) for z in ("native","additive"))+" | "+" / ".join(fmt(st[z]["word_exact"]["mean"],2) for z in ("native","additive"))+" | "+" / ".join(fmt(st[z]["train_seconds"]["mean"],2) for z in ("native","additive"))+" | "+" / ".join(fmt(st[z]["peak_process_rss_mib"]["mean"],2) for z in ("native","additive"))+" |\n"
    text+=f"""
![R17 métricas secundárias e custo CPU](metricas_e_recursos.svg)

A ordem de leitura é BPC; acerto literal e consumo CPU são secundários. Os totais não representam {n} conjuntos independentes de exemplos: as mesmas janelas de desenvolvimento são reutilizadas em todas as seeds. As palavras são continuações literais, com outras alternativas textuais possíveis. O tempo foi medido com execução concorrente em CPU, não benchmark isolado. Pico RSS é memória do processo em CPU. Pesos, gradientes e dois momentos AdamW FP32 somam analiticamente **4.001.536 B** (~3,816 MiB) em ambos, sem ativações/runtime. Não se mediu VRAM, nem se testou equivalência a modelo denso de 4B.

## Interpretação

O menor BPC médio observado foi de **{winner}**, com diferença emparelhada de {sgn(d["mean"],6)} BPC (aditivo menos nativo). Este resultado é específico à atualização testada, ao protocolo e ao novo corpus; quatro seeds não demonstram equivalência universal, nem qualidade semântica, raciocínio latente, ganho de VRAM ou contribuição causal isolada da precessão. A normalização S² permanece no controle. Não se deve interpretar a comparação como "Spinor vs. não-Spinor" nem comparar BPC absoluto com R16. O resultado não demonstra que a atualização precessional seja necessária para este nível de qualidade, e tampouco prova que a substituição seja equivalente. O teste seguinte R18 é distinto: mistura de probabilidades versus CE média sob mesma estrutura de trajetórias.

## Revisão independente de identidade ocultada

O revisor final recebeu métricas anonimizadas M/Q; a identidade foi revelada após o parecer (M = nativo, Q = aditivo). Considerou os braços sem vantagem robusta comprovada: M tem BPC médio um pouco menor e menor variabilidade observada, Q venceu duas de quatro seeds e registrou tempo CPU cerca de 3,8% menor (descritivo, não benchmark isolado). Ambos obtiveram 36 acertos literais de palavra em 512 avaliações acumuladas, que reutilizam os mesmos 128 exemplos. A recomendação operacional é manter M como backbone conservador da R18; não é uma vitória estatística nem validação de superioridade arquitetural. A revisão de integridade dos oito relatórios foi separada dessa avaliação anônima.

## Artefatos e integridade

Resultados publicados no commit `{a["source_results_commit"]}`. O arquivo [aggregate.json](aggregate.json) preserva valores completos, hashes SHA-256 dos oito relatórios, gates, digests de inicialização/sorteio e estatísticas. Os relatórios primários e seus manifestos estão em [results/](../). Reproduzir esta agregação (sem treinar): `python aggregate_r17.py --results .. --output . --source-commit {a["source_results_commit"]}`.
"""
    # No accidental ambiguous phrase in final; retain precise stage counts.
    return text.replace("seis execuções distintas? Não: **três**","**três**")
def style(ax,title,ylabel):
    ax.set_title(title,loc="left",fontweight="bold",pad=12)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Seed")
    ax.grid(axis="y",alpha=.20,color="#8190A2"); ax.set_axisbelow(True)
def save(fig,out,stem):
    fig.savefig(out/(stem+".svg"),metadata={"Date":None},bbox_inches="tight",facecolor="white")
    fig.savefig(out/(stem+".png"),dpi=170,metadata={"Software":"R17 aggregate_r17.py"},bbox_inches="tight",facecolor="white")
    plt.close(fig)
def charts(a,out,provisional):
    rows=a["seeds"]; seeds=[r["seed"] for r in rows]; xs=np.arange(len(rows))
    x=[r["native"]["bpc"] for r in rows]; y=[r["additive"]["bpc"] for r in rows]; ds=np.array(y)-np.array(x)
    fig,axs=plt.subplots(1,2,figsize=(11.7,5.3),gridspec_kw={"width_ratios":[1.1,1]})
    fig.suptitle("R17 · Qualidade de linguagem (corpus Gutenberg)",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.914,f"{len(rows)} seeds pareadas · 250.096 parâmetros · 1.200 atualizações por braço"+(" · PRELIMINAR" if provisional else ""),fontsize=11,color="#4D6075")
    p,q=axs
    for i in range(len(rows)): p.plot([i-.12,i+.12],[x[i],y[i]],color="#9AA4B1",lw=1.5,zorder=1)
    p.scatter(xs-.12,x,s=79,color=COLORS["native"],marker="o",label=LABELS["native"],zorder=3)
    p.scatter(xs+.12,y,s=79,color=COLORS["additive"],marker="D",label=LABELS["additive"],zorder=3)
    lo=min(x+y); hi=max(x+y); pad=max((hi-lo)*.24,.004)
    p.set_ylim(lo-pad,hi+pad)
    for i,(v,w) in enumerate(zip(x,y)):
        # Relative label positioning avoids collisions between close values.
        off=8 if v>=w else -13
        p.annotate(fmt(v,4),(i-.12,v),xytext=(-3,off),textcoords="offset points",ha="right",fontsize=10,color=COLORS["native"])
        p.annotate(fmt(w,4),(i+.12,w),xytext=(3,-14 if v>=w else 8),textcoords="offset points",ha="left",fontsize=10,color=COLORS["additive"])
    p.set_xticks(xs,seeds); p.set_xlim(-.72,len(xs)-.30)
    p.legend(loc="lower center",bbox_to_anchor=(.5,-.28),ncol=2,frameon=False,fontsize=10)
    style(p,"BPC terminal por seed","Bits por caractere (↓)")
    q.bar(xs,ds,width=.58,color=[COLORS["native"] if d>0 else COLORS["additive"] if d<0 else "#9AA4B1" for d in ds])
    q.axhline(0,color="#203144",lw=1)
    dmean=float(mean(ds)); q.axhline(dmean,color="#5B6370",lw=1.4,linestyle="--",label="Δ médio: "+sgn(dmean,4))
    for i,d in enumerate(ds):
        q.annotate(sgn(d,4),(i,d),xytext=(0,5 if d>=0 else -14),textcoords="offset points",ha="center",fontsize=10)
    q.set_ylim(min(0,float(min(ds)))-max(.003,.21*max(abs(ds))),max(0,float(max(ds)))+max(.003,.21*max(abs(ds))))
    q.set_xticks(xs,seeds); q.set_xlim(-.5,len(xs)-.5)
    style(q,"Diferença emparelhada","Δ BPC = aditivo − nativo")
    q.legend(loc="lower center",bbox_to_anchor=(.5,-.28),frameon=False,fontsize=10)
    fig.text(.06,.025,"Δ < 0 favorece aditivo; Δ > 0 favorece nativo. Eixo BPC ampliado para leitura. DEV fixo, não teste independente.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.09,right=.97,bottom=.23,top=.78,wspace=.38)
    save(fig,out,"bpc_por_seed")

    fig,axs=plt.subplots(2,2,figsize=(11.7,8))
    fig.suptitle("R17 · Acerto literal e recursos em CPU",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.935,"Mesmos exemplos e orçamento dentro de cada par"+(" · PRELIMINAR" if provisional else ""),fontsize=11,color="#4D6075")
    panels=[("byte_correct","Bytes corretos (de 15.360)","Quantidade (↑)",0,15360),
            ("word_exact","Palavras exatas (de 128)","Quantidade (↑)",0,128),
            ("train_seconds","Tempo de treino observado","Segundos",1,None),
            ("peak_process_rss_mib","Pico de RSS do processo","MiB de RAM (CPU)",1,None)]
    for ax,(k,title,ylab,dec,ceiling) in zip(axs.flat,panels):
        u=[r["native"][k] for r in rows]; v=[r["additive"][k] for r in rows]
        # Zero-origin grouped bars and exact labels are honest about small gaps.
        ax.bar(xs-.18,u,width=.34,color=COLORS["native"],label=LABELS["native"])
        ax.bar(xs+.18,v,width=.34,color=COLORS["additive"],label=LABELS["additive"])
        ymax=max(u+v)*1.27+(.5 if dec else 0)
        ax.set_ylim(0,ymax)
        for i,(a1,a2) in enumerate(zip(u,v)):
            ax.annotate(fmt(a1,dec),(i-.18,a1),xytext=(0,4),textcoords="offset points",ha="center",fontsize=9)
            ax.annotate(fmt(a2,dec),(i+.18,a2),xytext=(0,4),textcoords="offset points",ha="center",fontsize=9)
        ax.set_xticks(xs,seeds); style(ax,title,ylab)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=not dec))
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.073),ncol=2,frameon=False)
    fig.text(.06,.022,"Tempo concorrente e RSS são descritivos; não são medidas de desempenho isolado, FLOPs ou VRAM. Palavra = continuação literal.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.10,right=.97,bottom=.19,top=.86,wspace=.34,hspace=.55)
    save(fig,out,"metricas_e_recursos")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--source-commit",required=True)
    ap.add_argument("--provisional",action="store_true",help="local preview only, never publish")
    args=ap.parse_args()
    seeds=SEEDS[:3] if args.provisional else SEEDS
    rows=gather(args.results,seeds); a=summarize(rows,args.source_commit)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"aggregate.json").write_text(json.dumps(a,indent=2,ensure_ascii=False)+"\n")
    (args.output/"README.md").write_text(report(a,args.provisional))
    charts(a,args.output,args.provisional)
    script=args.output/"aggregate_r17.py"
    if Path(__file__).resolve()!=script.resolve(): shutil.copyfile(__file__,script)
    if not args.provisional:
        names=["README.md","aggregate.json","aggregate_r17.py","bpc_por_seed.svg","bpc_por_seed.png","metricas_e_recursos.svg","metricas_e_recursos.png"]
        (args.output/"FINAL_STAGE_SHA256.txt").write_text("".join(f"{sha(args.output/name)}  {name}\n" for name in names))
    print(json.dumps({"pairs":a["n_pairs"],"primary":a["paired_delta_additive_minus_native"]["bpc"],"wins":a["bpc_wins"]},ensure_ascii=False))
if __name__=="__main__": main()

