#!/usr/bin/env python3
"""R18 report regeneration: read-only aggregation of terminal report files; no model execution."""
import argparse, hashlib, json, math, shutil
from pathlib import Path
from statistics import mean, stdev, median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

SEEDS = (913,914,915,916)
ARMS = {"mean":"hexode_trajectory_mean_ce", "mix":"hexode_trajectory_mix_nll"}
OBJECTIVES = {"mean":"mean trajectory CE", "mix":"NLL arithmetic probability mixture"}
LABELS = {"mean":"CE média", "mix":"NLL da mistura"}
COLORS = {"mean":"#146B8B", "mix":"#BD5B21"}
DATA_HASH = "ab1cc1c7f64dc032a5c4703693fed4f83e8aef0ce0442a9b6ba278048e9a3da4"
VAL_HASH = "ec5442bf8fc3f2115a67ac30863d220a4e6aee6aa87f572d00ff4cb2b8997b3d"
KEYS = ("bpc","byte_correct","word_exact","train_seconds","peak_process_rss_mib")
DIAG = ("jensen_gap_nats","responsibility_entropy_nats","normalized_responsibility_entropy",
        "mean_effective_k","mean_max_responsibility","mean_min_responsibility",
        "predictive_jsd_nats","mean_ce_nats","mixture_nll_nats")
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,"axes.labelsize":10,
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#A4ABB5",
    "axes.labelcolor":"#203144","xtick.color":"#203144","ytick.color":"#203144","text.color":"#132942",
    "figure.facecolor":"white","axes.facecolor":"white","svg.fonttype":"none","svg.hashsalt":"R18-gutenberg-20261230"
})
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def close(x,y,tol=1e-8): return math.isclose(x,y,rel_tol=tol,abs_tol=tol)
def stat(xs):
    return {"mean":mean(xs),"sample_sd":stdev(xs) if len(xs)>1 else None,"median":median(xs),"min":min(xs),"max":max(xs)}
def check_diag(d):
    assert all(math.isfinite(d[k]) for k in DIAG)
    assert d["scope"] == "current train minibatch pre-update; descriptive diagnostic, not validation"
    assert d["jensen_gap_nats"] >= -1e-7 and close(d["mean_ce_nats"]-d["mixture_nll_nats"],d["jensen_gap_nats"],2e-6)
    assert close(d["responsibility_entropy_nats"]/math.log(3),d["normalized_responsibility_entropy"],2e-6)
    assert -1e-7 <= d["normalized_responsibility_entropy"] <= 1+1e-7
    assert 1-1e-6 <= d["mean_effective_k"] <= 3+1e-6
    assert 0 <= d["mean_min_responsibility"] <= 1/3+1e-6 <= d["mean_max_responsibility"]+2e-6 <= 1+2e-6
    assert d["predictive_jsd_nats"] >= -1e-7 and d["predictive_jsd_nats"] <= math.log(3)+1e-6
def read_arm(folder, arm, seed, manifest):
    name=ARMS[arm]; filename=name+".json"; p=folder/filename
    assert sha(p)==manifest[filename], f"SHA mismatch {p}"
    r=json.loads(p.read_text()); c=r["config"]; m=c["model_config"]
    assert c["seed"]==seed and c["name"]==name and c["objective"]==OBJECTIVES[arm]
    assert c["trajectories"]==3 and m["trajectory_count"]==3 and m["trajectory_phases_deg"]==[0,120,-120]
    assert m["shared_representation"] and m["shared_recurrence"] and m["shared_tied_coda"]
    assert c["steps"]==1200 and c["batch"]==8 and c["context"]==64 and c["params"]==250096
    assert m["executed_lfm_layers_per_sample"]==24 and c["matched_path_labels"]==1843200 and m["vocab_size"]==260
    assert c["evaluation_distribution"]=="arithmetic mean probabilities over K=3 paths, FP32 logsumexp"
    assert c["torch"]=="2.16.0+cpu" and c["numpy"]=="2.3.5" and c["python"].startswith("3.12.16")
    assert c["data_hashes"]["stats.json"]==DATA_HASH and c["validation_digest"]==VAL_HASH
    assert c["train_stories"]==2211 and c["train_ascii_bytes"]==1991367 and c["dev_stories"]==240 and c["dev_ascii_bytes"]==216152
    assert c["validation_windows"]==240 and c["word_tasks"]==128
    assert [e["step"] for e in r["trace"]]==[0,100,200,300,600,900,1200]
    for e in r["trace"][1:]:
        assert e["actual_budget"]==c["sampler"][str(e["step"])]
        check_diag(e["train_diagnostics"])
    b=r["actual_train_budget"]; d=r["trace"][-1]["dev"]; t=r["trace"][-1]["train_diagnostics"]
    assert b["updates"]==1200 and b["ascii_labels"]==614400 and b==c["sampler"]["1200"]
    assert d["ascii_labels"]==15360 and d["word_n"]==128
    assert close(d["bpc"],d["nll_nats"]/math.log(2))
    assert close(d["next_byte_accuracy"],d["next_byte_correct"]/15360)
    assert close(d["word_exact_accuracy"],d["word_exact"]/128)
    assert all(math.isfinite(x) for x in [d["bpc"],r["train_seconds"],r["peak_process_rss_mib"]])
    assert r["source_data_rechecked"] and not r["gpu_vram_measured"]
    assert r["analytic_fp32_bytes"]["subtotal"]==4001536
    return r, {"filename":filename,"sha256":sha(p),"review_sha256":c["review_sha256"],"bpc":d["bpc"],
        "byte_correct":d["next_byte_correct"],"byte_accuracy":d["next_byte_accuracy"],
        "word_exact":d["word_exact"],"word_accuracy":d["word_exact_accuracy"],
        "train_seconds":r["train_seconds"],"peak_process_rss_mib":r["peak_process_rss_mib"],
        "initialization_digest":c["initialization_digest"],"sampler_digest":b["digest"],"unique_windows":b["unique_windows"],
        "last_train_batch_preupdate_diagnostics":{k:t[k] for k in DIAG}}
def aggregate(root, seeds, commit):
    rows=[]; common=None
    for seed in seeds:
        f=root/f"s{seed}"; manifest=dict((s.split()[1],s.split()[0]) for s in (f/"SHA256SUMS.txt").read_text().splitlines() if s.strip())
        assert set(manifest)=={n+".json" for n in ARMS.values()}
        x,a=read_arm(f,"mean",seed,manifest); y,b=read_arm(f,"mix",seed,manifest)
        ignored={"name","objective","review_sha256"}
        assert {k:v for k,v in x["config"].items() if k not in ignored}=={k:v for k,v in y["config"].items() if k not in ignored}
        assert x["actual_train_budget"]==y["actual_train_budget"]
        c=x["config"]
        pins={k:c[k] for k in ("data_hashes","validation_digest","model_config","source_pins","steps","batch","context","params","torch","numpy","python","lr")}
        if common is None: common=pins
        else: assert pins==common
        rows.append({"seed":seed,"mean":a,"mix":b,"delta_mix_minus_mean":{k:b[k]-a[k] for k in KEYS}})
    return {"study":"R18 K=3 matched objective comparison, same arithmetic mixture evaluation",
        "source_results_commit":commit,"n_pairs":len(rows),"trajectories":3,
        "params_each":250096,"updates_each":1200,"train_ascii_labels_each":614400,"path_label_evaluations_each":1843200,
        "dev_ascii_labels_each":15360,"word_tasks_each":128,"data_manifest_sha256":DATA_HASH,"validation_digest":VAL_HASH,
        "analytic_fp32_param_grad_adam_bytes":4001536,"seeds":rows,
        "summary":{arm:{k:stat([r[arm][k] for r in rows]) for k in KEYS} for arm in ARMS},
        "paired_delta_mix_minus_mean":{k:stat([r["delta_mix_minus_mean"][k] for r in rows]) for k in KEYS},
        "last_train_batch_preupdate_diagnostics_summary":{arm:{k:stat([r[arm]["last_train_batch_preupdate_diagnostics"][k] for r in rows]) for k in DIAG} for arm in ARMS},
        "bpc_wins":{"mean":sum(r["delta_mix_minus_mean"]["bpc"]>0 for r in rows),
                    "mix":sum(r["delta_mix_minus_mean"]["bpc"]<0 for r in rows),
                    "ties":sum(r["delta_mix_minus_mean"]["bpc"]==0 for r in rows)},
        "scope":{"gpu_vram_measured":False,"independent_final_test":False,"cross_r17_causal_comparison":False,
            "semantic_diversity_or_reasoning_proved":False,"evaluation_spans_reused_across_seeds":True}}
def fmt(x,d=4): return f"{x:.{d}f}".replace(".",",")
def sgn(x,d=4): return ("+" if x>0 else "")+fmt(x,d)
def report(a,provisional,blind):
    rows=a["seeds"]; summary=a["summary"]; delta=a["paired_delta_mix_minus_mean"]["bpc"]; n=len(rows); wins=a["bpc_wins"]; dg=a["last_train_batch_preupdate_diagnostics_summary"]
    rel=100*delta["mean"]/summary["mean"]["bpc"]["mean"]
    txt=f"""# R18 — CE média vs. NLL da mistura de probabilidades
{'> RASCUNHO LOCAL: incompleto, não publicar' if provisional else '> Resultado terminal: quatro seeds emparelhadas, oito treinos novos.'}

## Hipótese e controle

O [protocolo](../../PROTOCOL.md) fixa a mesma arquitetura HexODE overwrite nativa nos dois braços: uma representação Spinor, três trajetórias com rotações fixas 0°, +120°, −120° de pares de características, a mesma recorrência compartilhada e rotação inversa antes da RMSNorm e cabeça de saída amarrada. São três estágios de representação; oito chamadas de recorrência sobre o lote expandido B×K correspondem a 24 execuções de camadas LFM por amostra original, e uma chamada batelada da cabeça representa três avaliações dessa cabeça por amostra; **250.096 parâmetros** em ambos, não três modelos de pesos independentes. Não se trata de superposição quântica.

Para o mesmo alvo correto y, com probabilidades pₖ(y):

- **Controle (CE média):** Lmean = −(1/K) Σₖ log pₖ(y).
- **Experimental (NLL da mistura):** Lmix = −log[(1/K) Σₖ pₖ(y)].

As duas reduções usam o mesmo log-softmax FP32; só a perda escolhida retropropaga. Ambos são avaliados pela mesma média aritmética das probabilidades, não média dos logits, melhor trajetória ou oráculo. Jensen implica Lmix ≤ Lmean para as **mesmas predições**, mas não implica melhor validação após treinar modelos distintos. O objetivo de mistura pondera os gradientes das trajetórias pela responsabilidade rₖ = pₖ(y)/Σⱼ pⱼ(y).

## Protocolo e corpus

Corpus NLTK Gutenberg Selections congelado na R17: 2.211 segmentos de seis obras no treino (1.991.367 bytes ASCII) e 240 segmentos de dois outros autores no desenvolvimento (216.152 bytes). Janelas fixas de desenvolvimento: 15.360 alvos de byte e 128 tarefas de continuação literal de palavra. Sem avaliação final independente. Cada execução usa 1.200 atualizações, B8 × T64, 614.400 alvos de byte e 1.843.200 avaliações de alvo somadas nos três caminhos (614.400 × 3). AdamW, LR 0,003 (agenda herdada), vocabulário 260, Torch 2.16.0+cpu, Python 3.12.16, NumPy 2.3.5. Mesmas inicializações, sorteios, configurações e dados dentro de cada seed, exceto o objetivo de treino. Nenhum peso reaproveitado; não se compara causalmente com R17 porque K e grafo mudaram.

## Métrica principal: BPC final de desenvolvimento (↓)

| Seed | CE média | NLL mistura | Δ mistura − média | Menor BPC |
|---:|---:|---:|---:|---|
"""
    for r in rows:
        x=r["mean"]["bpc"]; y=r["mix"]["bpc"]; d=y-x
        txt+=f'| {r["seed"]} | {fmt(x,6)} | {fmt(y,6)} | {sgn(d,6)} | {"CE média" if d>0 else "NLL mistura" if d<0 else "Empate"} |\n'
    txt+=f'| Média | {fmt(summary["mean"]["bpc"]["mean"],6)} | {fmt(summary["mix"]["bpc"]["mean"],6)} | {sgn(delta["mean"],6)} | {"CE média" if delta["mean"]>0 else "NLL mistura" if delta["mean"]<0 else "Empate"} |\n'
    txt+=f"""
Média emparelhada **{sgn(delta["mean"],6)} BPC** ({sgn(rel,3)}% em relação à CE média), DP amostral dos deltas {fmt(delta["sample_sd"],6)}, mediana {sgn(delta["median"],6)}, intervalo [{sgn(delta["min"],6)}, {sgn(delta["max"],6)}]. DP amostral dos braços: {fmt(summary["mean"]["bpc"]["sample_sd"],6)} / {fmt(summary["mix"]["bpc"]["sample_sd"],6)}. Vitórias CE média {wins["mean"]}/{n}, mistura {wins["mix"]}/{n}, empates {wins["ties"]}. Δ positivo favorece CE média.

![BPC por seed e delta emparelhado](bpc_por_seed.svg)

## Métricas secundárias

| Seed | Bytes corretos média / mistura (de 15.360) | Palavras exatas média / mistura (de 128) | Tempo (s) média / mistura | RSS pico (MiB) média / mistura |
|---:|---:|---:|---:|---:|
"""
    for r in rows:
        x,y=r["mean"],r["mix"]
        txt+=f'| {r["seed"]} | {x["byte_correct"]} / {y["byte_correct"]} | {x["word_exact"]} / {y["word_exact"]} | {fmt(x["train_seconds"],2)} / {fmt(y["train_seconds"],2)} | {fmt(x["peak_process_rss_mib"],2)} / {fmt(y["peak_process_rss_mib"],2)} |\n'
    txt+="| Média | "+" | ".join(" / ".join(fmt(summary[z][k]["mean"],2) for z in ARMS) for k in ("byte_correct","word_exact","train_seconds","peak_process_rss_mib"))+" |\n"
    txt+=f"""
![Métricas secundárias CPU](metricas_e_recursos.svg)

Os pares reutilizam as mesmas janelas DEV; quatro seeds não são quatro conjuntos independentes de exemplos. Acerto de palavra é literal, não semântico. Tempo concorrente em CPU e pico do processo RSS são descritivos, não velocidade isolada, VRAM ou FLOPs. Subtotal analítico FP32 de pesos, gradientes e dois momentos AdamW: 4.001.536 B (~3,816 MiB), excluindo ativações/runtime. Não houve teste de GPU ou escala 4B.

## Diagnósticos do último minibatch de TREINO, antes da atualização 1200

| Diagnóstico | CE média (média das seeds) | NLL mistura (média das seeds) |
|---|---:|---:|
| Gap Jensen (nats) | {fmt(dg["mean"]["jensen_gap_nats"]["mean"])} | {fmt(dg["mix"]["jensen_gap_nats"]["mean"])} |
| Entropia de responsabilidade / log K | {fmt(dg["mean"]["normalized_responsibility_entropy"]["mean"])} | {fmt(dg["mix"]["normalized_responsibility_entropy"]["mean"])} |
| K efetivo (média de exp(H)) | {fmt(dg["mean"]["mean_effective_k"]["mean"])} | {fmt(dg["mix"]["mean_effective_k"]["mean"])} |
| JSD preditiva (nats) | {fmt(dg["mean"]["predictive_jsd_nats"]["mean"])} | {fmt(dg["mix"]["predictive_jsd_nats"]["mean"])} |
| Responsabilidade máxima média | {fmt(dg["mean"]["mean_max_responsibility"]["mean"])} | {fmt(dg["mix"]["mean_max_responsibility"]["mean"])} |
| Responsabilidade mínima média | {fmt(dg["mean"]["mean_min_responsibility"]["mean"])} | {fmt(dg["mix"]["mean_min_responsibility"]["mean"])} |

![Diagnósticos descritivos do último minibatch de treino](diagnosticos_treino.svg)

Gap Jensen = Lmean − Lmix sobre as mesmas predições; entropia normalizada mede quão equilibradas são as responsabilidades do alvo correto entre os três caminhos; K efetivo = média de exp(H(r)); JSD mede desacordo entre distribuições de probabilidade, não especialização semântica. Esses valores são apenas um retrato do mesmo ponto de treino por seed, não uma métrica de validação e não um teste de raciocínio. Maior desacordo pode coexistir com menor qualidade de predição.

## Interpretação

A média emparelhada indica {sgn(delta["mean"],6)} BPC de mudança com a perda de mistura neste protocolo ({wins["mean"]}/{n} pares favorecem CE média). Os diagnósticos do último minibatch mostram JSD de {fmt(dg["mean"]["predictive_jsd_nats"]["mean"])} para {fmt(dg["mix"]["predictive_jsd_nats"]["mean"])} nats, com K efetivo de {fmt(dg["mean"]["mean_effective_k"]["mean"])} para {fmt(dg["mix"]["mean_effective_k"]["mean"])}. O desacordo maior observado sob a perda de mistura coexistiu com a piora de BPC de desenvolvimento; não identifica mecanismo causal nem a utilidade individual de caminhos. Aumentar a diversidade/desacordo observado não é equivalente a melhorar a qualidade nem demonstrar hipóteses latentes independentes. O experimento avalia somente a escolha do objetivo na arquitetura K=3 fixada, não a vantagem de trajetórias sobre um único caminho, nem a hipótese de neurodivergência ou computação quântica. Não se deve promover a mistura por sua desigualdade de Jensen isolada. Os resultados são limitados ao corpus em domínio público e ao orçamento de 1.200 atualizações; não demonstram que a perda de mistura seja universalmente inferior ou superior.

## Revisor final de identidade ocultada

{blind}

## Artefatos e integridade

Resultados terminais fixados no commit {a["source_results_commit"]}; [aggregate.json](aggregate.json) registra métricas completas, estatísticas dos pares, SHA-256 dos oito relatórios, digests de inicialização/sorteio e gates. Os oito relatórios brutos auditados estão em [results/](../). Regerar agregação e gráficos sem treino: python aggregate_r18.py --results .. --output . --source-commit {a["source_results_commit"]} --blind-file BLIND_VERDICT.md.
"""
    return txt
def style(ax,title,ylab):
    ax.set_title(title,loc="left",fontweight="bold",pad=12); ax.set_ylabel(ylab); ax.set_xlabel("Seed")
    ax.grid(axis="y",alpha=.20,color="#8190A2"); ax.set_axisbelow(True)
def save(fig,out,stem):
    fig.savefig(out/(stem+".svg"),metadata={"Date":None},bbox_inches="tight",facecolor="white")
    fig.savefig(out/(stem+".png"),dpi=170,metadata={"Software":"R18 aggregate_r18.py"},bbox_inches="tight",facecolor="white")
    plt.close(fig)
def charts(a,out,provisional):
    rows=a["seeds"]; seeds=[r["seed"] for r in rows]; xs=np.arange(len(rows)); flags=" · RASCUNHO" if provisional else ""
    x=[r["mean"]["bpc"] for r in rows]; y=[r["mix"]["bpc"] for r in rows]; ds=np.array(y)-np.array(x)
    fig,(p,q)=plt.subplots(1,2,figsize=(11.7,5.3),gridspec_kw={"width_ratios":[1.1,1]})
    fig.suptitle("R18 · CE média vs. NLL da mistura",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.914,f"{len(rows)} seeds pareadas · K=3 · 250.096 parâmetros · avaliação comum da mistura"+flags,fontsize=11,color="#4D6075")
    for i in range(len(rows)): p.plot([i-.12,i+.12],[x[i],y[i]],color="#9AA4B1",lw=1.5,zorder=1)
    p.scatter(xs-.12,x,s=79,color=COLORS["mean"],marker="o",label=LABELS["mean"],zorder=3)
    p.scatter(xs+.12,y,s=79,color=COLORS["mix"],marker="D",label=LABELS["mix"],zorder=3)
    lo=min(x+y);hi=max(x+y);pad=max((hi-lo)*.24,.004);p.set_ylim(lo-pad,hi+pad)
    for i,(v,w) in enumerate(zip(x,y)):
        p.annotate(fmt(v,4),(i-.12,v),xytext=(-3,8 if v>=w else -13),textcoords="offset points",ha="right",fontsize=10,color=COLORS["mean"])
        p.annotate(fmt(w,4),(i+.12,w),xytext=(3,-14 if v>=w else 8),textcoords="offset points",ha="left",fontsize=10,color=COLORS["mix"])
    p.set_xticks(xs,seeds);p.set_xlim(-.72,len(xs)-.30)
    p.legend(loc="lower center",bbox_to_anchor=(.5,-.28),ncol=2,frameon=False,fontsize=10);style(p,"BPC terminal por seed","Bits por caractere (↓)")
    q.bar(xs,ds,width=.58,color=[COLORS["mean"] if d>0 else COLORS["mix"] if d<0 else "#9AA4B1" for d in ds]);q.axhline(0,color="#203144",lw=1)
    q.axhline(float(mean(ds)),color="#5B6370",lw=1.4,linestyle="--",label="Δ médio: "+sgn(float(mean(ds)),4))
    for i,d in enumerate(ds):q.annotate(sgn(d,4),(i,d),xytext=(0,5 if d>=0 else -14),textcoords="offset points",ha="center",fontsize=10)
    gap=max(.003,.21*max(abs(ds)));q.set_ylim(min(0,float(min(ds)))-gap,max(0,float(max(ds)))+gap);q.set_xticks(xs,seeds);q.set_xlim(-.5,len(xs)-.5)
    style(q,"Diferença emparelhada","Δ BPC = mistura − média");q.legend(loc="lower center",bbox_to_anchor=(.5,-.28),frameon=False,fontsize=10)
    fig.text(.06,.025,"Δ > 0 favorece CE média; Δ < 0 favorece mistura. Eixo BPC ampliado. DEV fixo; não teste independente.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.09,right=.97,bottom=.23,top=.78,wspace=.38);save(fig,out,"bpc_por_seed")
    def panel_figure(stem,title,subtitle,panels,diag,footer):
        fig,axs=plt.subplots(2,2,figsize=(11.7,8))
        fig.suptitle(title,x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
        fig.text(.06,.935,subtitle+flags,fontsize=11,color="#4D6075")
        for ax,(k,ttl,ylab,dec) in zip(axs.flat,panels):
            u=[(r["mean"]["last_train_batch_preupdate_diagnostics"] if diag else r["mean"])[k] for r in rows]
            v=[(r["mix"]["last_train_batch_preupdate_diagnostics"] if diag else r["mix"])[k] for r in rows]
            ax.bar(xs-.18,u,width=.34,color=COLORS["mean"],label=LABELS["mean"])
            ax.bar(xs+.18,v,width=.34,color=COLORS["mix"],label=LABELS["mix"])
            ax.set_ylim(0,max(u+v)*1.27)
            for i,(a1,a2) in enumerate(zip(u,v)):
                ax.annotate(fmt(a1,dec),(i-.18,a1),xytext=(0,4),textcoords="offset points",ha="center",fontsize=9)
                ax.annotate(fmt(a2,dec),(i+.18,a2),xytext=(0,4),textcoords="offset points",ha="center",fontsize=9)
            ax.set_xticks(xs,seeds);style(ax,ttl,ylab);ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=not dec))
        handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.073),ncol=2,frameon=False)
        fig.text(.06,.022,footer,fontsize=10,color="#4D6075");fig.subplots_adjust(left=.10,right=.97,bottom=.19,top=.86,wspace=.34,hspace=.55);save(fig,out,stem)
    panel_figure("metricas_e_recursos","R18 · Acerto literal e recursos em CPU","Mesmo grafo, exemplos e orçamento dentro de cada par",
        [("byte_correct","Bytes corretos (de 15.360)","Quantidade (↑)",0),("word_exact","Palavras exatas (de 128)","Quantidade (↑)",0),
         ("train_seconds","Tempo de treino observado","Segundos",1),("peak_process_rss_mib","Pico de RSS do processo","MiB de RAM (CPU)",1)],False,
        "Tempo concorrente e RSS são descritivos; não medem desempenho isolado, FLOPs ou VRAM. Palavra = continuação literal.")
    panel_figure("diagnosticos_treino","R18 · Diagnósticos de trajetórias","Último minibatch de TREINO (pré-atualização 1.200), por seed",
        [("jensen_gap_nats","Gap Jensen","nats",3),("normalized_responsibility_entropy","Entropia de responsabilidade / log K","0 a 1",3),
         ("mean_effective_k","K efetivo médio","1 a 3",3),("predictive_jsd_nats","Divergência Jensen–Shannon","nats",3)],True,
        "Desacordo não significa diversidade semântica ou raciocínio útil. Diagnósticos de treino, não de DEV.")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--results",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--source-commit",required=True);ap.add_argument("--blind-file",type=Path);ap.add_argument("--provisional",action="store_true")
    args=ap.parse_args();seeds=SEEDS[:3] if args.provisional else SEEDS
    assert args.provisional or args.blind_file is not None,"final requires blind verdict"
    blind=args.blind_file.read_text().strip() if args.blind_file else "RASCUNHO: parecer ainda não recebido."
    a=aggregate(args.results,seeds,args.source_commit)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"aggregate.json").write_text(json.dumps(a,indent=2,ensure_ascii=False)+"\n")
    (args.output/"README.md").write_text(report(a,args.provisional,blind))
    charts(a,args.output,args.provisional); dst=args.output/"aggregate_r18.py"
    if Path(__file__).resolve()!=dst.resolve():shutil.copyfile(__file__,dst)
    if not args.provisional:
        verdict=args.output/"BLIND_VERDICT.md"
        if args.blind_file.resolve()!=verdict.resolve():shutil.copyfile(args.blind_file,verdict)
        names=["README.md","aggregate.json","aggregate_r18.py","BLIND_VERDICT.md"]+[s+ext for s in ("bpc_por_seed","metricas_e_recursos","diagnosticos_treino") for ext in (".svg",".png")]
        (args.output/"FINAL_STAGE_SHA256.txt").write_text("".join(f"{sha(args.output/name)}  {name}\n" for name in names))
    print(json.dumps({"pairs":a["n_pairs"],"primary":a["paired_delta_mix_minus_mean"]["bpc"],"wins":a["bpc_wins"]}))
if __name__=="__main__":main()

