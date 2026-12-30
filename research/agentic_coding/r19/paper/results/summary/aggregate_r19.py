#!/usr/bin/env python3
"""R19 report regeneration: aggregate audited reports only; no training/inference."""
import argparse,hashlib,json,math,shutil
from pathlib import Path
from statistics import mean,median,stdev
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS=[913,914,915,916]; DEPTHS=list(range(1,13))
ARMS={"A":"paper_residual_fixed3","B":"paper_sphere_fixed3","C":"paper_sphere_random_depth","D":"paper_sphere_random_anchor"}
LABEL={"A":"A · Residual R3","B":"B · Esfera R3","C":"C · Esfera R2–4","D":"D · C + âncora"}
COLOR={"A":"#176C8A","B":"#B75224","C":"#2A855D","D":"#7953A5"}
LINE={"A":"-","B":"--","C":"-.","D":":"}
MARK={"A":"o","B":"s","C":"^","D":"D"}
PAPER_COMMIT="0430bbc2ae9c56a2e8de5e0813cb010916cd4782"
PAPER_SHA="6905849ac57ccbb7e8247cc299cf2cb765a3478cbd11c86762940ae3fe4ff951"
DATA="ab1cc1c7f64dc032a5c4703693fed4f83e8aef0ce0442a9b6ba278048e9a3da4"
VAL="992602b4d6adf78719069202e56959f84571e83df1885051e9547c4a65798e38"
METRICS=["bpc","byte_correct","byte_accuracy","participation_rank","top_eigen_fraction","mean_angular_step_rad","unit_norm_max_error"]
DIAG=METRICS[3:]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#A4ABB5","axes.labelcolor":"#203144",
 "xtick.color":"#203144","ytick.color":"#203144","text.color":"#132942","figure.facecolor":"white",
 "axes.facecolor":"white","svg.fonttype":"none","svg.hashsalt":"R19-gutenberg-20261230"})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)
def stat(xs):
    v=[x for x in xs if finite(x)];n=len(v)
    return {"n":n,"mean":mean(v) if n else None,"sample_sd":stdev(v) if n>1 else None,
            "median":median(v) if n else None,"min":min(v) if n else None,"max":max(v) if n else None}
def diff(a,b):return a-b if finite(a) and finite(b) else None
def check_e(e):
    assert e["ascii_labels"]==15360 and e["diagnostic_batches"]<=30 and e["finite_state_batches"]<=30
    if e["finite"]:
        assert e["nonfinite_batches"]==0 and finite(e["bpc"]) and finite(e["nll_nats"])
        assert math.isclose(e["bpc"],e["nll_nats"]/math.log(2),rel_tol=1e-9)
        assert math.isclose(e["next_byte_accuracy"],e["next_byte_correct"]/15360,rel_tol=1e-9)
    else:
        assert e["bpc"] is None and e["next_byte_accuracy"] is None
    d=e["diagnostics"]
    for k in DIAG:assert d[k] is None or finite(d[k]),(k,d[k])
    for k in ("participation_rank","mean_angular_step_rad","unit_norm_max_error"):
        assert d[k] is None or d[k]>=0
    assert d["top_eigen_fraction"] is None or 0<=d["top_eigen_fraction"]<=1+1e-6
    return {"finite":e["finite"],"nonfinite_batches":e["nonfinite_batches"],"diagnostic_batches":e["diagnostic_batches"],
        "finite_state_batches":e["finite_state_batches"],"bpc":e["bpc"],"byte_correct":e["next_byte_correct"],
        "byte_accuracy":e["next_byte_accuracy"],**d}
def read_arm(folder,arm,seed,manifest):
    name=ARMS[arm];f=name+".json";p=folder/f;assert sha(p)==manifest[f]
    r=json.loads(p.read_bytes());c=r["config"];m=c["model_config"]
    assert c["seed"]==seed and c["name"]==name and c["paper_commit"]==PAPER_COMMIT and c["paper_sha256"]==PAPER_SHA
    assert c["params"]==251008 and c["steps"]==1200 and c["batch"]==8 and c["context"]==64
    assert c["data_hashes"]["stats.json"]==DATA and c["validation_digest"]==VAL and c["validation_windows"]==240
    assert c["train_chunks"]==2211 and c["dev_chunks"]==240 and c["train_ascii_bytes"]==1991367 and c["dev_ascii_bytes"]==216152
    assert m["sphere"]==(arm!="A") and m["anchor"]==(.1 if arm=="D" else 0)
    assert m["vocab"]==256 and m["patch"]==4 and m["dim"]==60 and m["heads"]==6 and m["core_blocks_per_cycle"]==3
    assert m["ff_width"]==(156 if arm=="A" else 136)
    assert c["torch"]=="2.16.0+cpu" and c["numpy"]=="2.3.5" and c["python"].startswith("3.12.16")
    assert [t["step"] for t in r["trace"]]==[0,100,200,300,600,900,1200]
    assert list(r["trace"][-1]["dev"])==list(map(str,DEPTHS))
    for e in r["trace"]:
        if e["step"]:
            assert e["actual_budget"]==c["sampler"][str(e["step"])] and e["actual_depth"]==c["depth_schedule"][str(e["step"])]
            assert finite(e["train_last_loss"])
        for v in e["dev"].values():check_e(v)
    b=r["actual_train_budget"]; db=r["actual_depth_budget"]
    assert b==c["sampler"]["1200"] and b["updates"]==1200 and b["ascii_labels"]==614400
    assert db==c["depth_schedule"]["1200"] and db["updates"]==1200 and db["cycles"]==3600
    assert db["histogram"]==({"2":0,"3":1200,"4":0} if arm in "AB" else {"2":400,"3":400,"4":400})
    assert r["source_data_rechecked"] and not r["gpu_vram_measured"] and all(finite(r[k]) for k in ["train_seconds","peak_process_rss_mib"])
    assert r["analytic_fp32_bytes"]["subtotal"]==4016128
    depth={k:check_e(v) for k,v in r["trace"][-1]["dev"].items()}
    base=depth["3"]["bpc"]
    return r,{"filename":f,"sha256":sha(p),"review_sha256":c["review_sha256"],"initialization_digest":c["initialization_digest"],
      "shared_initialization_digest":c["shared_initialization_digest"],"rng_digest":c["rng_digest"],"sampler_digest":b["digest"],
      "unique_windows":b["unique_windows"],"depth_digest":db["digest"],"depth_array_sha256":c["depth_array_sha256"],
      "depth_histogram":db["histogram"],"core_cycles":db["cycles"],"train_seconds":r["train_seconds"],
      "peak_process_rss_mib":r["peak_process_rss_mib"],"depths":depth,
      "delta_from_r3":{str(k):diff(depth[str(k)]["bpc"],base) for k in DEPTHS}}
def aggregate(root,seeds,commit):
    rows=[];pins=None
    for seed in seeds:
        f=root/f"s{seed}";manifest=dict((s.split()[1],s.split()[0]) for s in (f/"SHA256SUMS.txt").read_text().splitlines() if s.strip())
        assert set(manifest)=={n+".json" for n in ARMS.values()}
        rr={}; raw={}
        for a in ARMS:raw[a],rr[a]=read_arm(f,a,seed,manifest)
        ignore={"name","initialization_digest","model_config","depth_schedule","depth_array_sha256","review_sha256"}
        for a in "BCD":assert {k:v for k,v in raw[a]["config"].items() if k not in ignore}=={k:v for k,v in raw["A"]["config"].items() if k not in ignore}
        assert len({rr[a]["initialization_digest"] for a in "BCD"})==1
        assert rr["A"]["depth_digest"]==rr["B"]["depth_digest"] and rr["C"]["depth_digest"]==rr["D"]["depth_digest"]
        c=raw["A"]["config"];new={k:c[k] for k in ("source_pins","data_hashes","validation_digest","torch","numpy","python","paper_commit","paper_sha256")}
        if pins is None:pins=new
        else:assert new==pins
        rows.append({"seed":seed,"arms":rr})
    summary={}
    for a in ARMS:
        ss=[r["arms"][a] for r in rows]
        summary[a]={"depths":{str(k):{**{m:stat([r["depths"][str(k)][m] for r in ss]) for m in METRICS},
            "finite_seeds":sum(r["depths"][str(k)]["finite"] for r in ss),
            "nonfinite_batches":sum(r["depths"][str(k)]["nonfinite_batches"] for r in ss)} for k in DEPTHS},
            "delta_from_r3":{str(k):stat([r["delta_from_r3"][str(k)] for r in ss]) for k in DEPTHS},
            "train_seconds":stat([r["train_seconds"] for r in ss]),"peak_process_rss_mib":stat([r["peak_process_rss_mib"] for r in ss])}
    b_count=sum(not r["arms"]["B"]["depths"]["4"]["finite"] or (finite(r["arms"]["B"]["delta_from_r3"]["4"]) and r["arms"]["B"]["delta_from_r3"]["4"]>=1) for r in rows)
    crit={"B":{"collapse_count":b_count,"threshold_seeds":3,"collapse_reproduced":b_count>=3}}
    for a in "CD":
        valid=[r for r in rows if all(r["arms"][a]["depths"][d]["finite"] for d in ("3","4","6"))]
        paired=[r for r in rows if all(r["arms"][x]["depths"]["3"]["finite"] for x in ("B",a))]
        dr4=stat([r["arms"][a]["delta_from_r3"]["4"] for r in valid])
        dr6=stat([r["arms"][a]["delta_from_r3"]["6"] for r in valid])
        quality=stat([diff(r["arms"][a]["depths"]["3"]["bpc"],r["arms"]["B"]["depths"]["3"]["bpc"]) for r in paired])
        passes=len(valid)>=3 and len(paired)>=3 and dr4["median"]<=.1 and dr6["median"]<=.1 and quality["median"]<=.1
        crit[a]={"joint_finite_r3_r4_r6":len(valid),"paired_finite_r3_vs_B":len(paired),"delta_r4":dr4,"delta_r6":dr6,
                 "r3_degradation_vs_B":quality,"numeric_thresholds_pass":passes,"stabilization_claim_allowed":passes and b_count>=3}
    contrasts={f"{v}_minus_{u}":{k:stat([diff(r["arms"][v]["depths"]["3"]["bpc"],r["arms"][u]["depths"]["3"]["bpc"]) if k=="r3_bpc" else diff(r["arms"][v]["delta_from_r3"]["6"],r["arms"][u]["delta_from_r3"]["6"]) for r in rows]) for k in ["r3_bpc","delta_r6_minus_r3"]} for u,v in (("A","B"),("B","C"),("C","D"))}
    return {"study":"R19 E2-lite reduced component adaptation of Spinor Loop Transformer","source_results_commit":commit,
        "paper_commit":PAPER_COMMIT,"paper_sha256":PAPER_SHA,"source_pins":pins["source_pins"],"data_hashes":pins["data_hashes"],"validation_digest":VAL,
        "arm_labels":LABEL,"n_seeds":len(rows),"params_each":251008,"updates_each":1200,"train_labels_each":614400,"core_cycles_each":3600,
        "dev_labels_each":15360,"vocab_size":256,"patch_stride":4,"analytic_fp32_param_grad_adam_bytes":4016128,
        "seeds":rows,"summary":summary,"criteria":crit,"contrasts":contrasts,
        "scope":{"gpu_vram_measured":False,"independent_final_test":False,"lexical_test":False,"exact_paper_reproduction":False,
                 "cross_r17_r18_bpc_comparison":False,"semantic_reasoning_proved":False}}
def fmt(x,d=5):
    return "N/D" if not finite(x) else f"{x:.{d}f}".replace(".",",")
def delta(x):
    if not finite(x):return "N/D"
    return f"{x:+.3e}".replace(".",",") if 0<abs(x)<.00001 else f"{x:+.5f}".replace(".",",")
def report(a,blind,prov):
    s=a["summary"]; c=a["criteria"];n=a["n_seeds"]
    txt=f"""# R19 — Spinor Loop Transformer: adaptação E2-lite em escala reduzida

{'> RASCUNHO LOCAL: sementes incompletas, não publicar.' if prov else '> Resultado terminal: 4 seeds × 4 braços, 16 treinos novos.'}

## O que foi testado

Referência: [paper Spinor Loop Transformer](https://github.com/evaccorp/spinor_loop_transformer/blob/{PAPER_COMMIT}/spinor_loop_transformer.pdf), SHA-256 {PAPER_SHA}. §§3,6–8, pp.18–23,40–52; tabelas pp.61–62 e 67. É um rascunho conceitual gerado com LLM; esta rodada adapta componentes, não reproduz a arquitetura, a escala ou o protocolo exato. Não inclui precessão giroscópica, atenção Loxo/POVM, preloops destacados de Huginn ou MP-2S. Todos usam AdamW.

| Braço | Variação controlada |
|---|---|
| A | Baseline residual RMSNorm + SwiGLU, profundidade fixa R3 |
| B | Estado sobre esfera, campo linear + bilinear, integrador Möbius e renormalização FP32, R3 |
| C | B com sequência balanceada de profundidades R2/R3/R4 (400 de cada) |
| D | C + âncora pós-prelude diferenciável e imutável dentro dos core loops: λ=0,1 |

A→B troca um conjunto arquitetural (não isola a geometria, a ativação ou normalização separadamente); B→C troca o agendamento de profundidade; C→D testa a âncora. Os cinco blocos únicos (prelude, três core blocks periodicamente compartilhados e coda), dimensão 60, seis heads e 251.008 parâmetros são mantidos. Inicialização de tensores comuns por nome/forma igual; B/C/D integralmente iguais. Não há pesos reaproveitados.

## Dados e orçamento

[Protocolo congelado](../../PROTOCOL.md): corpus NLTK Gutenberg Selections, 1.991.367 bytes ASCII e 2.211 segmentos de treino, 216.152 bytes/240 segmentos de autores distintos em desenvolvimento. V256 byte cru com patch de 4 bytes alinhado aos alvos e scribe causal, x0 não usado igualmente, 64 alvos por janela. Dados congelados e mesmos sorteios por seed; 1.200 atualizações B8 × T64 = 614.400 alvos por execução, 3.600 ciclos de core (10.800 visitas a core blocks). Mesma agenda AdamW (LR 0,003), Torch 2.16.0+cpu, Python 3.12.16 e NumPy 2.3.5. Igual visita total a core blocks, não FLOPs/tempo igual. Eval terminal R1–R12 em 240 janelas DEV fixas (15.360 alvos); core incremental com coda independente em cada profundidade, sem retroalimentar coda. Sem teste final independente ou avaliação lexical. Os diagnósticos usam a média sobre minibatches finitos; valores não finitos ou indefinidos permanecem nulos. V256/patching alteram a tarefa em relação a R17/R18 — não comparar BPC absoluto.

## Resultados de BPC (menor é melhor)

| Braço | R3 média ± DP | R4 média | R6 média | R12 média | ΔR6−R3 média ± DP | Finito R1–R12 |
|---|---:|---:|---:|---:|---:|---:|
"""
    for a1 in ARMS:
        x=s[a1]; vals=[x["depths"][str(k)]["bpc"]["mean"] for k in [3,4,6,12]]
        dc=x["delta_from_r3"]["6"]; total=sum(x["depths"][str(k)]["finite_seeds"] for k in DEPTHS)
        txt+=f'| {LABEL[a1]} | {fmt(vals[0])} ± {fmt(x["depths"]["3"]["bpc"]["sample_sd"])} | {fmt(vals[1])} | {fmt(vals[2])} | {fmt(vals[3])} | {delta(dc["mean"])} ± {fmt(dc["sample_sd"],8)} | {total}/{n*12} |\n'
    txt+="""
![Curva BPC por profundidade, médias e seeds](curvas_profundidade.svg)

| Seed | Braço | R3 | R4−R3 | R6−R3 | R12−R3 | Bytes corretos R3 (de 15.360) |
|---:|---|---:|---:|---:|---:|---:|
"""
    for r in a["seeds"]:
        for arm,z in r["arms"].items():
            txt+=f'| {r["seed"]} | {arm} | {fmt(z["depths"]["3"]["bpc"],6)} | {delta(z["delta_from_r3"]["4"])} | {delta(z["delta_from_r3"]["6"])} | {delta(z["delta_from_r3"]["12"])} | {z["depths"]["3"]["byte_correct"]} |\n'
    txt+="""
![Qualidade R3 e desvio por profundidade](bpc_r3_e_deltas.svg)

## Critérios pré-registrados: colapso e estabilidade

O paper relata colapso BPC ao passar de R3 para R4 após treino com profundidade fixa. Aqui: colapso de B exige ΔR4≥1 BPC ou R4 não finito em pelo menos 3/4 seeds. C/D devem ter medianas ΔR4 e ΔR6 ≤0,1, pelo menos 3/4 seeds finitas em R3/R4/R6 e pelo menos 3/4 pares finitos de R3 contra B, com degradação mediana R3−B ≤0,1. Valores não finitos/missing não são imputados.

"""
    txt+=f'**B: {c["B"]["collapse_count"]}/{n}** atingiram o critério individual de colapso. '+("O critério coletivo de colapso foi atingido.\n" if c["B"]["collapse_reproduced"] else "O blow-up de profundidade fixa do paper **não foi reproduzido nesta adaptação e escala**. Isso não invalida o paper. C/D podem demonstrar robustez numérica de profundidade sob os limiares definidos, mas não se pode atribuir a elas a resolução de uma instabilidade inexistente.\n")
    txt+="\n| Braço | Mediana ΔR4−R3 | Mediana ΔR6−R3 | Mediana degradação R3 vs. B | Seeds finitas R3/R4/R6 | Pares finitos vs. B | Passa limiares numéricos? |\n|---|---:|---:|---:|---:|---:|---|\n"
    for arm in "CD":
        q=c[arm];txt+=f'| {arm} | {delta(q["delta_r4"]["median"])} | {delta(q["delta_r6"]["median"])} | {delta(q["r3_degradation_vs_B"]["median"])} | {q["joint_finite_r3_r4_r6"]}/{n} | {q["paired_finite_r3_vs_B"]}/{n} | {"Sim" if q["numeric_thresholds_pass"] else "Não"} |\n'
    txt+="\nContrastes emparelhados R3 (diferença de BPC, alvo menos controle):\n"
    for k,q in a["contrasts"].items():
        x=q["r3_bpc"];txt+=f'- {k.replace("_minus_"," − ")}: média {delta(x["mean"])}, DP {fmt(x["sample_sd"],6)}, mediana {delta(x["median"])}, extremos [{delta(x["min"])}, {delta(x["max"])}].\n'
    txt+=f"""
A qualidade R3 do baseline residual A foi menor em BPC em {sum(all(finite(r["arms"][x]["depths"]["3"]["bpc"]) and r["arms"]["A"]["depths"]["3"]["bpc"] < r["arms"][x]["depths"]["3"]["bpc"] for x in "BCD") for r in a["seeds"])}/{n} seeds frente a todos os braços da esfera. Neste orçamento, preservar a esfera e reduzir a deriva não compensou a perda de qualidade. A eventual extensão com MP-2S é um experimento distinto, não incluído nesta rodada.

## Diagnósticos geométricos

Média dos diagnósticos por seed em cada profundidade, a partir das covariâncias centradas por minibatch (não covariância global): rank de participação, fração do maior autovalor, passo angular médio do ciclo e máximo erro de norma unitária. Norma da esfera não se aplica ao braço residual. Não confundir rank de participação com contagem de dimensões semânticas. O integrador usa renormalização unitária FP32 após cada atualização; preservar norma não prova contração nem representação informativa.

![Rank, concentração, dinâmica angular e norma](diagnosticos_geometria.svg)

| Braço | Rank R3 / R6 | Fração maior autovalor R3 / R6 | Passo angular R3 / R6 (rad) | Erro máximo de norma observado R1–R12 |
|---|---:|---:|---:|---:|
"""
    for arm in ARMS:
        x=s[arm]["depths"]; vals=[x[str(k)] for k in (3,6)]
        norm=[r["arms"][arm]["depths"][str(k)]["unit_norm_max_error"] for r in a["seeds"] for k in DEPTHS]
        nmax=max([z for z in norm if finite(z)],default=None)
        txt+=f'| {arm} | {fmt(vals[0]["participation_rank"]["mean"],3)} / {fmt(vals[1]["participation_rank"]["mean"],3)} | {fmt(vals[0]["top_eigen_fraction"]["mean"],4)} / {fmt(vals[1]["top_eigen_fraction"]["mean"],4)} | {fmt(vals[0]["mean_angular_step_rad"]["mean"],7)} / {fmt(vals[1]["mean_angular_step_rad"]["mean"],7)} | {f"{nmax:.3e}" if finite(nmax) else "Não se aplica"} |\n'
    txt+="""
Uma curva BPC plana pode resultar de estados quase estacionários, anisotrópicos ou concentrados. Passo angular muito baixo e rank efetivo reduzido exigem cautela: estabilidade numérica não garante refinamento útil ou raciocínio latente. Não se mediu competência semântica ou especialização por trajectórias.

## Recursos e acertos

| Braço | Bytes corretos R3, média (de 15.360) | Tempo CPU médio ± DP (s) | Pico RSS médio ± DP (MiB) |
|---|---:|---:|---:|
"""
    for arm in ARMS:
        x=s[arm];t=x["train_seconds"];m=x["peak_process_rss_mib"];txt+=f'| {arm} | {fmt(x["depths"]["3"]["byte_correct"]["mean"],2)} | {fmt(t["mean"],2)} ± {fmt(t["sample_sd"],2)} | {fmt(m["mean"],2)} ± {fmt(m["sample_sd"],2)} |\n'
    txt+="""
![Acertos R3 e recursos medidos em CPU](metricas_e_recursos.svg)

Tempos de execução concorrente e RSS por processo são descritivos, não teste isolado de desempenho/VRAM. A soma analítica de pesos, gradientes e dois momentos AdamW FP32 é 4.016.128 B (~3,830 MiB), sem ativações e runtime. Nenhuma demonstração de qualidade equivalente a um modelo denso de 4B. Nenhum ganho de VRAM ou inferência em GPU foi medido. As quatro seeds reutilizam as mesmas janelas DEV; não representam 4 conjuntos independentes.

## Revisão final de identidade ocultada

"""+blind+f"""

## Artefatos e integridade

Relatórios terminais congelados no commit {a["source_results_commit"]}, SHA-256 completos por arquivo/gate e digests de inicialização e sorteio no [aggregate.json](aggregate.json), que também inclui todas as 12 profundidades por seed, métricas, estatísticas, contagens finitas e testes dos critérios. Fontes e hashes do paper no mesmo agregado. Relatórios brutos em [results/](../). Regerar (sem treino): python aggregate_r19.py --results .. --output . --source-commit {a["source_results_commit"]} --blind-file BLIND_VERDICT.md.
"""
    return txt
def style(ax,title,y):
    ax.set_title(title,loc="left",fontweight="bold",pad=10);ax.set_ylabel(y);ax.grid(axis="y",alpha=.2,color="#8190A2");ax.set_axisbelow(True)
def depth_axis(ax):
    ax.set_xticks(DEPTHS);ax.set_xlim(.7,12.3);ax.axvline(3,color="#9AA4B1",linestyle="--",lw=.9);ax.set_xlabel("Ciclos de core (R)")
def line(ax,arm,vec,label=True,ms=4):
    ax.plot(DEPTHS,[x if finite(x) else np.nan for x in vec],color=COLOR[arm],linestyle=LINE[arm],marker=MARK[arm],ms=ms,lw=1.7,label=LABEL[arm] if label else None,alpha=.92)
def save(fig,out,name):
    fig.savefig(out/(name+".svg"),metadata={"Date":None},bbox_inches="tight",facecolor="white")
    fig.savefig(out/(name+".png"),dpi=160,metadata={"Software":"R19 aggregate_r19.py"},bbox_inches="tight",facecolor="white")
    plt.close(fig)
def charts(a,out,prov):
    rows=a["seeds"];s=a["summary"];flag=" · RASCUNHO" if prov else ""
    fig,axs=plt.subplots(3,2,figsize=(11.7,10))
    fig.suptitle("R19 · BPC por profundidade de inferência",x=.06,y=.99,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.95,"E2-lite · 251.008 parâmetros · mesmos 3.600 ciclos de treino por braço"+flag,fontsize=11,color="#4D6075")
    ax=axs[0,0]
    for arm in ARMS:
        v=[s[arm]["depths"][str(k)]["bpc"]["mean"] for k in DEPTHS];line(ax,arm,v,True)
    style(ax,"Média por profundidade","BPC (↓)");depth_axis(ax)
    axs[0,1].axis("off")
    handles,labels=ax.get_legend_handles_labels();axs[0,1].legend(handles,labels,loc="center left",frameon=False,fontsize=13)
    for ax,r in zip(axs[1:].flat,rows):
        for arm,z in r["arms"].items():line(ax,arm,[z["depths"][str(k)]["bpc"] for k in DEPTHS],False)
        style(ax,"Seed "+str(r["seed"]),"BPC (↓)");depth_axis(ax)
    for ax in list(axs[1:].flat)[len(rows):]:ax.axis("off")
    allv=[z["depths"][str(k)]["bpc"] for r in rows for z in r["arms"].values() for k in DEPTHS if finite(z["depths"][str(k)]["bpc"])]
    lo,hi=min(allv),max(allv);pad=max(.03,(hi-lo)*.08)
    for ax in [axs[0,0]]+list(axs[1:].flat)[:len(rows)]:ax.set_ylim(lo-pad,hi+pad)
    fig.text(.06,.025,"Mesmos limites verticais em todos os painéis; linha vertical marca R3. DEV fixo; valores não finitos sem imputação.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.88,wspace=.30,hspace=.55);save(fig,out,"curvas_profundidade")

    fig,axs=plt.subplots(1,2,figsize=(11.7,5.2));fig.suptitle("R19 · Qualidade-base e estabilidade numérica",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.915,"Parâmetros e ciclos de treino igualados; braços A–D"+flag,fontsize=11,color="#4D6075")
    x=np.arange(len(rows)); seedlabels=[r["seed"] for r in rows]
    for ax,key,ttl,ylab in [(axs[0],"r3","BPC em R3","Bits por byte (↓)"),(axs[1],"delta","ΔBPC R6−R3","BPC; zero = inalterado")]:
        for i,arm in enumerate(ARMS):
            v=[r["arms"][arm]["depths"]["3"]["bpc"] if key=="r3" else r["arms"][arm]["delta_from_r3"]["6"] for r in rows]
            ax.scatter(x+(i-1.5)*.16,[z if finite(z) else np.nan for z in v],color=COLOR[arm],marker=MARK[arm],s=68,label=LABEL[arm])
        ax.set_xticks(x,seedlabels);ax.set_xlim(-.5,len(rows)-.5);ax.set_xlabel("Seed");style(ax,ttl,ylab)
    axs[1].axhline(0,color="#203144",lw=.9);axs[1].axhline(.1,color="#B52B2B",linestyle="--",lw=1,label="Limiar +0,1")
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",bbox_to_anchor=(.5,.08),ncol=4,frameon=False,fontsize=10)
    fig.text(.06,.025,"A linha vermelha em Δ marca +0,1 BPC. Estabilidade plana pode refletir movimento latente quase nulo; veja diagnóstico.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.09,right=.97,bottom=.23,top=.78,wspace=.32);save(fig,out,"bpc_r3_e_deltas")
    fig,axs=plt.subplots(2,2,figsize=(11.7,7.8));fig.suptitle("R19 · Diagnósticos geométricos por profundidade",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.935,"Médias das seeds; diagnósticos finais DEV, covariâncias centradas por minibatch"+flag,fontsize=11,color="#4D6075")
    panels=[("participation_rank","Rank de participação","Rank",False),("top_eigen_fraction","Fração do maior autovalor","0 a 1",False),
            ("mean_angular_step_rad","Passo angular do core","rad (symlog; 10⁻⁶ linear)",True),("unit_norm_max_error","Erro de norma unitária (esfera)","Erro (unid. 10⁻⁷)",False)]
    for ax,(key,title,ylab,symlog) in zip(axs.flat,panels):
        for arm in ARMS:
            if key=="unit_norm_max_error" and arm=="A":continue
            v=[s[arm]["depths"][str(k)][key]["mean"] for k in DEPTHS];v=[z*1e7 if finite(z) else z for z in v] if key=="unit_norm_max_error" else v;line(ax,arm,v)
        style(ax,title,ylab);depth_axis(ax)
        if symlog:ax.set_yscale("symlog",linthresh=1e-6);ax.set_ylim(bottom=0)
        if key=="unit_norm_max_error":ax.set_ylim(bottom=0)
        if key=="top_eigen_fraction":ax.set_ylim(0,1.05)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",bbox_to_anchor=(.5,.074),ncol=4,frameon=False,fontsize=10)
    fig.text(.06,.025,"Norma A não se aplica; erro em unidades de 10⁻⁷. Escala angular symlog inclui zero. Plano/baixo passo angular ≠ raciocínio ou representação útil.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.105,right=.97,bottom=.18,top=.86,wspace=.38,hspace=.50);save(fig,out,"diagnosticos_geometria")
    fig,axs=plt.subplots(1,3,figsize=(11.7,4.8));fig.suptitle("R19 · Acertos do R3 e recursos em CPU",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.91,"Médias das seeds; pontos mostram valores individuais"+flag,fontsize=11,color="#4D6075")
    for ax,key,ttl,ylab in [(axs[0],"byte","Bytes corretos R3","de 15.360 (↑)"),(axs[1],"train_seconds","Tempo observado","Segundos"),(axs[2],"peak_process_rss_mib","Pico RSS CPU","MiB de RAM")]:
        all_points=[]
        for i,arm in enumerate(ARMS):
            v=[r["arms"][arm]["depths"]["3"]["byte_correct"] if key=="byte" else r["arms"][arm][key] for r in rows];vv=[z for z in v if finite(z)]
            if not vv:continue
            all_points.extend(vv)
            ax.scatter(np.full(len(vv),i)+np.linspace(-.12,.12,len(vv)),vv,s=38,color=COLOR[arm],marker=MARK[arm],alpha=.8)
            ax.plot([i-.23,i+.23],[mean(vv),mean(vv)],color=COLOR[arm],lw=3)
            ax.annotate(fmt(mean(vv),0 if key=="byte" else 1),(i,mean(vv)),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9)
        ax.set_xticks(range(4),list(ARMS));ax.set_xlim(-.5,3.5);style(ax,ttl,ylab);ax.set_ylim(0,max(all_points)*1.23)
    fig.text(.06,.025,"Tempo concorrente e RSS por processo são descritivos; não são benchmark isolado, FLOPs ou VRAM.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.08,right=.98,bottom=.16,top=.76,wspace=.50);save(fig,out,"metricas_e_recursos")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--results",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--source-commit",required=True)
    ap.add_argument("--blind-file",type=Path);ap.add_argument("--provisional",action="store_true");ap.add_argument("--preview-seeds",type=int,default=2)
    args=ap.parse_args();seeds=SEEDS[:args.preview_seeds] if args.provisional else SEEDS
    assert args.provisional or args.blind_file
    blind=args.blind_file.read_text().strip() if args.blind_file else "RASCUNHO: revisão cega pendente."
    a=aggregate(args.results,seeds,args.source_commit);args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"aggregate.json").write_text(json.dumps(a,indent=2,ensure_ascii=False)+"\n");(args.output/"README.md").write_text(report(a,blind,args.provisional));charts(a,args.output,args.provisional)
    dst=args.output/"aggregate_r19.py"
    if Path(__file__).resolve()!=dst.resolve():shutil.copyfile(__file__,dst)
    if not args.provisional:
        vd=args.output/"BLIND_VERDICT.md"
        if args.blind_file.resolve()!=vd.resolve():shutil.copyfile(args.blind_file,vd)
        names=["README.md","aggregate.json","aggregate_r19.py","BLIND_VERDICT.md"]+[stem+ext for stem in ("curvas_profundidade","bpc_r3_e_deltas","diagnosticos_geometria","metricas_e_recursos") for ext in (".svg",".png")]
        (args.output/"FINAL_STAGE_SHA256.txt").write_text("".join(f"{sha(args.output/n)}  {n}\n" for n in names))
    print(json.dumps({"criteria":a["criteria"],"r3":{k:v["depths"]["3"]["bpc"] for k,v in a["summary"].items()}},ensure_ascii=False))
if __name__=="__main__":main()

