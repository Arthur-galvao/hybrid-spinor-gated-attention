#!/usr/bin/env python3
"""Aggregate audited R19 MP2S extension and frozen R19 AdamW controls. No model execution."""
import argparse,hashlib,json,math,shutil
from pathlib import Path
from statistics import mean,stdev,median
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS=[913,914,915,916];DEPTHS=list(range(1,13))
FILES={"A":"paper_residual_fixed3.json","B":"paper_sphere_fixed3.json"}
ARMS=["A_Adam","A_MP","B_Adam","B_MP"]
LABEL={"A_Adam":"A · AdamW","A_MP":"A · MP2S","B_Adam":"B · AdamW","B_MP":"B · MP2S"}
COLOR={"A_Adam":"#176C8A","A_MP":"#2A855D","B_Adam":"#B75224","B_MP":"#7953A5"}
MARK={"A_Adam":"o","A_MP":"^","B_Adam":"s","B_MP":"D"}
LINE={"A_Adam":"--","A_MP":"-","B_Adam":"--","B_MP":"-"}
PAPER_COMMIT="0430bbc2ae9c56a2e8de5e0813cb010916cd4782"
PAPER_SHA="6905849ac57ccbb7e8247cc299cf2cb765a3478cbd11c86762940ae3fe4ff951"
DATA="ab1cc1c7f64dc032a5c4703693fed4f83e8aef0ce0442a9b6ba278048e9a3da4";VAL="992602b4d6adf78719069202e56959f84571e83df1885051e9547c4a65798e38"
ADAM_COMMIT="f92a0cab117e76085f18622bd18beff9969d7c7e"
DIAG=["participation_rank","top_eigen_fraction","mean_angular_step_rad","unit_norm_max_error"]
METRICS=["bpc","byte_correct","byte_accuracy"]+DIAG
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,"axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#A4ABB5","axes.labelcolor":"#203144","xtick.color":"#203144","ytick.color":"#203144","text.color":"#132942",
 "figure.facecolor":"white","axes.facecolor":"white","svg.fonttype":"none","svg.hashsalt":"R19-MP2S-gutenberg-20261230"})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)
def stat(xs):
    z=[x for x in xs if finite(x)];n=len(z)
    return {"n":n,"mean":mean(z) if n else None,"sample_sd":stdev(z) if n>1 else None,"median":median(z) if n else None,
            "min":min(z) if n else None,"max":max(z) if n else None}
def diff(a,b):return a-b if finite(a) and finite(b) else None
def check_eval(e):
    assert e["ascii_labels"]==15360 and e["diagnostic_batches"]<=30 and e["finite_state_batches"]<=30
    if e["finite"]:
        assert e["nonfinite_batches"]==0 and finite(e["bpc"]) and math.isclose(e["bpc"],e["nll_nats"]/math.log(2),rel_tol=1e-9)
        assert math.isclose(e["next_byte_accuracy"],e["next_byte_correct"]/15360,rel_tol=1e-9)
    else:assert e["bpc"] is None and e["next_byte_accuracy"] is None
    for k in DIAG: assert e["diagnostics"][k] is None or finite(e["diagnostics"][k])
    return {"finite":e["finite"],"nonfinite_batches":e["nonfinite_batches"],"finite_state_batches":e["finite_state_batches"],
      "diagnostic_batches":e["diagnostic_batches"],"bpc":e["bpc"],"byte_correct":e["next_byte_correct"],"byte_accuracy":e["next_byte_accuracy"],**e["diagnostics"]}
def read_report(root,seed,arch,opt):
    f=root/f"s{seed}";filename=FILES[arch];p=f/filename
    manifest=dict((s.split()[1],s.split()[0]) for s in (f/"SHA256SUMS.txt").read_text().splitlines() if s.strip())
    assert sha(p)==manifest[filename]
    r=json.loads(p.read_bytes());c=r["config"];m=c["model_config"]
    assert c["name"]==filename.removesuffix(".json") and c["seed"]==seed and c["paper_commit"]==PAPER_COMMIT and c["paper_sha256"]==PAPER_SHA
    assert c["data_hashes"]["stats.json"]==DATA and c["validation_digest"]==VAL and c["validation_windows"]==240
    assert c["params"]==251008 and c["steps"]==1200 and c["batch"]==8 and c["context"]==64 and c["lr"]==.003
    assert m["sphere"]==(arch=="B") and m["anchor"]==0 and m["train_depth"]=="R3" and m["vocab"]==256 and m["patch"]==4
    assert c["torch"]=="2.16.0+cpu" and c["numpy"]=="2.3.5" and c["python"].startswith("3.12.16")
    assert [t["step"] for t in r["trace"]]==[0,100,200,300,600,900,1200]
    assert list(r["trace"][-1]["dev"])==list(map(str,DEPTHS))
    for e in r["trace"]:
        if e["step"]:
            assert e["actual_budget"]==c["sampler"][str(e["step"])] and e["actual_depth"]==c["depth_schedule"][str(e["step"])]
        for v in e["dev"].values():check_eval(v)
    b=r["actual_train_budget"];d=r["actual_depth_budget"]
    assert b==c["sampler"]["1200"] and b["updates"]==1200 and b["ascii_labels"]==614400
    assert d==c["depth_schedule"]["1200"] and d["cycles"]==3600 and d["histogram"]=={"2":0,"3":1200,"4":0}
    assert r["source_data_rechecked"] and not r["gpu_vram_measured"]
    assert all(finite(r[k]) for k in ("train_seconds","peak_process_rss_mib"))
    assert r["analytic_fp32_bytes"]["parameters"]==1004032 and r["analytic_fp32_bytes"]["gradients"]==1004032
    if opt=="MP":
        assert len(c["selected_weights"])==(37 if arch=="A" else 42) and len(c["excluded_weights"])==20
        assert c["expected_hook_counts"]==r["actual_hook_counts"] and len(c["expected_hook_counts"])==len(c["selected_weights"])
        for e in r["trace"][1:]:
            expected={k:{nm:v*e["step"]//1200 for nm,v in h.items()} for k,h in c["expected_hook_counts"].items()}
            assert e["actual_hook_counts"]==expected
            assert finite(e["train_last_loss"])
        mem=c["analytic_optimizer_bytes"]
        assert all(r["analytic_fp32_bytes"][k]==v for k,v in mem.items())
        persistent=sum(mem[k] for k in ("cov_and_root","momentum","adam_excluded_m_v"));capture=mem["capture_grams"]
    else:
        assert r["analytic_fp32_bytes"]["subtotal"]==4016128
        persistent=r["analytic_fp32_bytes"]["adam_m_v"];capture=0
        mem={"adam_m_v":persistent}
    depth={k:check_eval(v) for k,v in r["trace"][-1]["dev"].items()}
    return r,{"filename":filename,"sha256":sha(p),"review_sha256":c["review_sha256"],
      "initialization_digest":c["initialization_digest"],"sampler_digest":b["digest"],"unique_windows":b["unique_windows"],"depth_digest":d["digest"],
      "train_seconds":r["train_seconds"],"peak_process_rss_mib":r["peak_process_rss_mib"],
      "optimizer_analytic_bytes":mem,"persistent_optimizer_bytes":persistent,"capture_grams_bytes":capture,
      "params_grad_bytes":2008064,"depths":depth,
      "delta_from_r3":{str(k):diff(depth[str(k)]["bpc"],depth["3"]["bpc"]) for k in DEPTHS}}
def aggregate(adamroot,mproot,seeds,commit):
    rows=[];pins={}
    for seed in seeds:
        row={"seed":seed,"arms":{}}
        for arch in "AB":
            a,aa=read_report(adamroot,seed,arch,"Adam");b,bb=read_report(mproot,seed,arch,"MP")
            c,e=a["config"],b["config"]
            assert e["historical_control_sha256"]==aa["sha256"] and e["historical_review_sha256"]==aa["review_sha256"]
            assert e["source_pins"]["r19_original"]==c["source_pins"]
            assert all(c[k]==e[k] for k in c if k not in ["scope","primary","source_pins","review_sha256"])
            assert a["trace"][0]["dev"]==b["trace"][0]["dev"]
            assert a["actual_train_budget"]==b["actual_train_budget"] and a["actual_depth_budget"]==b["actual_depth_budget"]
            bb["historical_control_sha256"]=e["historical_control_sha256"];bb["historical_review_sha256"]=e["historical_review_sha256"]
            bb["initial_eval_digest"]=e["initial_eval_digest"];bb["selected_weight_count"]=len(e["selected_weights"]);bb["excluded_weight_count"]=len(e["excluded_weights"])
            bb["hook_counts_verified"]=True
            row["arms"][arch+"_Adam"]=aa;row["arms"][arch+"_MP"]=bb
            if not pins:pins={"MP":e["source_pins"],"Adam":c["source_pins"],"data_hashes":e["data_hashes"]}
            else: assert pins["MP"]==e["source_pins"] and pins["Adam"]==c["source_pins"] and pins["data_hashes"]==e["data_hashes"]
        row["delta_mp_minus_adam"]={arch:diff(row["arms"][arch+"_MP"]["depths"]["3"]["bpc"],row["arms"][arch+"_Adam"]["depths"]["3"]["bpc"]) for arch in "AB"}
        row["interaction_B_minus_A"]=diff(row["delta_mp_minus_adam"]["B"],row["delta_mp_minus_adam"]["A"])
        rows.append(row)
    summaries={}
    for arm in ARMS:
        z=[r["arms"][arm] for r in rows];memo=[v["optimizer_analytic_bytes"] for v in z];assert all(m==memo[0] for m in memo)
        summaries[arm]={"depths":{str(k):{**{m:stat([r["depths"][str(k)][m] for r in z]) for m in METRICS},
          "finite_seeds":sum(r["depths"][str(k)]["finite"] for r in z),"nonfinite_batches":sum(r["depths"][str(k)]["nonfinite_batches"] for r in z)} for k in DEPTHS},
          "delta_from_r3":{str(k):stat([r["delta_from_r3"][str(k)] for r in z]) for k in DEPTHS},
          "train_seconds":stat([r["train_seconds"] for r in z]),"peak_process_rss_mib":stat([r["peak_process_rss_mib"] for r in z]),
          "optimizer_analytic_bytes":memo[0],"persistent_optimizer_bytes":z[0]["persistent_optimizer_bytes"],"capture_grams_bytes":z[0]["capture_grams_bytes"],"params_grad_bytes":2008064}
    criteria={}
    for arch in "AB":
        v=[r["delta_mp_minus_adam"][arch] for r in rows];s=stat(v);wins=sum(finite(x) and x<0 for x in v)
        criteria[arch]={"paired_delta":s,"improvement_count":wins,"practical_threshold_pass":wins>=3 and s["n"]>=3 and s["median"]<=-.01}
    collapse={}
    for opt in ("Adam","MP"):
        arm="B_"+opt
        count=sum(not r["arms"][arm]["depths"]["4"]["finite"] or (finite(r["arms"][arm]["delta_from_r3"]["4"]) and r["arms"][arm]["delta_from_r3"]["4"]>=1) for r in rows)
        collapse[arm]={"count":count,"threshold_seeds":3,"criterion_triggered":count>=3,"scope":"R19 prereg criterion reused descriptively for optimizer contrast"}
    return {"study":"R19 conditional reduced MP2S optimizer-only extension, matched 2x2 A/B",
        "source_results_commit":commit,"frozen_adam_results_commit":ADAM_COMMIT,"paper_commit":PAPER_COMMIT,"paper_sha256":PAPER_SHA,
        "source_pins":pins,"validation_digest":VAL,"params_each":251008,"updates_each":1200,"train_labels_each":614400,
        "core_cycles_each":3600,"dev_labels_each":15360,"n_seeds":len(rows),"seeds":rows,"summary":summaries,"criteria":criteria,
        "interaction_B_minus_A":stat([r["interaction_B_minus_A"] for r in rows]),"collapse_r4_exploratory":collapse,
        "scope":{"gpu_vram_measured":False,"independent_final_test":False,"lexical_test":False,"exact_paper_reproduction":False,
                 "C_or_D_MP_tested":False,"generalization_claim":False}}
def fmt(x,d=6):return "N/D" if not finite(x) else f"{x:.{d}f}".replace(".",",")
def sgn(x,d=6):return "N/D" if not finite(x) else f"{x:+.{d}f}".replace(".",",")
def mib(x):return x/2**20
def report(a,blind,prov):
    s=a["summary"];c=a["criteria"];ix=a["interaction_B_minus_A"];n=a["n_seeds"]
    txt=f"""# R19-MP2S — Ablação condicional do otimizador (2×2 A/B)

{'> RASCUNHO LOCAL: incompleto, não publicar.' if prov else '> 8 treinos MP2S novos e 8 controles AdamW congelados da R19; quatro seeds pareadas.'}

## Pergunta e controle

Adaptação reduzida de MP-2S das seções 8.1/8.2 (pp.50–53) do [paper Spinor Loop Transformer](https://github.com/evaccorp/spinor_loop_transformer/blob/{PAPER_COMMIT}/spinor_loop_transformer.pdf), SHA-256 {PAPER_SHA}. A arquitetura A é o baseline residual, B o bloco esférico bilinear de profundidade fixa R3 da [R19 primária](../../../paper/results/summary/README.md). Aqui, cada arquitetura tem seu próprio controle AdamW já publicado e o novo braço MP2S. Não se alteram arquitetura, profundidade, parâmetros, dados, sorteios ou inicialização. O controle original é reutilizado por digest, sem novo treino. C (profundidade variável) e D (âncora) **não foram testados com MP2S**.

O [protocolo](../../PROTOCOL.md) fixa 251.008 parâmetros por fit, V256 byte/patch4, 1.200 atualizações B8/T64, 614.400 alvos, 3.600 ciclos R3 e as mesmas 240 janelas DEV (15.360 alvos); mesmo LR 0,003 e agenda, decay e clipping. Cada braço MP reconstrói configuração, digest de estado inicial completo/RNG, sorteios e avaliação R3 do passo 0, idênticos ao controle AdamW histórico correspondente. Os hashes dos oito controles congelados estão no agregado e são verificados contra cada relatório MP. Nenhum peso reaproveitado. Sem teste final independente, sem lexical e sem relação causal com R17/R18.

MP2S apenas nas matrizes lineares selecionadas (37 A, 42 B); 20 tensores de cada arquitetura permanecem AdamW. Covariâncias bilaterais das ativações e gradientes capturadas por hook a cada visita, EMA β=0,92, correção da escala do gradiente e clipping global único; raiz inversa Newton–Schulz FP32 com guarda de residual, Muon aproximado de cinco passos, momentum 0,95, graft e ganho 0,45√max(dim). Contagens de hooks progressivas e terminais conferidas. Não inclui as guardas geométricas completas §8.3, W2 floor/Stiefel, kernel GPU, precessão ou Loxo/POVM; não é reprodução exata do paper.

## Métrica primária: BPC R3 em DEV (menor é melhor)

| Seed | A AdamW | A MP2S | ΔA MP−Adam | B AdamW | B MP2S | ΔB MP−Adam | Interação ΔB−ΔA |
|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for r in a["seeds"]:
        z=r["arms"];d=r["delta_mp_minus_adam"]
        txt+=f'| {r["seed"]} | {fmt(z["A_Adam"]["depths"]["3"]["bpc"])} | {fmt(z["A_MP"]["depths"]["3"]["bpc"])} | {sgn(d["A"])} | {fmt(z["B_Adam"]["depths"]["3"]["bpc"])} | {fmt(z["B_MP"]["depths"]["3"]["bpc"])} | {sgn(d["B"])} | {sgn(r["interaction_B_minus_A"])} |\n'
    txt+=f'| Média | {fmt(s["A_Adam"]["depths"]["3"]["bpc"]["mean"])} | {fmt(s["A_MP"]["depths"]["3"]["bpc"]["mean"])} | {sgn(c["A"]["paired_delta"]["mean"])} | {fmt(s["B_Adam"]["depths"]["3"]["bpc"]["mean"])} | {fmt(s["B_MP"]["depths"]["3"]["bpc"]["mean"])} | {sgn(c["B"]["paired_delta"]["mean"])} | {sgn(ix["mean"])} |\n'
    txt+="""
| Contraste primário | Média | DP amostral | Mediana | Extremos | Seeds melhoraram | Limiar prático |
|---|---:|---:|---:|---:|---:|---|
"""
    for arch in "AB":
        q=c[arch];d=q["paired_delta"];txt+=f'| Δ{arch} | {sgn(d["mean"])} | {fmt(d["sample_sd"])} | {sgn(d["median"])} | [{sgn(d["min"])}, {sgn(d["max"])}] | {q["improvement_count"]}/{n} | {"Passou" if q["practical_threshold_pass"] else "Não passou"} |\n'
    txt+=f'| ΔB−ΔA | {sgn(ix["mean"])} | {fmt(ix["sample_sd"])} | {sgn(ix["median"])} | [{sgn(ix["min"])}, {sgn(ix["max"])}] | — | — |\n'
    txt+="""
Limiar prático pré-registrado: ≥3/4 seeds com BPC menor e mediana Δ≤−0,01 BPC. Δ negativo favorece MP; interação negativa sugere melhora maior de MP em B do que em A **neste conjunto de seeds e protocolo**. Não é teste estatístico de interação universal.

![Qualidade, ganhos e interação](bpc_e_interacao.svg)

## Generalização de profundidade R1–R12

| Braço | BPC R3 (média) | BPC R4 | BPC R6 | BPC R12 | ΔR6−R3 média ± DP | Finito R1–R12 |
|---|---:|---:|---:|---:|---:|---:|
"""
    for arm in ARMS:
        x=s[arm];v=[x["depths"][str(k)]["bpc"]["mean"] for k in (3,4,6,12)];d=x["delta_from_r3"]["6"];nfinite=sum(x["depths"][str(k)]["finite_seeds"] for k in DEPTHS)
        txt+=f'| {LABEL[arm]} | {fmt(v[0],5)} | {fmt(v[1],5)} | {fmt(v[2],5)} | {fmt(v[3],5)} | {sgn(d["mean"],5)} ± {fmt(d["sample_sd"],5)} | {nfinite}/{n*12} |\n'
    txt+="""
![Curvas por profundidade, médias e por seed](curvas_profundidade.svg)

A condição de colapso pré-registrada na R19 primária era ΔR4−R3≥1 BPC ou R4 não finito em ≥3/4 seeds de B. Recalculada aqui **descritivamente** para os braços de otimizador, sem mover a definição, sem escolher outra profundidade após observar dados:
"""
    for arm,q in a["collapse_r4_exploratory"].items():txt+=f'- {LABEL[arm]}: {q["count"]}/{n}; critério coletivo {"atingido" if q["criterion_triggered"] else "não atingido"}.\n'
    txt+="\n| Seed | Braço | ΔR4−R3 | ΔR6−R3 | ΔR12−R3 |\n|---:|---|---:|---:|---:|\n"
    for r in a["seeds"]:
        for arm,z in r["arms"].items():txt+=f'| {r["seed"]} | {LABEL[arm]} | {sgn(z["delta_from_r3"]["4"],5)} | {sgn(z["delta_from_r3"]["6"],5)} | {sgn(z["delta_from_r3"]["12"],5)} |\n'
    txt+="""
![Deterioração em profundidades selecionadas](deterioracao_profundidade.svg)

Deterioração grande mas finita em R6/R12 não implica falha numérica; distingue-se do limiar específico em R4. Não emitir tokens intermediários e manter norma unitária não garantem que os estados refinem representações úteis. Esta extensão não demonstra cura pelo agendamento variável/âncora porque MP2S não foi aplicado a C/D.

## Custo em CPU e buffers analíticos

| Braço | Acerto byte R3 (média, de 15.360) | Tempo CPU médio ± DP (s) | Pico RSS médio ± DP (MiB) | Otimizador persistente (bytes) | Buffer Gram de captura (bytes) |
|---|---:|---:|---:|---:|---:|
"""
    for arm in ARMS:
        x=s[arm];t=x["train_seconds"];r=x["peak_process_rss_mib"]
        txt+=f'| {LABEL[arm]} | {fmt(x["depths"]["3"]["byte_correct"]["mean"],2)} | {fmt(t["mean"],2)} ± {fmt(t["sample_sd"],2)} | {fmt(r["mean"],2)} ± {fmt(r["sample_sd"],2)} | {x["persistent_optimizer_bytes"]} | {x["capture_grams_bytes"]} |\n'
    txt+="""
![Recursos medidos em CPU e buffers analíticos](metricas_e_recursos.svg)

Pesos+gradientes FP32 somam separadamente 2.008.064 bytes por braço. AdamW persistente = dois momentos; MP2S persistente = covariâncias/raízes + momentum + momentos AdamW excluídos; captura Gram é quadro analítico adicional, não medição de pico ou promessa de simultaneidade de todos os buffers. Não inclui ativações, temporários de implementação ou runtime. RSS medido é memória do processo CPU, não VRAM. Tempo concorrente dos controles históricos e novos fits é descritivo, não benchmark isolado, nem iso-FLOPs. Não houve teste de RX7600, equivalência a 4B ou avaliação lexical.

## Interpretação

"""
    txt+=f'Na R3, MP2S mudou o BPC médio de A em {sgn(c["A"]["paired_delta"]["mean"])} e de B em {sgn(c["B"]["paired_delta"]["mean"])}; interação {sgn(ix["mean"])}. As quedas relativas de BPC, contra os próprios controles AdamW, são {fmt(-100*c["A"]["paired_delta"]["mean"]/s["A_Adam"]["depths"]["3"]["bpc"]["mean"],2)}% (A) e {fmt(-100*c["B"]["paired_delta"]["mean"]/s["B_Adam"]["depths"]["3"]["bpc"]["mean"],2)}% (B). A comparação é pareada por seed. O menor BPC médio R3 entre os quatro braços foi {LABEL[min(ARMS,key=lambda k:s[k]["depths"]["3"]["bpc"]["mean"])]}. O ganho em R3 não estabelece ganho em profundidade, nem eficiência. Uma próxima comparação controlada contemplaria MP2S em C/D (profundidade variável/âncora), exclusivamente após aprovação explícita e com mesmos controles/orçamento; nenhuma execução C/D MP foi feita nesta etapa. A R19 primária é uma adaptação E2-lite, não reprodução integral; esta extensão isola somente a diferença entre otimizadores nela. Os quatro pares reusam as mesmas janelas DEV, não quatro conjuntos independentes.\n'
    txt+="""
## Revisão final de identidade ocultada

"""+blind+f"""

## Integridade

Oito novos relatórios terminais publicados no commit {a["source_results_commit"]}; oito controles históricos congelados em {ADAM_COMMIT}. O [aggregate.json](aggregate.json) inclui todos os valores completos por seed e profundidade, contagens de finitude, métricas geométricas, deltas e interação, hashes dos 16 relatórios/gates, fonte/paper e buffers analíticos. Regeração sem treinamento: python aggregate_mp2s.py --adam-results ../../../paper/results --mp-results .. --output . --source-commit {a["source_results_commit"]} --blind-file BLIND_VERDICT.md.
"""
    return txt
def style(ax,t,y):ax.set_title(t,loc="left",fontweight="bold",pad=10);ax.set_ylabel(y);ax.grid(axis="y",alpha=.20,color="#8190A2");ax.set_axisbelow(True)
def dax(ax):ax.set_xticks(DEPTHS);ax.set_xlim(.7,12.3);ax.axvline(3,color="#9AA4B1",ls="--",lw=.9);ax.set_xlabel("Ciclos de core (R)")
def save(fig,out,stem):
    fig.savefig(out/(stem+".svg"),metadata={"Date":None},bbox_inches="tight",facecolor="white")
    fig.savefig(out/(stem+".png"),dpi=160,metadata={"Software":"R19 MP2S aggregate"},bbox_inches="tight",facecolor="white");plt.close(fig)
def chart(a,out,prov):
    rows=a["seeds"];s=a["summary"];flag=" · RASCUNHO" if prov else "";xs=np.arange(len(rows));seeds=[r["seed"] for r in rows]
    fig,axs=plt.subplots(3,2,figsize=(11.7,10))
    fig.suptitle("R19-MP2S · BPC por profundidade",x=.06,y=.99,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.95,"A/B, AdamW (controle congelado) vs. MP2S"+flag,fontsize=11,color="#4D6075")
    def lines(ax,dct,labels=False):
        for arm in ARMS:
            ax.plot(DEPTHS,[z if finite(z) else np.nan for z in dct[arm]],color=COLOR[arm],ls=LINE[arm],marker=MARK[arm],ms=4,lw=1.7,label=LABEL[arm] if labels else None)
        dax(ax)
    p=axs[0,0];lines(p,{arm:[s[arm]["depths"][str(k)]["bpc"]["mean"] for k in DEPTHS] for arm in ARMS},True);style(p,"Média por profundidade","BPC (↓)")
    h,l=p.get_legend_handles_labels();axs[0,1].axis("off");axs[0,1].legend(h,l,loc="center left",frameon=False,fontsize=13)
    for ax,r in zip(axs[1:].flat,rows):
        lines(ax,{arm:[r["arms"][arm]["depths"][str(k)]["bpc"] for k in DEPTHS] for arm in ARMS})
        style(ax,"Seed "+str(r["seed"]),"BPC (↓)")
    for ax in list(axs[1:].flat)[len(rows):]:ax.axis("off")
    vals=[x["depths"][str(k)]["bpc"] for r in rows for x in r["arms"].values() for k in DEPTHS if finite(x["depths"][str(k)]["bpc"])]
    lo,hi=min(vals),max(vals);pad=max(.05,.05*(hi-lo))
    for ax in [p]+list(axs[1:].flat)[:len(rows)]:ax.set_ylim(lo-pad,hi+pad)
    fig.text(.06,.025,"Mesma escala vertical. Linha R3 marca profundidade de treino. DEV fixo; sem imputar valores não finitos.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.88,wspace=.31,hspace=.55);save(fig,out,"curvas_profundidade")
    fig,axs=plt.subplots(1,2,figsize=(11.7,5.5))
    fig.suptitle("R19-MP2S · Qualidade e contraste do otimizador",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.914,"R3 em DEV, mesmo grafo dentro de cada par"+flag,fontsize=11,color="#4D6075")
    p,q=axs
    for i,arm in enumerate(ARMS):
        v=[r["arms"][arm]["depths"]["3"]["bpc"] for r in rows]
        p.scatter(xs+(i-1.5)*.16,[z if finite(z) else np.nan for z in v],s=68,color=COLOR[arm],marker=MARK[arm],label=LABEL[arm])
    p.set_xticks(xs,seeds);p.set_xlim(-.5,len(xs)-.5);p.set_xlabel("Seed");style(p,"BPC R3, quatro braços","Bits por byte (↓)")
    p.legend(loc="lower center",bbox_to_anchor=(.5,-.30),ncol=2,frameon=False,fontsize=10)
    for i,(lab,col,mk,vs) in enumerate([("ΔA","#2A855D","^",[r["delta_mp_minus_adam"]["A"] for r in rows]),("ΔB","#7953A5","D",[r["delta_mp_minus_adam"]["B"] for r in rows]),("ΔB−ΔA","#495563","o",[r["interaction_B_minus_A"] for r in rows])]):
        q.scatter(xs+(i-1)*.18,[v if finite(v) else np.nan for v in vs],color=col,marker=mk,s=68,label=lab)
    q.axhline(0,color="#203144",lw=.9);q.axhline(-.01,color="#B52B2B",ls="--",lw=1);q.set_xticks(xs,seeds);q.set_xlim(-.5,len(xs)-.5);q.set_xlabel("Seed")
    style(q,"Ganho e interação","ΔBPC (negativo favorece MP)");q.legend(loc="lower center",bbox_to_anchor=(.5,-.30),ncol=3,frameon=False,fontsize=10)
    fig.text(.06,.025,"Linha vermelha −0,01: limiar prático da mediana de ΔA/ΔB (também exige ≥3/4 melhorias); não se aplica à interação.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.09,right=.97,bottom=.25,top=.78,wspace=.36);save(fig,out,"bpc_e_interacao")
    fig,axs=plt.subplots(1,3,figsize=(11.7,4.7));fig.suptitle("R19-MP2S · Deterioração ao aumentar profundidade",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.91,"Diferença em relação ao R3 por seed (Δ positivo = pior BPC)"+flag,fontsize=11,color="#4D6075")
    for ax,k in zip(axs,[4,6,12]):
        vals=[]
        for i,arm in enumerate(ARMS):
            v=[r["arms"][arm]["delta_from_r3"][str(k)] for r in rows];vals.extend([z for z in v if finite(z)])
            ax.scatter(xs+(i-1.5)*.16,[z if finite(z) else np.nan for z in v],color=COLOR[arm],marker=MARK[arm],s=45,label=LABEL[arm])
        ax.set_xticks(xs,seeds);ax.set_xlim(-.5,len(xs)-.5);ax.set_xlabel("Seed");ax.axhline(0,color="#203144",lw=.9)
        if k==4:ax.axhline(1,color="#B52B2B",ls="--",lw=1)
        style(ax,f"Δ R{k}−R3","Δ BPC")
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",bbox_to_anchor=(.5,.08),ncol=4,frameon=False)
    fig.text(.06,.025,"Escalas verticais por painel. Linha vermelha R4 = +1 (critério coletivo original de B exige ≥3/4 seeds).",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.08,right=.97,bottom=.23,top=.75,wspace=.46);save(fig,out,"deterioracao_profundidade")
    fig,axs=plt.subplots(1,3,figsize=(11.7,4.9));fig.suptitle("R19-MP2S · Recursos CPU e buffers do otimizador",x=.06,y=.98,ha="left",fontsize=18,fontweight="bold")
    fig.text(.06,.91,"Valores medidos e categorias analíticas separadas"+flag,fontsize=11,color="#4D6075")
    for ax,key,ttl,yl in [(axs[0],"train_seconds","Tempo observado","Segundos"),(axs[1],"peak_process_rss_mib","Pico RSS CPU","MiB de RAM")]:
        vv=[]
        for i,arm in enumerate(ARMS):
            v=[r["arms"][arm][key] for r in rows];vv.extend(v)
            ax.scatter(np.full(len(v),i)+np.linspace(-.09,.09,len(v)),v,s=40,color=COLOR[arm],marker=MARK[arm],alpha=.75)
            ax.plot([i-.18,i+.18],[mean(v),mean(v)],color=COLOR[arm],lw=3)
            ax.annotate(fmt(mean(v),1),(i,mean(v)),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9)
        ax.set_xticks(range(4),["A Adam","A MP","B Adam","B MP"],rotation=20);ax.set_ylim(0,max(vv)*1.24);style(ax,ttl,yl)
    ax=axs[2];perm=[mib(s[z]["persistent_optimizer_bytes"]) for z in ARMS];cap=[mib(s[z]["capture_grams_bytes"]) for z in ARMS]
    ax.bar(range(4),perm,color="#456C90",label="Persistente");ax.bar(range(4),cap,bottom=perm,color="#B99455",label="Captura Gram")
    for i,(p,c) in enumerate(zip(perm,cap)):
        ax.text(i,p/2,fmt(p,2),ha="center",va="center",color="white",fontsize=9,fontweight="bold")
        if c:ax.text(i,p+c/2,fmt(c,2),ha="center",va="center",color="#132942",fontsize=9,fontweight="bold")
    ax.set_xticks(range(4),["A Adam","A MP","B Adam","B MP"],rotation=20);ax.set_ylim(0,max(p+c for p,c in zip(perm,cap))*1.18);style(ax,"Buffers analíticos","MiB (sem pesos/grad.)");ax.legend(loc="lower center",bbox_to_anchor=(.5,-.34),ncol=2,frameon=False,fontsize=9)
    fig.text(.06,.025,"Tempo/RSS descritivos (CPU). Buffers analíticos não são pico; pesos+gradientes, ativações e runtime excluídos do último painel.",fontsize=10,color="#4D6075")
    fig.subplots_adjust(left=.08,right=.98,bottom=.26,top=.75,wspace=.42);save(fig,out,"metricas_e_recursos")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--adam-results",type=Path,required=True);ap.add_argument("--mp-results",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--source-commit",required=True);ap.add_argument("--blind-file",type=Path);ap.add_argument("--provisional",action="store_true");ap.add_argument("--preview-seeds",type=int,default=2)
    args=ap.parse_args();seeds=SEEDS[:args.preview_seeds] if args.provisional else SEEDS
    assert args.provisional or args.blind_file
    blind=args.blind_file.read_text().strip() if args.blind_file else "RASCUNHO: revisão cega pendente."
    a=aggregate(args.adam_results,args.mp_results,seeds,args.source_commit);args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"aggregate.json").write_text(json.dumps(a,indent=2,ensure_ascii=False)+"\n");(args.output/"README.md").write_text(report(a,blind,args.provisional));chart(a,args.output,args.provisional)
    dst=args.output/"aggregate_mp2s.py"
    if Path(__file__).resolve()!=dst.resolve():shutil.copyfile(__file__,dst)
    if not args.provisional:
        vd=args.output/"BLIND_VERDICT.md"
        if args.blind_file.resolve()!=vd.resolve():shutil.copyfile(args.blind_file,vd)
        names=["README.md","aggregate.json","aggregate_mp2s.py","BLIND_VERDICT.md"]+[stem+ext for stem in ("curvas_profundidade","bpc_e_interacao","deterioracao_profundidade","metricas_e_recursos") for ext in (".svg",".png")]
        (args.output/"FINAL_STAGE_SHA256.txt").write_text("".join(f"{sha(args.output/n)}  {n}\n" for n in names))
    assert "{" not in (args.output/"README.md").read_text() and "}" not in (args.output/"README.md").read_text()
    print(json.dumps({"criteria":a["criteria"],"interaction":a["interaction_B_minus_A"],"collapse":a["collapse_r4_exploratory"]}))
if __name__=="__main__":main()

