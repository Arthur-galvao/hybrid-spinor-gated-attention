#!/usr/bin/env python3
"""Aggregate complete, independently audited R20 reports. No models/training."""
import argparse, hashlib, json, math
from pathlib import Path
from statistics import mean, median, stdev
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS=(913,914,915,916)
DEPTHS=range(1,13)
ARMS=("B","C","D")
FILENAMES={"B":"paper_sphere_fixed3.json","C":"paper_sphere_random_depth.json","D":"paper_sphere_random_anchor.json"}
LABELS={"B":"B: R3 fixo","C":"C: R2/3/4","D":"D: R2/3/4 + âncora"}
COLORS={"B":"#B45127","C":"#007E83","D":"#6556BF"}
MARKS={"B":"o","C":"s","D":"D"}
DATA="ab1cc1c7f64dc032a5c4703693fed4f83e8aef0ce0442a9b6ba278048e9a3da4"
VAL="992602b4d6adf78719069202e56959f84571e83df1885051e9547c4a65798e38"
PROTOCOL="8517a3a8ef7b5cf3ba80f5b64452b563807844e86c25c4e253ede7269a5e1ed2"
SOURCE="62859566d15a45a9ed05e8d70f58acdc34cd9cdb"
BASE="f2d64008cdaf25a82f19edee8b2bc1f74ba6aa2e"
RAW_COMMIT="f043bc02eb3aca8d4070aa0b8bf5c29a72577e71"
DIAGS=("participation_rank","top_eigen_fraction","mean_angular_step_rad","unit_norm_max_error")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.titlesize":13,
 "axes.labelsize":11,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#A8B3BC",
 "axes.labelcolor":"#203144","xtick.color":"#203144","ytick.color":"#203144","text.color":"#162437",
 "figure.facecolor":"white","axes.facecolor":"white","svg.fonttype":"none","svg.hashsalt":"R20-MP2S-20261230"})
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def finite(x): return isinstance(x,(float,int)) and math.isfinite(x)
def delta(a,b): return a-b if finite(a) and finite(b) else None
def agg(xs):
    z=[x for x in xs if finite(x)]
    return {"n":len(z),"mean":mean(z) if z else None,"sd":stdev(z) if len(z)>1 else None,
            "median":median(z) if z else None,"min":min(z) if z else None,"max":max(z) if z else None}
def load_json(p): return json.loads(p.read_bytes())
def check_eval(e):
    assert e["ascii_labels"]==15360
    assert 0<=e["diagnostic_batches"]<=30 and 0<=e["finite_state_batches"]<=30
    if e["finite"]:
        assert e["nonfinite_batches"]==0 and finite(e["bpc"])
        assert math.isclose(e["bpc"],e["nll_nats"]/math.log(2),rel_tol=1e-9)
        assert math.isclose(e["next_byte_accuracy"],e["next_byte_correct"]/15360,rel_tol=1e-9)
    else: assert e["bpc"] is None and e["next_byte_accuracy"] is None
    assert all(e["diagnostics"][k] is None or finite(e["diagnostics"][k]) for k in DIAGS)
    return e
def load_report(root,seed,arm,opt):
    p=root/"r19"/("paper" if opt=="AdamW" else "mp2s" if arm=="B" else "mp2s_cd")/"results"/f"s{seed}"/FILENAMES[arm]
    manifest=dict((l.split()[1],l.split()[0]) for l in (p.parent/"SHA256SUMS.txt").read_text().splitlines() if l.strip())
    digest=sha(p);assert digest==manifest[p.name],p
    r=load_json(p);c=r["config"]; m=c["model_config"]
    assert c["name"]==p.stem and c["seed"]==seed and c["params"]==251008 and c["steps"]==1200
    assert c["batch"]==8 and c["context"]==64 and c["lr"]==.003
    assert c["data_hashes"]["stats.json"]==DATA and c["validation_digest"]==VAL and c["validation_windows"]==240
    assert c["torch"]=="2.16.0+cpu" and c["numpy"]=="2.3.5" and c["python"].startswith("3.12.16")
    assert m["sphere"] and m["anchor"]==(.1 if arm=="D" else 0) and m["vocab"]==256 and m["patch"]==4
    assert m["train_depth"]==("R3" if arm=="B" else "balanced R2/3/4")
    assert tuple(t["step"] for t in r["trace"])==(0,100,200,300,600,900,1200)
    assert list(r["trace"][-1]["dev"])==list(map(str,DEPTHS))
    assert r["source_data_rechecked"] and not r["gpu_vram_measured"]
    assert all(finite(r[k]) and r[k]>=0 for k in ("train_seconds","peak_process_rss_mib"))
    assert r["actual_train_budget"]==c["sampler"]["1200"]
    assert r["actual_train_budget"]["updates"]==1200 and r["actual_train_budget"]["ascii_labels"]==614400
    assert r["actual_depth_budget"]==c["depth_schedule"]["1200"]
    assert r["actual_depth_budget"]["cycles"]==3600
    assert r["actual_depth_budget"]["histogram"]==({"2":0,"3":1200,"4":0} if arm=="B" else {"2":400,"3":400,"4":400})
    for t in r["trace"]:
        for e in t["dev"].values(): check_eval(e)
        if t["step"]:
            assert t["actual_budget"]==c["sampler"][str(t["step"])]
            assert t["actual_depth"]==c["depth_schedule"][str(t["step"])]
            if opt=="MP2S":
                cnt={name:{k:(t["actual_depth"]["cycles"] if name.startswith("core.") else t["step"])*(128 if k.endswith("_sites") else 1)
                          for k in ("forward_visits","backward_visits","forward_sites","backward_sites")} for name in c["selected_weights"]}
                assert t["actual_hook_counts"]==cnt and finite(t["train_last_loss"])
    if opt=="MP2S":
        assert len(c["selected_weights"])==42 and len(c["excluded_weights"])==20
        assert r["actual_hook_counts"]==c["expected_hook_counts"]==r["trace"][-1]["actual_hook_counts"]
        if arm!="B":assert c["source_pins"]["protocol"]==PROTOCOL
    for k in ("parameters","gradients"):assert r["analytic_fp32_bytes"][k]==1004032
    return r,digest
def row(r,digest):
    c=r["config"]; e=r["trace"][-1]["dev"]; b={k:v["bpc"] for k,v in e.items()}
    return {"sha256":digest,"review_sha256":c["review_sha256"],"train_budget":r["actual_train_budget"],"depth_budget":r["actual_depth_budget"],
            "initialization_digest":c["initialization_digest"],"rng_digest":c["rng_digest"],
            "bpc_by_depth":b,"finite_by_depth":{k:v["finite"] for k,v in e.items()},
            "byte_accuracy_by_depth":{k:v["next_byte_accuracy"] for k,v in e.items()},
            "diagnostics_by_depth":{k:v["diagnostics"] for k,v in e.items()},
            "R3":b["3"],"R6":b["6"],"R12":b["12"],"S":delta(b["6"],b["3"]),"R4_R3":delta(b["4"],b["3"]),"R12_R3":delta(b["12"],b["3"]),
            "train_seconds":r["train_seconds"],"rss_mib":r["peak_process_rss_mib"],"analytic_fp32_bytes":r["analytic_fp32_bytes"]}
def fmt(x,k=3):return "n.d." if x is None else f"{x:.{k}f}"
def stat_text(a,key):
    s=a[key];return f'{fmt(s["mean"])} ± {fmt(s["sd"])}; med {fmt(s["median"])} (n={s["n"]})'
def contrast(rows,left,right):
    ds=[];q=[];count=0
    results=[]
    for seed in SEEDS:
        x,y=rows[str(seed)][left],rows[str(seed)][right]
        guard=all(x["finite_by_depth"][str(d)] and y["finite_by_depth"][str(d)] for d in (3,4,6))
        d=delta(x["S"],y["S"]) if guard else None
        penalty=delta(x["R3"],y["R3"]) if guard else None
        if guard:count+=1
        ds.append(d);q.append(penalty)
        results.append({"seed":seed,"joint_finite_R3_R4_R6":guard,"delta_drift":d,"delta_R3":penalty,
                        "candidate_drift":x["S"] if guard else None})
    sd=agg(ds);qp=agg(q);s=agg([x["candidate_drift"] for x in results]);fav=sum(finite(k) and k<0 for k in ds)
    guard=(count>=3 and fav>=3 and finite(qp["median"]) and qp["median"]<=.1)
    return {"left":left,"right":right,"pairs":results,"joint_finite":count,"favorable_lower_S":fav,
            "delta_S":sd,"delta_R3":qp,"candidate_S":s,
            "stabilization_vs_B":guard and s["median"]<=.1 if right=="B" else None,
            "meaningful_isolated_reduction":guard and sd["median"]<=-.01 if (left,right) in (("C","B"),("D","C")) else None}
def grid(ax):
    ax.grid(axis="y",alpha=.19);ax.set_axisbelow(True)
def save(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=170,bbox_inches="tight",pad_inches=.15,metadata={"Software":"R20 deterministic aggregation"})
    fig.savefig(out/(name+".svg"),bbox_inches="tight",pad_inches=.15,metadata={"Date":None,"Creator":"R20 deterministic aggregation"})
    plt.close(fig)
def plots(rows,contrasts,out):
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.45),layout="constrained")
    for ax,subset in zip(axs,(tuple(DEPTHS),tuple(range(1,7)))):
        for arm in ARMS:
            ys=np.array([[rows[str(s)][arm]["bpc_by_depth"][str(d)] for d in subset] for s in SEEDS],dtype=float)
            for y in ys: ax.plot(subset,y,color=COLORS[arm],alpha=.32,linewidth=1.0)
            ax.plot(subset,np.nanmean(ys,axis=0),color=COLORS[arm],marker=MARKS[arm],markersize=3.7,linewidth=2.6,label=LABELS[arm])
        ax.axvline(3,color="#8996A5",alpha=.8,linestyle=":",linewidth=1.3)
        ax.set_xticks(subset); ax.set_xlabel("Loops de inferência"); ax.set_ylabel("BPC DEV · menor é melhor")
        grid(ax)
    axs[0].set_title("R1–R12 · curva completa")
    axs[1].set_title("R1–R6 · detalhe inicial")
    axs[0].legend(loc="upper left",fontsize=10,frameon=False)
    fig.suptitle("Profundidade de inferência sob MP-2S\n4 seeds por modelo; linhas finas = seeds, linha grossa = média",fontsize=15,weight="bold")
    save(fig,out,"01_curvas_profundidade")
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.5),layout="constrained")
    for ax,key,title in zip(axs,("S","R3"),("Deriva R6 − R3","Qualidade R3 (guarda)")):
        for i,arm in enumerate(ARMS):
            ss=[rows[str(s)][arm][key] for s in SEEDS]
            ax.scatter([i-.09,i-.03,i+.03,i+.09],ss,s=31,color=COLORS[arm],alpha=.87,zorder=4)
            ax.hlines(median([v for v in ss if finite(v)]),i-.22,i+.22,color=COLORS[arm],linewidth=3,zorder=5)
        for j,seed in enumerate(SEEDS):
            off=(-.09,-.03,.03,.09)[j]
            ax.plot([i+off for i in range(3)],[rows[str(seed)][a][key] for a in ARMS],color="#8996A5",alpha=.46,linewidth=.9,zorder=1)
        if key=="S":ax.axhline(.1,color="#182A40",linestyle="--",linewidth=1.2,label="Mediana limite 0,10");ax.legend(frameon=False,loc="upper right",fontsize=10)
        ax.set_xticks(range(3),["B fixo","C variável","D + âncora"]);ax.set_title(title);ax.set_ylabel("BPC · menor é melhor");grid(ax)
    fig.suptitle("Estabilidade e qualidade não são a mesma coisa\nPontos e linhas finas = seeds pareadas; traços = medianas",fontsize=15,weight="bold")
    save(fig,out,"02_deriva_e_qualidade")
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.4),layout="constrained")
    for j,k in enumerate(("C−B","D−C")):
        c=contrasts[k]
        for i,(metric,title,threshold) in enumerate((("delta_drift","Δ da deriva R6−R3",-.01),("delta_R3","Δ de qualidade em R3",.1))):
            ax=axs[j,i]; ys=[x[metric] for x in c["pairs"]]
            xs=list(range(4))
            ax.bar(xs,[v if finite(v) else float("nan") for v in ys],color=["#007E83" if finite(v) and v<0 else "#B45127" for v in ys],width=.62)
            ax.axhline(0,color="#8492A0",linewidth=.9)
            ax.axhline(threshold,linestyle="--",color="#162437",linewidth=1.1,label=f"Limite mediana {threshold:+.2f}")
            ax.set_xticks(xs,list(map(str,SEEDS)));ax.set_ylabel("Diferença (BPC)");ax.set_title(f"{k}: {title}");ax.legend(frameon=False,fontsize=9);grid(ax)
    fig.suptitle("Comparações isoladas por seed: mudança de profundidade e efeito da âncora\nValores negativos = redução; linhas tracejadas = guardas da mediana",fontsize=14,weight="bold")
    save(fig,out,"03_pares_isolados")
    fig,axs=plt.subplots(2,3,figsize=(12,7.8),layout="constrained")
    fields=(("train_seconds","Tempo em CPU (s decorridos)"),("rss_mib","Pico RSS processo (MiB)"),
            ("participation_rank","R3 · rank de participação"),("top_eigen_fraction","R3 · fração maior autovalor"),
            ("mean_angular_step_rad","R3 · passo angular (rad)"),("unit_norm_max_error","R3 · erro máx. norma unitária"))
    for ax,(key,title) in zip(axs.flat,fields):
        for i,arm in enumerate(ARMS):
            ys=[rows[str(s)][arm][key] if key in ("train_seconds","rss_mib") else rows[str(s)][arm]["diagnostics_by_depth"]["3"][key] for s in SEEDS]
            ys=[x for x in ys if finite(x)]
            ax.scatter([i+off for off in (-.09,-.03,.03,.09)][:len(ys)],ys,s=27,color=COLORS[arm],alpha=.87)
            if ys:ax.hlines(mean(ys),i-.20,i+.20,color=COLORS[arm],linewidth=3)
        ax.set_xticks(range(3),["B","C","D"]);ax.set_title(title);grid(ax)
        if key=="unit_norm_max_error":ax.ticklabel_format(style="sci",axis="y",scilimits=(0,0))
    fig.suptitle("Custo observado e diagnósticos de estado\nPontos = seeds; traços = médias. CPU apenas; sem prova de colapso semântico",fontsize=15,weight="bold")
    save(fig,out,"04_custo_e_estado")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path,help="research/agentic_coding")
    p.add_argument("out",type=Path)
    p.add_argument("--audits",type=Path,required=True,help="JSON array with 8 audited seed/arm records")
    p.add_argument("--blind-verdict",type=Path,help="Optional exact independent blind verdict")
    a=p.parse_args(); assert sha(a.root/"r19/mp2s_cd/PROTOCOL.md")==PROTOCOL
    audits=load_json(a.audits);assert len(audits)==8
    auditmap={(e["seed"],e["arm"]):e for e in audits};assert set(auditmap)=={(s,arm) for s in SEEDS for arm in ("C","D")}
    rows={}; historical={}
    for s in SEEDS:
        raw={}; rsha={}; rows[str(s)]={}; historical[str(s)]={}
        for arm in ARMS:
            raw[arm],rsha[arm]=load_report(a.root,s,arm,"MP2S")
            rows[str(s)][arm]=row(raw[arm],rsha[arm])
            if arm in ("C","D"):
                rr,h= load_report(a.root,s,arm,"AdamW"); historical[str(s)][arm]=row(rr,h)
                c=raw[arm]["config"]
                assert c["historical_control_sha256"]==h
                assert c["source_pins"]["r19_original"]==rr["config"]["source_pins"]
                assert raw[arm]["trace"][0]["dev"]==rr["trace"][0]["dev"]
                audit=auditmap[(s,arm)]
                assert audit["report_sha256"]==rsha[arm] and audit["gate_sha256"]==c["review_sha256"]
                assert audit["reevaluated_all_12"] and audit["finite_model_optimizer"] and audit["exact_eval_json"] and audit["exact_log_trace"]
                assert audit["model_tensors"]==62 and audit["model_elements"]==251008
                assert audit["optimizer_tensors"]==270 and audit["optimizer_elements"]==1377092
                assert audit["finite_depths"]==12 and audit["optimizer_updates"]==1200 and audit["labels"]==614400
                assert audit["cycles"]==3600 and audit["core_depth_histogram"]=={"2":400,"3":400,"4":400}
                assert audit["hook_visits_per_direction"]==108000 and audit["hook_sites_per_direction"]==13824000 and audit["excluded_adam_count"]==20
                assert all(len(audit[k])==64 and all(x in "0123456789abcdef" for x in audit[k]) for k in ("checkpoint_sha256","log_sha256","report_sha256","gate_sha256"))
        bc=raw["B"]["config"]
        assert raw["B"]["trace"][0]["dev"]==raw["C"]["trace"][0]["dev"]
        for arm in ("C","D"):
            cc=raw[arm]["config"];assert cc["historical_b_mp_sha256"]==rsha["B"]
            for k in ("data_hashes","validation_digest","params","seed","steps","batch","context","sampler","rng_digest","initialization_digest","objective","lr","selected_weights","excluded_weights","analytic_optimizer_bytes"):
                assert cc[k]==bc[k],(s,arm,k)
        assert raw["C"]["config"]["depth_schedule"]==raw["D"]["config"]["depth_schedule"]
    fields=("R3","R6","R12","S","R4_R3","R12_R3","train_seconds","rss_mib")
    stats={arm:{**{k:agg([rows[str(s)][arm][k] for s in SEEDS]) for k in fields},
              **{k:agg([rows[str(s)][arm]["diagnostics_by_depth"]["3"][k] for s in SEEDS]) for k in DIAGS},
              "byte_accuracy_R3":agg([rows[str(s)][arm]["byte_accuracy_by_depth"]["3"] for s in SEEDS]),
              "R4_ge1_or_nonfinite":sum(not rows[str(s)][arm]["finite_by_depth"]["4"] or not rows[str(s)][arm]["finite_by_depth"]["3"] or (rows[str(s)][arm]["R4_R3"] or 0)>=1 for s in SEEDS),
              "R6_ge1_or_nonfinite":sum(not rows[str(s)][arm]["finite_by_depth"]["6"] or not rows[str(s)][arm]["finite_by_depth"]["3"] or (rows[str(s)][arm]["S"] or 0)>=1 for s in SEEDS),
              "finite_depth_evals":sum(v for s in SEEDS for v in rows[str(s)][arm]["finite_by_depth"].values())} for arm in ARMS}
    cs={"C−B":contrast(rows,"C","B"),"D−B":contrast(rows,"D","B"),"D−C":contrast(rows,"D","C")}
    hs={arm:{"historical_R3":agg([historical[str(s)][arm]["R3"] for s in SEEDS]),
             "historical_S":agg([historical[str(s)][arm]["S"] for s in SEEDS]),
             "MP_minus_Adam_R3":agg([delta(rows[str(s)][arm]["R3"],historical[str(s)][arm]["R3"]) for s in SEEDS]),
             "MP_minus_Adam_S":agg([delta(rows[str(s)][arm]["S"],historical[str(s)][arm]["S"]) for s in SEEDS])} for arm in ("C","D")}
    # A MP2S is only a contextual reference from the previous study, not a new arm.
    aref=[]
    for seed in SEEDS:
        p=a.root/"r19/mp2s/results"/f"s{seed}"/"paper_residual_fixed3.json"
        manifest=dict((l.split()[1],l.split()[0]) for l in (p.parent/"SHA256SUMS.txt").read_text().splitlines() if l.strip())
        d=sha(p);assert d==manifest[p.name]
        r=load_json(p); c=r["config"]; e=r["trace"][-1]["dev"]
        assert c["seed"]==seed and c["name"]==p.stem and c["params"]==251008 and c["validation_digest"]==VAL
        for v in e.values():check_eval(v)
        aref.append({"seed":seed,"report_sha256":d,"R3":e["3"]["bpc"],"S":delta(e["6"]["bpc"],e["3"]["bpc"])})
    reference_a={"role":"historical contextual reference only; not a fresh run or new primary comparison","per_seed":aref,
                 "R3":agg([r["R3"] for r in aref]),"S":agg([r["S"] for r in aref]),"summary_commit":BASE}
    a.out.mkdir(parents=True,exist_ok=True)
    aggregate={"scope":"8 new fits C/D, 4 historical fixed MP B, matched paired 4 seeds; 8 secondary historical AdamW C/D",
      "source_commit":SOURCE,"raw_commit":RAW_COMMIT,"frozen_parent":BASE,"protocol_sha256":PROTOCOL,"seeds":list(SEEDS),
      "per_seed":rows,"summaries":stats,"contrasts":cs,"historical_AdamW":historical,"historical_contrasts_descriptive":hs,"audits":audits,"historical_residual_A_MP_context_only":reference_a}
    (a.out/"aggregate.json").write_text(json.dumps(aggregate,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    (a.out/"checkpoint_audits.json").write_text(json.dumps(audits,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    plots(rows,cs,a.out)
    md=["# R20 — profundidade variável e âncora no MP-2S","","Comparação pareada pré-registrada: 8 treinos novos C/D e 4 controles B históricos, com quatro seeds (913–916). Todas as arquiteturas esféricas têm 251.008 parâmetros, 1.200 atualizações, 614.400 alvos e 3.600 ciclos. C/D usam 400 passos em cada R2/3/4; D adiciona somente âncora latente pós-prelúdio λ=0,1. Dados de prosa Gutenberg, DEV fixo de 15.360 bytes-alvo, sem avaliação final independente. MP-2S reduzido (§8.1/8.2), não reprodução integral do paper. Nenhum treino novo de B, nenhuma variante adicional.","",f"Fonte: [commit {SOURCE[:8]}](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/commit/{SOURCE}); [relatórios finais {RAW_COMMIT[:8]}](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/commit/{RAW_COMMIT}); [protocolo](../../PROTOCOL.md).","",
    "## Resultados primários","","BPC = bits por caractere/byte-alvo; menor é melhor. Média ± DP amostral, mediana e n de seeds finitas. Valores negativos em comparações pareadas favorecem o candidato.","",
    "| Modelo | BPC R3 | Deriva R6−R3 | Deriva R4−R3 | Deriva R12−R3 | R4 ≥1 ou não finito | R6 ≥1 ou não finito |",
    "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        ss=stats[arm];md.append(f'| {LABELS[arm]} | {stat_text(ss,"R3")} | {stat_text(ss,"S")} | {stat_text(ss,"R4_R3")} | {stat_text(ss,"R12_R3")} | {ss["R4_ge1_or_nonfinite"]}/4 | {ss["R6_ge1_or_nonfinite"]}/4 |')
    md+=["","![Curvas R1–R12](01_curvas_profundidade.png)","","![Deriva e guarda R3](02_deriva_e_qualidade.png)","",
      "### Critérios do protocolo v2","","Estabilização versus B: ≥3/4 seeds conjuntamente finitas R3/R4/R6; ≥3/4 pares com deriva menor; mediana de deriva ≤0,1 BPC; penalidade mediana R3 ≤0,1 BPC. Redução isolada **relevante na escala prática pré-registrada, não significância estatística**: ≥3/4 pares favoráveis finitos, redução mediana ≥0,01 BPC, mesma guarda finita e penalidade R3. Aplicada C−B (profundidade) e D−C (âncora). D−B é comparação conjunta, não isolamento.","",
      "| Contraste | ΔS médio ± DP; mediana | ΔR3 médio ± DP; mediana | Pares finitos | Pares favoráveis | Estabilização vs B | Redução isolada |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    verdict=lambda v:"sim" if v is True else "não" if v is False else "—"
    for k,c in cs.items():md.append(f'| {k} | {stat_text(c,"delta_S")} | {stat_text(c,"delta_R3")} | {c["joint_finite"]}/4 | {c["favorable_lower_S"]}/4 | {verdict(c["stabilization_vs_B"])} | {verdict(c["meaningful_isolated_reduction"])} |')
    md+=["","| Seed | S de B | S de C | S de D | C−B ΔS | C−B ΔR3 | D−B ΔS | D−B ΔR3 | D−C ΔS | D−C ΔR3 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i,s in enumerate(SEEDS):
        x=rows[str(s)];c=cs["C−B"]["pairs"][i];d=cs["D−C"]["pairs"][i];db=cs["D−B"]["pairs"][i]
        md.append(f'| {s} | {fmt(x["B"]["S"],6)} | {fmt(x["C"]["S"],6)} | {fmt(x["D"]["S"],6)} | {fmt(c["delta_drift"],6)} | {fmt(c["delta_R3"],6)} | {fmt(db["delta_drift"],6)} | {fmt(db["delta_R3"],6)} | {fmt(d["delta_drift"],6)} | {fmt(d["delta_R3"],6)} |')
    assert cs["C−B"]["stabilization_vs_B"] and cs["D−B"]["stabilization_vs_B"]
    assert cs["C−B"]["meaningful_isolated_reduction"] and not cs["D−C"]["meaningful_isolated_reduction"]
    c=cs["C−B"];d=cs["D−B"];anchor=cs["D−C"]
    quality_D=sum(rows[str(s)]["D"]["R3"]<rows[str(s)]["C"]["R3"] for s in SEEDS)
    md+=["","![Pares isolados](03_pares_isolados.png)","",
      "### Interpretação delimitada pelos critérios","","As duas variantes esféricas de profundidade variável passam as guardas de estabilização versus B: o efeito de variar a profundidade está isolado em C−B e passa o limiar prático pré-registrado. A comparação D−B combina mudança de profundidade e âncora. A âncora isolada D−C melhora a deriva em "
      f'{anchor["favorable_lower_S"]}/4 pares, mas a redução mediana de {fmt(-anchor["delta_S"]["median"],6)} BPC fica abaixo do limiar 0,01; não sustenta uma melhora incremental material de estabilidade. D tem R3 menor que C em {quality_D}/4 seeds (diferença média {fmt(anchor["delta_R3"]["mean"],6)} BPC) e menor R12 médio ({fmt(stats["D"]["R12"]["mean"],6)} contra {fmt(stats["C"]["R12"]["mean"],6)} de C; B {fmt(stats["B"]["R12"]["mean"],6)}); é uma escolha prática **entre os braços esféricos aqui testados**, não uma vitória arquitetural geral.',
      f'B MP apresentou degradação em R6, mas o limiar de colapso R4 do artigo foi atingido em {stats["B"]["R4_ge1_or_nonfinite"]}/4 seeds. Portanto, a melhora de robustez em R6 não demonstra cura daquele colapso específico.',
      f'Contexto histórico, sem treino novo: A (Transformer residual + MP-2S) tinha R3 médio {fmt(reference_a["R3"]["mean"],6)} BPC e deriva R6−R3 média {fmt(reference_a["S"]["mean"],6)} BPC ([R19 MP-2S anterior](../../../mp2s/results/summary/README.md)). O R3 de A permanece mais baixo em média; não se pode declarar superioridade geral da família esférica a partir deste teste.',"",

      "## Custo e diagnósticos secundários","","| Modelo | Tempo em CPU (s decorridos) | RSS MiB | Acerto byte R3 (fração) | Rank R3 | Maior autovalor (fração) | Ângulo R3 (rad) | R1–12 finitas |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        ss=stats[arm];md.append(f'| {LABELS[arm]} | {stat_text(ss,"train_seconds")} | {stat_text(ss,"rss_mib")} | {stat_text(ss,"byte_accuracy_R3")} | {stat_text(ss,"participation_rank")} | {stat_text(ss,"top_eigen_fraction")} | {stat_text(ss,"mean_angular_step_rad")} | {ss["finite_depth_evals"]}/48 |')
    md+=["","![Custo e estado](04_custo_e_estado.png)","","Pico RSS é memória do processo CPU, não VRAM. Tempo decorrido em ambiente CPU inclui avaliações/checkpoints; valores descritivos, não teste de throughput GPU. Categorias FP32 analíticas por modelo: pesos 1.004.032 B, gradientes 1.004.032 B, covariância+roots 4.411.264 B, momentum 911.040 B, momentos AdamW excluídos 185.984 B, captura Gram 2.205.632 B; não são pico real e excluem outros buffers/runtime. Diagnósticos de covariância são por batch e relativos, sem escala absoluta/diagnóstico de significado do estado; estabilidade não prova pensamento latente.","",
      "## C/D AdamW históricos (descritivo)","","| Modelo | R3 AdamW | S AdamW | ΔR3 MP−AdamW | ΔS MP−AdamW |","|---|---:|---:|---:|---:|"]
    for arm in ("C","D"):
        h=hs[arm];md.append(f'| {LABELS[arm]} | {stat_text(h,"historical_R3")} | {stat_text(h,"historical_S")} | {stat_text(h,"MP_minus_Adam_R3")} | {stat_text(h,"MP_minus_Adam_S")} |')
    md+=["","## Reprodutibilidade e limites","","[Dados agregados por seed, métrica e profundidade](aggregate.json); [auditoria dos oito checkpoints](checkpoint_audits.json); [gerador](aggregate_r20.py). Manifestos dos relatórios conferidos antes de agregar; todos os 96 pontos DEV novos foram independentemente reavaliados a partir dos checkpoints. O orçamento de treino é pareado, mas quatro seeds sobre o mesmo DEV não são avaliações independentes de domínio. O critério de colapso R4≥1 BPC do paper não ocorreu no B MP histórico; a degradação posterior R6≥1 é outra observação. Não há prova de custo GPU, resultado de coding, generalização, colapso semântico ou de uma arquitetura equivalente a 4B. Não há testes de hipótese estatísticos ou imputação.",""]
    if a.blind_verdict:
        b=a.blind_verdict.read_text(); (a.out/"BLIND_VERDICT.md").write_text(b);md+=["[Parecer independente cego](BLIND_VERDICT.md).",""]
    (a.out/"README.md").write_text("\n".join(md)+"\n")
if __name__=="__main__":main()
