"""Aggregate-only chart; no original prompt or trajectory files loaded."""
import json,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main(src,out):
    s=json.loads(Path(src).read_text());arms=[s["arms"][k] for k in ("native256","native512","packed256")]
    labels=["T256 nativo","T512 nativo","T256 compactado"];colors=["#60758b","#97a5b8","#147D74"]
    x=np.arange(3);fig=plt.figure(figsize=(12,8),facecolor="white",layout="constrained")
    gs=fig.add_gridspec(2,2,height_ratios=[1.15,1]);ax=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
    macro=[100*a["dev"]["macro_action_accuracy"] for a in arms];raw=[100*a["dev"]["accuracy"] for a in arms]
    # Put metric groups side by side; each arm colored consistently across panels.
    for i,(label,color) in enumerate(zip(labels,colors)):
        xx=np.array([0,1])+(i-1)*.23
        v=[macro[i],raw[i]]
        bars=ax.bar(xx,v,width=.21,color=color,label=label,edgecolor="white")
        for bar,val in zip(bars,v):ax.text(bar.get_x()+bar.get_width()/2,val+1.0,f"{val:.1f}%",ha="center",fontsize=11,fontweight="bold")
    ax.hlines(54.60,.65,1.35,color="#A34D31",linestyle="--",linewidth=1.4)
    ax.text(1.36,54.60,"Maioria: 54,6%",va="center",fontsize=9,color="#A34D31")
    ax.set_ylim(0,63);ax.set_xlim(-.48,1.72);ax.set_xticks([0,1],["Recall macro (5 ações)","Acurácia bruta"]);ax.set_ylabel("Percentual (%)")
    ax.set_title("O mesmo classificador, nos mesmos 837 exemplos DEV",loc="left",fontsize=13,fontweight="bold")
    ax.legend(ncols=3,loc="upper left",frameon=False,fontsize=10);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    length=[a["dev_coverage"]["prompt_bytes_mean"] for a in arms]
    bars=b.bar(x,length,color=colors,width=.65)
    for bar,val in zip(bars,length):b.text(bar.get_x()+bar.get_width()/2,val+8,f"{val:.1f}",ha="center",fontsize=11,fontweight="bold")
    b.set_xticks(x,["T256","T512","T256\ncompactado"]);b.set_ylabel("Bytes visíveis médios");b.set_ylim(0,490)
    b.set_title("Menos texto visível",loc="left",fontsize=13,fontweight="bold");b.grid(axis="y",alpha=.15);b.set_axisbelow(True)
    cov=[100*a["dev_coverage"]["recognized_previous_A_count"]/a["dev_coverage"]["n"] for a in arms]
    bars=c.bar(x,cov,color=colors,width=.65)
    for bar,val in zip(bars,cov):c.text(bar.get_x()+bar.get_width()/2,val+1.5,f"{val:.1f}%",ha="center",fontsize=11,fontweight="bold")
    c.set_xticks(x,["T256","T512","T256\ncompactado"]);c.set_ylabel("Comando anterior visível (%)");c.set_ylim(0,60)
    c.set_title("Preservação da estrutura anterior",loc="left",fontsize=13,fontweight="bold");c.grid(axis="y",alpha=.15);c.set_axisbelow(True)
    for q in (ax,b,c):
        q.spines["top"].set_visible(False);q.spines["right"].set_visible(False)
    fig.suptitle("Compactação do contexto visível • R7\nTF-IDF balanceado · DEV · sem treino neural ou teste final",fontsize=15,fontweight="bold",ha="left",x=0.02)
    fig.savefig(out,dpi=180,bbox_inches="tight",facecolor="white")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--aggregate",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.aggregate,a.out)
