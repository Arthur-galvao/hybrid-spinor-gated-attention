"""Generate aggregate-only short/long real trajectory comparison chart."""
import json,argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/"observations"
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=ROOT/"real1200"/"real-transfer.png");a=p.parse_args()
    shortroot=ROOT/"real";longroot=ROOT/"real1200"
    short=json.loads((shortroot/"vanilla_argument_diagnostic.json").read_text())
    names=["transformer","transformer_pointer_copy","transformer_pointer_scrambled"]
    sr=[short]+[json.loads((shortroot/f"{n}-s301.json").read_text())["trace"][-1] for n in ("copy","scrambled")]
    long=json.loads((longroot/"matched_summary.json").read_text())["results"]
    lr=[long[n] for n in names]
    labels=["Vanilla","Cópia","Embaralhado"];x=np.arange(3);w=.34
    fig,axs=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for ax,key,title,scale in [(axs[0,0],"completion_nll","CE da conclusão (menor = melhor)",1),(axs[0,1],"argument_nll","CE dos bytes dos argumentos (menor = melhor)",1),(axs[1,0],"macro_choice_accuracy","Acurácia macro de ações (%)",100)]:
        b=ax.bar(x-w/2,[r["dev"][key]*scale for r in sr],w,label="300 passos",color="#8db8d8")
        c=ax.bar(x+w/2,[r["dev"][key]*scale for r in lr],w,label="1.200 passos",color="#17639e")
        ax.bar_label(b,fmt="%.2f",padding=2);ax.bar_label(c,fmt="%.2f",padding=2)
        if key=="macro_choice_accuracy":
            ax.set_ylim(0,26);ax.axhline(20,ls="--",color="grey",label="Maioria (macro20%)")
        else:ax.margins(y=.2)
        ax.set_xticks(x,labels);ax.set_title(title);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    ax=axs[1,1]
    b=ax.bar(x-w/2,[100*r["dev"]["argument_top1_correct"]/r["dev"]["argument_tokens"] for r in sr],w,label="300 passos",color="#8db8d8")
    c=ax.bar(x+w/2,[100*r["dev"]["argument_top1_correct"]/r["dev"]["argument_tokens"] for r in lr],w,label="1.200 passos",color="#17639e")
    ax.bar_label(b,fmt="%.1f%%",padding=2);ax.bar_label(c,fmt="%.1f%%",padding=2);ax.set_ylim(0,80);ax.set_xticks(x,labels);ax.set_title("Acerto top-1 de bytes dos argumentos (%)");ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.suptitle("R5 • Transferência real compacta, ~250k parâmetros\nPredição teacher-forced; não é execução ou benchmark SWE",fontsize=14)
    fig.savefig(a.output,dpi=180);plt.close(fig)
if __name__=="__main__":main()
