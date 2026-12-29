"""Aggregate-only matched context diagnostic chart."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--summary",type=Path,default=ROOT/"results-context-action-s701"/"matched_summary.json");p.add_argument("--out",type=Path,default=ROOT/"results-context-action-s701"/"context-action.png");a=p.parse_args()
 d=json.loads(a.summary.read_text())["contexts"];contexts=["256","512"];x=np.arange(2);w=.34
 fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
 ax=axs[0]
 b=ax.bar(x-w/2,[100*d[c]["terminal"]["macro_action_accuracy"] for c in contexts],w,label="Neural (macro)",color="#17639e")
 q=ax.bar(x+w/2,[100*d[c]["classical_reference"]["macro"] for c in contexts],w,label="TF-IDF (macro)",color="#00a887")
 ax.bar_label(b,fmt="%.1f%%",padding=2);ax.bar_label(q,fmt="%.1f%%",padding=2)
 ax.axhline(20,ls="--",color="grey",label="Maioria (macro20%)")
 ax.set_xticks(x,["T256","T512"]);ax.set_ylim(0,58);ax.set_title("Ação restrita: acurácia macro (%)");ax.grid(axis="y",alpha=.2);ax.legend(fontsize=8)
 ax=axs[1];labels=["R","W","T","S","O"];x=np.arange(5)
 b=ax.bar(x-w/2,[100*d["256"]["terminal"]["by_class"][c]["recall"] for c in labels],w,label="T256",color="#8db8d8")
 q=ax.bar(x+w/2,[100*d["512"]["terminal"]["by_class"][c]["recall"] for c in labels],w,label="T512",color="#17639e")
 ax.bar_label(b,fmt="%.0f",padding=2,fontsize=8);ax.bar_label(q,fmt="%.0f",padding=2,fontsize=8)
 ax.set_xticks(x,labels);ax.set_ylim(0,100);ax.set_title("Neural: recall por classe (%)");ax.grid(axis="y",alpha=.2);ax.legend(fontsize=8)
 fig.suptitle("R7 • Contexto visível maior, mesmos exemplos e parâmetros\nAção restrita; T512 processou 2,32× mais posições",fontsize=13)
 fig.savefig(a.out,dpi=180);plt.close(fig)
