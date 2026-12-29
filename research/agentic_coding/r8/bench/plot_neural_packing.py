import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser();p.add_argument("summary",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
d=json.loads(a.summary.read_text())["contexts"];names=["native256","native512","packed256"];labels=["T256","T512","Compactado"];x=np.arange(3)
fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
ax=axs[0];w=.35
b=ax.bar(x-w/2,[100*d[n]["terminal"]["dev"]["macro_action_accuracy"] for n in names],w,label="Macro",color="#17639e")
c=ax.bar(x+w/2,[100*d[n]["terminal"]["dev"]["accuracy"] for n in names],w,label="Bruta",color="#00a887")
ax.bar_label(b,fmt="%.1f%%",padding=2);ax.bar_label(c,fmt="%.1f%%",padding=2);ax.axhline(20,ls="--",c="grey");ax.set_xticks(x,labels);ax.set_ylim(0,56);ax.set_title("Ação restrita (%)");ax.legend();ax.grid(axis="y",alpha=.2)
ax=axs[1];b=ax.bar(x,[d[n]["counts"]["processed_positions"] for n in names],color=["#8db8d8","#17639e","#00a887"]);ax.bar_label(b,fmt="%.0f",padding=2);ax.set_xticks(x,labels);ax.set_title("Posições processadas (treino)");ax.margins(y=.18);ax.grid(axis="y",alpha=.2)
fig.suptitle("R8 • Compactar contexto preservou qualidade com orçamento T256\nDiagnóstico de ações; não é execução de código",fontsize=13);fig.savefig(a.out,dpi=180)
