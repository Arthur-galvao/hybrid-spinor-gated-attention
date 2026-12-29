"""Descriptive context-length diagnostic from paired aggregate-only report."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser(); p.add_argument("--aggregate",type=Path,default=Path(__file__).with_name("matched_context_aggregate.json")); p.add_argument("--output",type=Path,default=Path(__file__).with_name("matched_context.png"));a=p.parse_args()
d=json.loads(a.aggregate.read_text()); v=[d["contexts"][t] for t in ("256","512")]
macro=[100*z["dev"]["macro_action_accuracy"] for z in v]; raw=[100*z["dev"]["accuracy"] for z in v]; hist=[100*z["dev_coverage"]["recognized_previous_assistant_fraction"] for z in v]
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
fig,axs=plt.subplots(1,2,figsize=(11,5.7),constrained_layout=True)
x=np.arange(2); w=.32
for vals,off,label,color in [(macro,-w/2,"Macro recall","#087b8b"),(raw,w/2,"Acurácia global","#53728b")]:
 b=axs[0].bar(x+off,vals,w,label=label,color=color);axs[0].bar_label(b,fmt="%.1f%%",padding=4)
axs[0].axhline(100*457/837,linestyle="--",color="#8b5364",label="Maioria (global 54,6%)")
axs[0].axhline(20,linestyle=":",color="#087b8b",label="Maioria (macro 20%)")
axs[0].set_ylim(0,65);axs[0].set_title("Classificador TF-IDF balanceado");axs[0].set_xticks(x,["T256","T512"]);axs[0].set_ylabel("Percentual");axs[0].legend(fontsize=9);axs[0].grid(axis="y",alpha=.2)
b=axs[1].bar(x,hist,.52,color="#087b8b");axs[1].bar_label(b,fmt="%.1f%%",padding=4);axs[1].set_ylim(0,60);axs[1].set_xticks(x,["T256","T512"]);axs[1].set_title("Comando anterior reconhecível");axs[1].set_ylabel("% dos 837 prompts DEV");axs[1].grid(axis="y",alpha=.2)
fig.suptitle("R7 • Contexto: mesmos 3348 registros de treino e 837 de validação\nDiagnóstico barato, não é treinamento de LLM nem execução de tarefas",fontsize=14)
fig.savefig(a.output,dpi=180);plt.close(fig)
