"""Readable R1 results plot; seed runs are shown as individual dots."""
import argparse,json,os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def plot(input_path,output_path):
    d=json.loads(input_path.read_text())["results"]
    names=list(d); x=np.arange(len(names))
    fig,axs=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    metrics=[("code_nll","Código: NLL (menor = melhor)",1.),("agent_nll","Agente sintético: NLL (menor = melhor)",1.),("choice_accuracy","Escolha entre 4 ações (%, maior = melhor)",100.),("unrestricted_action_accuracy","Primeiro byte livre correto (%, maior = melhor)",100.)]
    for ax,(key,title,scale) in zip(axs.flat,metrics):
        for i,name in enumerate(names):
            vals=np.array(d[name][key])*scale
            ax.scatter(np.full(len(vals),i)+np.linspace(-.12,.12,len(vals)) if len(vals)>1 else [i],vals,color="#0d7299",s=55,zorder=3,label="Semente" if i==0 else None)
            ax.plot([i-.24,i+.24],[np.median(vals)]*2,lw=3,color="#d55e00",label="Mediana" if i==0 else None)
        if key=="choice_accuracy": ax.axhline(25,color="grey",ls="--",label="Acaso (4 classes balanceadas)")
        ax.set_title(title); ax.set_xticks(x,[n.replace("spinor_","") for n in names],rotation=25,ha="right"); ax.grid(axis="y",alpha=.25); ax.legend(fontsize="small")
    fig.suptitle("R1 • Piloto CPU de 250k parâmetros; 102 400 posições por execução\nByte LM e ação sintética; não é benchmark SWE",fontsize=15)
    fig.savefig(output_path,dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    for ax,key,title in [(axs[0],"median_tokens_s","Treino CPU: posições/s (mediana)"),(axs[1],"median_peak_process_rss_mib","RSS pico do processo (MiB; inclui PyTorch)")]:
        bars=ax.bar(x,[d[n][key] for n in names],color=["#2474a5" if n=="transformer" else "#00a887" for n in names]); ax.bar_label(bars,fmt="%.0f",padding=2); ax.set_xticks(x,[n.replace("spinor_","") for n in names],rotation=25,ha="right"); ax.set_title(title); ax.grid(axis="y",alpha=.25); ax.margins(y=.15)
    fig.suptitle("R1 • Desempenho real de CPU; não é inferência/cache ou VRAM GPU",fontsize=14)
    fig.savefig(output_path.with_name(output_path.stem+"-perf"+output_path.suffix),dpi=180)
    plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("summary",type=Path); p.add_argument("output",type=Path); a=p.parse_args(); plot(a.summary,a.output)
