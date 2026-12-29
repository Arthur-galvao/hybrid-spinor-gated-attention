"""Matched pointer identity control, descriptive same-dev paired seeds."""
import argparse,json
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def main():
 p=argparse.ArgumentParser();p.add_argument('reports',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 ds={}
 for seed,base in [(401,a.reports),(402,a.reports/'seed402')]:
  for mode in ('copy','scrambled'):
   d=json.load((base/f'{mode}-s{seed}.json').open());ds[(seed,mode)]=d['trace'][-1]['dev']['overall']
 # Greedy subsets repeated across seeds; arithmetic is descriptive only.
 metrics=[('Comando exato','exact_completion_rate'),('Caminho correto','path_correct_rate'),('Valor correto','value_correct_rate'),('Ação sem restrição','unrestricted_correct_rate')]
 modes=('scrambled','copy');labs=('Cópia embaralhada','Cópia causal');cols=('#64748b','#007e83')
 fig,axs=plt.subplots(2,2,figsize=(13,8),dpi=130)
 for ax,(title,key) in zip(axs.flat,metrics):
  for y,(mode,col) in enumerate(zip(modes,cols)):
   v=np.array([ds[(s,mode)][key] for s in (401,402)]);mean=v.mean();ax.barh(y,mean,color=col,height=.55,zorder=2)
   ax.errorbar(mean,y,xerr=[[mean-v.min()],[v.max()-mean]],fmt='none',ecolor='#334155',capsize=3,zorder=3);ax.scatter(v,[y]*2,s=25,color='white',edgecolor='#334155',zorder=4)
   ax.annotate(f'{mean*100:.1f}%',(v.max(),y),xytext=(5,-8),textcoords='offset points',fontsize=10,fontweight='bold')
  ax.set_yticks([0,1],labs);ax.invert_yaxis();ax.set_xlim(0,1.08);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_title(title,fontsize=15,loc='left',fontweight='bold');ax.grid(axis='x',color='#e2e8f0');ax.set_axisbelow(True)
  for sp in ('top','right','left'):ax.spines[sp].set_visible(False)
  ax.tick_params(axis='y',length=0)
 fig.suptitle('Hybrid Spinor · R5 | A cópia causal reduz o gargalo de argumentos',fontsize=20,fontweight='bold',x=.04,ha='left',y=.98)
 fig.text(.04,.925,'Mesmo orçamento de 249.122 parâmetros · 600 passos · controles pareados · seeds 401 e 402',fontsize=11,color='#475569')
 fig.text(.04,.025,'Trata-se dos mesmos 24 comandos DEV por seed (6 valores aplicáveis), não 48 tarefas independentes. Proxy sintético, mecanismo conhecido. Médias e min–max.',fontsize=9,color='#475569')
 fig.subplots_adjust(left=.19,right=.97,top=.85,bottom=.10,wspace=.42,hspace=.45);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out);plt.close(fig)
if __name__=='__main__':main()
