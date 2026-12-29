"""Matched raw-byte, four-arm tokenizer diagnostic from aggregate results."""
import argparse,json
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def main():
 p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 d=json.load(a.report.open());run=d['runs'][0];arms=run['arms']
 if len(arms)!=4 or len({x['sample_digest'] for x in arms})!=1:raise ValueError('unmatched arms')
 labs=[f"{'Byte' if x['vocab']==260 else 'BPE'}{x['vocab']}\n{'tied' if x['name'].endswith('_tied') else 'untied'}" for x in arms]
 cols=['#64748b','#94a3b8','#007e83','#5eead4']
 code=[x['code_dev']['loss']['payload']['bits_per_original_payload_byte'] for x in arms]
 work=[x['workflow_dev']['loss']['payload']['bits_per_original_payload_byte'] for x in arms]
 allocated=[sum(v['allocated_positions'] for v in x['train_counts'].values()) for x in arms]
 actual=[sum(v['actual_positions'] for v in x['train_counts'].values()) for x in arms]
 fig,axs=plt.subplots(1,3,figsize=(14,5.5),dpi=130)
 for ax,values,title,ylab,fmt in [(axs[0],code,'Código real: BPC','Bits por byte original (↓)','.3f'),(axs[1],work,'Workflow: BPC','Bits por byte original (↓)','.3f'),(axs[2],actual,'Posições reais de treino','Posições sem padding (↓)',',.0f')]:
  x=np.arange(4);ax.bar(x,values,color=cols,width=.64,zorder=2);ax.set_xticks(x,labs);ax.set_title(title,fontweight='bold',loc='left',fontsize=14);ax.set_ylabel(ylab);ax.set_ylim(0,max(values)*1.2);ax.grid(axis='y',color='#e2e8f0');ax.set_axisbelow(True)
  for i,v in enumerate(values):ax.annotate(format(v,fmt),(i,v),xytext=(0,6),textcoords='offset points',ha='center',fontsize=10,fontweight='bold')
  for sp in ['top','right']:ax.spines[sp].set_visible(False)
 fig.suptitle('Hybrid Spinor · Tokenização | Menos posições não significa mais capacidade',x=.04,ha='left',fontsize=20,fontweight='bold',y=.98)
 fig.text(.04,.90,'4 braços, ~250k parâmetros, mesma seed501, 300 passos e mesmos bytes originais',fontsize=11,color='#475569')
 fig.text(.04,.035,'Ação ~25% e conclusão exata 0/24 em todos os braços. Uma seed; comparação de bytes, não FLOPs iguais ou velocidade medida.',fontsize=9,color='#475569')
 fig.subplots_adjust(top=.82,bottom=.20,left=.07,right=.98,wspace=.43);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out);plt.close(fig)
if __name__=='__main__':main()
