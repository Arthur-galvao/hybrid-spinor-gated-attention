"""Seed401 2×2 backbone × copy identity exploratory contrast."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('reports',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 rows=[]
 for name,base in [('Transformer',a.reports),('Spinor base',a.reports/'spinor')]:
  row=[json.load((base/f'{m}-s401.json').open()) for m in ('scrambled','copy')]
  assert row[0]['sample_digest']==row[1]['sample_digest']
  rows.append(row)
 assert rows[0][0]['sample_digest']==rows[1][0]['sample_digest']
 fig,axs=plt.subplots(1,3,figsize=(13,5.3),dpi=130)
 def draw(ax,key,title,y,formatter,maxv=None):
  for i,(mode,off,col) in enumerate([('Embaralhada',-.18,'#64748b'),('Cópia causal',.18,'#007e83')]):
   vals=[key(r[i]['trace'][-1]) for r in rows];xs=np.arange(2)+off
   ax.bar(xs,vals,width=.32,color=col,label=mode,zorder=2)
   for x,v in zip(xs,vals):ax.annotate(formatter(v),(x,v),xytext=(0,6),textcoords='offset points',ha='center',fontsize=11,fontweight='bold')
  ax.set_title(title,fontweight='bold',fontsize=14,loc='left');ax.set_ylabel(y);ax.set_xticks(range(2),['Transformer','Spinor base']);ax.grid(axis='y',color='#e2e8f0');ax.set_axisbelow(True)
  if maxv:ax.set_ylim(0,maxv)
  else:ax.set_ylim(0,max(key(r[i]['trace'][-1]) for r in rows for i in range(2))*1.17)
  for sp in ('top','right'):ax.spines[sp].set_visible(False)
 draw(axs[0],lambda d:d['dev']['overall']['exact_completion'],'Comandos exatos','De 24 comandos',lambda v:f'{v}/24',26)
 draw(axs[1],lambda d:d['dev']['overall']['path_correct'],'Caminhos corretos','De 24 comandos',lambda v:f'{v}/24',26)
 draw(axs[2],lambda d:d['code_dev_nll'],'Loss em código real','NLL por posição (↓)',lambda v:f'{v:.3f}')
 fig.suptitle('Hybrid Spinor · R5 | O ganho de cópia também aparece no Spinor',fontsize=20,fontweight='bold',x=.04,y=.98,ha='left')
 fig.text(.04,.90,'Seed401, ~250k parâmetros, 600 passos, mesmo digest de amostragem',fontsize=11,color='#475569')
 handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.5,.08),frameon=False)
 fig.text(.04,.02,'Uma seed, 24 comandos DEV. Controle embaralhado pareado dentro de cada arquitetura; não demonstra superioridade da geometria ou SWE.',fontsize=9,color='#475569')
 fig.subplots_adjust(left=.07,right=.98,top=.82,bottom=.23,wspace=.40);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out);plt.close(fig)
if __name__=='__main__':main()
