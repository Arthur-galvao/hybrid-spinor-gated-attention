"""Actual matched-data pointer vs vanilla across size ladder, seed401."""
import argparse,json
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 root=a.root
 vanilla=[root/'r3/observations/step600/transformer-s401.json',root/'r3/observations/scale/transformer-500k-s401.json',root/'r3/observations/scale/transformer-1m-s401.json']
 pointer=[root/'r5/observations/copy-s401.json',root/'r5/observations/scale/copy-500k-s401.json',root/'r5/observations/scale/copy-1m-s401.json']
 arms=[[json.load(f.open()) for f in fs] for fs in (vanilla,pointer)]
 ref=arms[0][0]
 assert all(d['sample_digest']==ref['sample_digest'] and d['counts']==ref['counts'] for arm in arms for d in arm)
 fig,axs=plt.subplots(2,2,figsize=(14,8),dpi=120)
 metrics=[('Comandos exatos','De 24 comandos',lambda d:d['dev']['overall']['exact_completion'],lambda x:f'{x}/24',26),
          ('Ação correta','% ação irrestrita',lambda d:d['dev']['overall']['unrestricted_correct_rate']*100,lambda x:f'{x:.1f}%',110),
          ('Loss da conclusão','NLL (↓)',lambda d:d['dev']['overall']['completion_nll'],lambda x:f'{x:.3f}',None),
          ('Loss de código','NLL (↓)',lambda d:d['code_dev_nll'],lambda x:f'{x:.3f}',None)]
 for ax,(title,y,k,fmt,m) in zip(axs.flat,metrics):
  for j,(name,col,off) in enumerate([('Transformer','#64748b',-.18),('Pointer-copy','#007e83',.18)]):
   vals=[k(d['trace'][-1]) for d in arms[j]];xx=np.arange(3)+off
   ax.bar(xx,vals,width=.32,color=col,label=name,zorder=2)
   for x,v in zip(xx,vals):ax.annotate(fmt(v),(x,v),xytext=(0,5),textcoords='offset points',fontsize=10,fontweight='bold',ha='center')
  ax.set_xticks(range(3),['250k','500k','1M']);ax.set_ylabel(y);ax.set_title(title,loc='left',fontsize=15,fontweight='bold')
  if m:ax.set_ylim(0,m)
  else:ax.set_ylim(0,max(k(d['trace'][-1]) for arm in arms for d in arm)*1.18)
  ax.grid(axis='y',color='#e2e8f0');ax.set_axisbelow(True)
  for sp in ['top','right']:ax.spines[sp].set_visible(False)
 fig.suptitle('Hybrid Spinor · R5 | A cópia preserva o ganho em escala maior',fontsize=21,fontweight='bold',x=.04,ha='left',y=.98)
 fig.text(.04,.925,'600 passos para cada tamanho e braço · seed401 · 614.400 posições processadas · dados idênticos',fontsize=11,color='#475569')
 handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.5,.065),frameon=False)
 fig.text(.04,.025,'Um seed e 24 comandos DEV, não SWE. Parâmetros semelhantes; não FLOPs iguais. Pointer de 250k/500k/1M faz 19/24; exatidão não cresce com escala.',fontsize=9,color='#475569')
 fig.subplots_adjust(left=.08,right=.96,top=.85,bottom=.17,wspace=.37,hspace=.48);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out);plt.close(fig)
if __name__=='__main__':main()
