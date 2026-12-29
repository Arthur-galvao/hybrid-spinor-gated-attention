"""R3 scale diagnostic: one seed, same raw sample digest, no optimality claims."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def main():
 p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('scales',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows=[json.load(f.open()) for f in [a.baseline,*a.scales]]
 rows.sort(key=lambda d:d['config']['target'])
 ref=rows[0];c=ref['config']
 for d in rows:
  cfg=d['config']
  if d['sample_digest']!=ref['sample_digest'] or d['counts']!=ref['counts'] or any(cfg[k]!=c[k] for k in ('name','seed','objective','steps','context','batch','schedule','data_hashes','source_hashes')):
   raise ValueError('not matched scale diagnostic')
 points=[d['trace'][-1] for d in rows]
 labels=[f"{d['config']['target']/1000000:g}M" if d['config']['target']>=1000000 else f"{d['config']['target']//1000}k" for d in rows]
 vals=[('Código real', [x['code_dev_nll'] for x in points],'NLL por posição (↓)',False),
       ('Decisão de ferramenta', [x['dev']['overall']['unrestricted_correct_rate'] for x in points],'Ação correta (↑)',True),
       ('Conclusão exata', [x['dev']['overall']['exact_completion_rate'] for x in points],'Comando completo (↑)',True),
       ('Valor do argumento', [x['dev']['overall']['value_correct_rate'] for x in points],'Quando aplicável (↑)',True)]
 fig,axs=plt.subplots(2,2,figsize=(14,8),dpi=120)
 colors=['#64748b','#007e83','#0f766e'][:len(rows)]
 for ax,(title,v,caption,percent) in zip(axs.flat,vals):
  x=np.arange(len(rows));ax.bar(x,v,color=colors,width=.58,zorder=2)
  ax.set_title(title,loc='left',fontsize=15,fontweight='bold');ax.set_xticks(x,labels);ax.set_ylabel(caption)
  for j,z in enumerate(v):
   lab=f'{100*z:.1f}%' if percent else f'{z:.3f}'
   ax.annotate(lab,(j,z),xytext=(0,6),textcoords='offset points',ha='center',fontsize=12,fontweight='bold')
  if percent:ax.set_ylim(0,1.1);ax.yaxis.set_major_formatter(PercentFormatter(1))
  else:ax.set_ylim(0,max(v)*1.15)
  ax.grid(axis='y',color='#e2e8f0');ax.set_axisbelow(True)
  for sp in ('top','right'):ax.spines[sp].set_visible(False)
 fig.suptitle('Hybrid Spinor · R3 | Escala do Transformer',fontsize=22,fontweight='bold',x=.045,ha='left',y=.98)
 fig.text(.045,.925,'600 passos por tamanho · mesma seed 401 e 614.400 posições processadas · proxy de histórico causal',fontsize=11,color='#475569')
 fig.text(.045,.025,'Uma seed; 800 ações e 24 conclusões decodificadas por tamanho (6 valores aplicáveis). Mesmo dataset, não mesmo FLOPs. Não demonstra capacidade SWE.',fontsize=9,color='#475569')
 fig.subplots_adjust(left=.10,right=.96,top=.85,bottom=.105,wspace=.35,hspace=.50);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out);plt.close(fig)
if __name__=='__main__':main()
