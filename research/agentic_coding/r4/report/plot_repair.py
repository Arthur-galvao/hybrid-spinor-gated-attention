"""Plot aggregate closed-loop DEV outcomes on exactly the same 24 tasks."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def main():
 p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 d=json.load(a.report.open());m=d['dev']['model']['all'];base=d['dev']['baseline_same_cases'];N=d['dev']['tasks']
 keys=('uniform_random','random_repair','public_rule','privileged_oracle')
 assert all(base[k]['all']['tasks']==N for k in keys) and m['tasks']==N
 labs=['Aleatório','Transformer ~250k','Reparo aleatório','Regra pública','Oráculo privilegiado']
 vals=[base['uniform_random']['all']['hidden_pass_rate_at_submit'],m['hidden_pass_rate_at_submit'],base['random_repair']['all']['hidden_pass_rate_at_submit'],base['public_rule']['all']['hidden_pass_rate_at_submit'],base['privileged_oracle']['all']['hidden_pass_rate_at_submit']]
 colors=['#94a3b8','#b45309','#64748b','#007e83','#334155']
 fig,ax=plt.subplots(figsize=(12,6.5),dpi=150);ax.barh(range(5),vals,color=colors,height=.63,zorder=2)
 ax.invert_yaxis();ax.set_xlim(0,1.06);ax.set_yticks(range(5),labs);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='x',color='#e2e8f0',zorder=1);ax.set_axisbelow(True)
 for i,v in enumerate(vals):
  label=f'{round(v*N)}/{N} ({v*100:.1f}%)';ax.annotate(label,(v,i),xytext=(-8,0) if v>.86 else (8,0),textcoords='offset points',va='center',ha='right' if v>.86 else 'left',color='white' if v>.86 else '#0f172a',fontweight='bold',fontsize=12)
 ax.set_xlabel('Tarefas com todos os testes ocultos aprovados após submissão (↑)',fontsize=12)
 for sp in ('top','right','left'):ax.spines[sp].set_visible(False)
 ax.tick_params(axis='y',length=0)
 fig.suptitle('Hybrid Spinor · R4 | O modelo ainda não repara de forma confiável',fontsize=19,fontweight='bold',x=.04,y=.96,ha='left')
 fig.text(.04,.89,'Mesmo conjunto de 24 tarefas sintéticas de desenvolvimento e mesmos limites de ação',fontsize=12,color='#475569')
 fig.text(.04,.03,'Ambiente fechado, DSL finita; 600 passos de treino; 249.681 parâmetros. Não é SWE benchmark nem execução de código arbitrário.',fontsize=9,color='#475569')
 fig.subplots_adjust(left=.23,right=.96,top=.81,bottom=.15);a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out);plt.close(fig)
if __name__=='__main__': main()
