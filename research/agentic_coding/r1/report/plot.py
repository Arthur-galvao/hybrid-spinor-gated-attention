"""Plot preregistered R1 aggregate results; timing is descriptive CPU-only."""
from pathlib import Path
import json, math, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parents[1]
results=Path(sys.argv[1]) if len(sys.argv)>1 else root/'bench/results'
output=Path(sys.argv[2]) if len(sys.argv)>2 else root/'report'
output.mkdir(exist_ok=True,parents=True)
rows=[json.loads(p.read_text()) for p in sorted(results.glob('*/report.json'))]
if not rows: raise SystemExit('no finished results')
by={}
for row in rows:
 c=row['config']; by.setdefault(c['name'],[]).append(row)
order=['transformer','spinor','spinor_gated','spinor_local','spinor_hybrid','spinor_selective','spinor_loopfilm']; names=[x for x in order if x in by]
labels={'transformer':'Loop Transformer','spinor':'Spinor base','spinor_gated':'Spinor gated','spinor_local':'Gated + local','spinor_hybrid':'Gated + GQA','spinor_selective':'Selective EMA','spinor_loopfilm':'Loop FiLM'}
colors=['#334155' if k=='transformer' else '#007e83' if k=='spinor_gated' else '#64748b' for k in names]

def vals(name,metric):
 out=[]
 for r in by[name]:
  if metric=='bpc': out.append(r['trace'][-1]['code_val_nll']/math.log(2))
  elif metric=='agent_bpc': out.append(r['trace'][-1]['agent_val_nll']/math.log(2))
  elif metric=='action': out.append(r['agent_eval']['constrained_action_correct']/r['agent_eval']['n'])
  elif metric=='unrestricted': out.append(r['agent_eval']['unrestricted_first_byte_correct']/r['agent_eval']['n'])
  elif metric=='exact': out.append(r['agent_eval']['completion_exact']/r['agent_eval']['decoded'])
  elif metric=='throughput': out.append(r['steady_median_tokens_s'])
  elif metric=='rss': out.append(r['peak_process_rss_mib'])
 return np.asarray(out)

def bar(ax, metric, title, xlabel, percent=False, fmt=None):
 y=np.arange(len(names)); arrays=[vals(n,metric) for n in names]; means=np.array([a.mean() for a in arrays]); lo=np.array([a.min() for a in arrays]); hi=np.array([a.max() for a in arrays]);
 ax.barh(y,means,color=colors,height=.56,zorder=2); ax.errorbar(means,y,xerr=[means-lo,hi-means],fmt='none',ecolor='#1f2937',capsize=3,lw=1,zorder=3)
 for yi,a in zip(y,arrays): ax.scatter(a,np.full(a.shape,yi),s=13,color='white',edgecolor='#334155',linewidth=.55,zorder=4)
 ax.set_yticks(y,[f'{labels[n]} (n={len(by[n])})' for n in names]); ax.invert_yaxis(); ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=8); ax.set_xlabel(xlabel,fontsize=10); ax.grid(axis='x',color='#e2e8f0',lw=.8); ax.set_axisbelow(True)
 for sp in ['top','right','left']:ax.spines[sp].set_visible(False)
 ax.tick_params(axis='y',length=0); ax.tick_params(labelsize=9)
 if percent: ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlim(0,1)
 else: ax.set_xlim(0,max(hi)*1.15)
 for yi,mean,maximum in zip(y,means,hi):
  label=f'{mean*100:.2f}%' if percent else f'{mean:.3f}' if metric=='bpc' else f'{mean:,.0f}'
  if percent and maximum>.87:
   ax.annotate(label,(maximum,yi),xytext=(-6,-9),textcoords='offset points',fontsize=9,ha='right',color='#0f172a')
  else:
   ax.annotate(label,(maximum,yi),xytext=(5,-9),textcoords='offset points',fontsize=9,ha='left',color='#0f172a')
 if metric=='action':ax.axvline(.25,color='#b45309',ls='--',lw=1.2,label='25% de chance');ax.legend(loc='lower right',frameon=False,fontsize=9)

plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'white','axes.facecolor':'white','text.color':'#0f172a','axes.labelcolor':'#334155','xtick.color':'#334155','ytick.color':'#334155'})
fig,axs=plt.subplots(2,2,figsize=(16,9),dpi=120)
bar(axs[0,0],'bpc','Código real: perda em validação','Bits por posição (bytes + marcadores, ↓)')
bar(axs[0,1],'action','Proxy de decisão de ferramenta','Ação correta entre 4 opções (↑)',True)
bar(axs[1,0],'unrestricted','Primeiro byte sem restrição','Ação correta no vocabulário inteiro (↑)',True)
bar(axs[1,1],'throughput','Throughput de treino CPU','Posições de byte/s (↑)')
fig.suptitle(f'Hybrid Spinor · R1 | Triagem em ~250 mil parâmetros ({len(rows)}/21)',fontsize=21,fontweight='bold',x=.04,ha='left',y=.97)
fig.text(.04,.92,'CodeSearchNet MIT + proxy sintético · 102.400 posições por execução · média, mínimo/máximo e seeds individuais',fontsize=11,color='#334155')
fig.text(.04,.022,'Triagem subtreinada, não benchmark SWE. Throughput em CPU compartilhada, não VRAM/GPU. Acurácia restrita ≠ execução de ferramentas. Barras: média; traços: min–max.',fontsize=9,color='#475569')
fig.subplots_adjust(left=.18,right=.97,top=.86,bottom=.10,wspace=.46,hspace=.52)
fig.savefig(output/'r1_comparacao.png',dpi=120);plt.close(fig)
print(output/'r1_comparacao.png')
