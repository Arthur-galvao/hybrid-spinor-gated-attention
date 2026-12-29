from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).parent
names=['Persistente','Sobrescrita']
rows=[json.loads((P/f).read_text()) for f in ('persistent.json','overwrite.json')]
m=[a['trace'][-1]['metrics'] for a in rows]
keys=['depth_1_easy','depth_2_heldout','depth_3_heldout','depth_4_unseen']
tiers=['1 operação\n(calibração)','2 operações\n(cadeias inéditas)','3 operações\n(cadeias inéditas)','4 operações\n(cadeias inéditas)']
colors=['#246B9E','#E48A42']
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for j,a in enumerate(rows):
 x=[r['step'] for r in a['trace']];acc=[100*r['metrics']['all']['unrestricted_correct']/488 for r in a['trace']]
 ax[0,0].plot(x,acc,'o-',label=names[j],color=colors[j]);ax[0,1].plot(x,[r['metrics']['all']['full_ce'] for r in a['trace']],'o-',label=names[j],color=colors[j])
ax[0,0].axhline(12.5,linestyle='--',color='gray',label='Acaso uniforme (8 estados): 12,5%');ax[0,0].set(ylim=(0,40),xlabel='Atualizações',ylabel='Acerto livre (%)',title='Aprendizado global (488 respostas)');ax[0,0].legend()
ax[0,1].axhline(np.log(8),linestyle='--',color='gray',label='ln(8), referência 8 estados');ax[0,1].set(xlabel='Atualizações',ylabel='CE (nats)',title='Entropia cruzada, vocabulário completo');ax[0,1].legend()
x=np.arange(4)
for j in range(2):
 a=[100*m[j][k]['unrestricted_correct']/m[j][k]['n'] for k in keys]
 ax[1,0].bar(x+(j-.5)*.34,a,.34,color=colors[j],label=names[j])
 for i,k in enumerate(keys):ax[1,0].text(x[i]+(j-.5)*.34,a[i]+(1 if j==0 else 4),f"{m[j][k]['unrestricted_correct']}/{m[j][k]['n']}",ha='center',fontsize=9)
ax[1,0].axhline(12.5,linestyle='--',color='gray',label='Acaso uniforme (8 estados)');ax[1,0].set_xticks(x,tiers);ax[1,0].set(ylim=(0,100),ylabel='Acerto livre (%)',title='Generalização por profundidade');ax[1,0].legend(loc='upper right')
v=[a['peak_process_rss_mib'] for a in rows]
ax[1,1].bar(names,v,color=colors);ax[1,1].set(ylim=(0,500),ylabel='MiB',title='Pico de RSS por processo (CPU, não VRAM)')
for j,y in enumerate(v):ax[1,1].text(j,y+8,f'{y:.1f} MiB',ha='center')
fig.suptitle('R15 • NNT com estado latente persistente vs. controle agrupado\n250.123 parâmetros, 600 atualizações, uma seed; tarefa sintética',fontsize=15)
for a in ax.flat:a.grid(axis='y',alpha=.2)
fig.savefig(P/'r15_comparison.png',dpi=170);fig.savefig(P/'r15_comparison.svg')
