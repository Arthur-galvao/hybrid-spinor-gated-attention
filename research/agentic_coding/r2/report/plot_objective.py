"""Plot objective-only paired reports, never final or per-record predictions."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def plot(root,out,source='proxy'):
    by={}
    for p in root.glob('*/report.json'):
        d=json.loads(p.read_text());c=d['config']
        if c['source']==source and c['name']=='transformer':
            key=c['objective'],c['seed']
            if key in by:raise ValueError("duplicate")
            by[key]=d
    seeds=sorted({s for o,s in by if ('record_lm',s) in by and ('completion_action',s) in by})
    if not seeds:raise ValueError('no paired results')
    for s in seeds:
        a,b=(by[(o,s)] for o in ('record_lm','completion_action'))
        if {k:v for k,v in a['config'].items() if k!='objective'}!={k:v for k,v in b['config'].items() if k!='objective'} or a['counts']!=b['counts']:
            raise ValueError('incompatible objective pair')
    arms=('record_lm','completion_action')
    labels=('LM do registro','Conclusão + ação')
    colors=('#64748b','#007e83')
    def one(d,k):
        end=d['trace'][-1]
        if k=='code':return end['code_nll']
        if k=='actionnll':return end['dev']['action_nll']
        if k=='exact':return end['dev']['exact_completion']/end['dev']['decoded']
        return end['dev'][k]
    def panel(ax,k,title,xlabel,percent=False):
        vals=[np.array([one(by[(o,s)],k) for s in seeds]) for o in arms]
        for y,v,col in zip(range(2),vals,colors):
            ax.barh(y,v.mean(),color=col,height=.54,zorder=2)
            ax.errorbar(v.mean(),y,xerr=[[v.mean()-v.min()],[v.max()-v.mean()]],fmt='none',ecolor='#334155',capsize=4,zorder=3)
            ax.scatter(v,np.full(v.shape,y),s=29,color='white',edgecolor='#334155',linewidth=.7,zorder=4)
            annotation=f'{100*v.mean():.1f}%' if percent else f'{v.mean():.3f}'
            ax.annotate(annotation,(v.max(),y),xytext=(-5,-9) if percent and v.max()>.88 else (7,-9),textcoords='offset points',ha='right' if percent and v.max()>.88 else 'left',fontsize=11,color='white' if percent and v.max()>.88 else '#111827')
        ax.set_yticks(range(2),labels);ax.invert_yaxis();ax.set_title(title,loc='left',fontweight='bold',fontsize=15);ax.set_xlabel(xlabel);ax.grid(axis='x',color='#e2e8f0');ax.set_axisbelow(True)
        if percent:ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1))
        else:ax.set_xlim(0,max(max(v) for v in vals)*1.16)
        for spine in ['top','left','right']:ax.spines[spine].set_visible(False)
        ax.tick_params(axis='y',length=0)
    fig,ax=plt.subplots(2,2,figsize=(14,8),dpi=120)
    panel(ax[0,0],'unrestricted_accuracy','Ação correta, sem restrição','Percentual de decisões (↑)',True)
    panel(ax[0,1],'exact' if source=='proxy' else 'macro_unrestricted_accuracy','Conclusão exata (geração)' if source=='proxy' else 'Acurácia macro sem restrição','Percentual (↑)',True)
    panel(ax[1,0],'actionnll','Loss da primeira ação','NLL (↓)')
    panel(ax[1,1],'code','Loss de código real','NLL por posição (↓)')
    fig.suptitle(f'Hybrid Spinor R2 | Objetivo de treino ({len(seeds)} seeds pareadas)',x=.04,ha='left',y=.98,fontsize=21,fontweight='bold')
    fig.text(.04,.93,'Mesma arquitetura Transformer e mesmos exemplos · 249.681 parâmetros · 307.200 posições processadas/seed',fontsize=11,color='#475569')
    fig.text(.04,.025,'Proxy sintético de estados explícitos, não SWE. Igual volume processado, supervisão diferente. Médias, min–max e seeds individuais.' if source=='proxy' else 'Trajetórias reais compactas; previsão de ação observacional, não correção de código. Validação de 3 repos. Sem execução de comandos.',fontsize=9,color='#475569')
    fig.subplots_adjust(left=.17,right=.97,top=.85,bottom=.10,wspace=.43,hspace=.50);out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--source',choices=['proxy','real'],default='proxy');a=p.parse_args();plot(a.root,a.out,a.source)
