"""Portuguese charts and machine-readable aggregates from completed runs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path('results')
NAMES={'loop':'Transformer em ciclos','base':'Híbrido TALA','isolated4':'4 sem canal direto',
       'linear4':'4 com troca fixa','mars4':'4 com troca dinâmica',
       'mars9':'9 com troca dinâmica','macro9':'9 com grupos'}
TASKS={'lm':'Inglês','mqar':'Memória','maze':'Labirintos'}
METRICS={'acc':('lm','Próxima letra ou símbolo'),'bpc':('lm','Bits por caractere'),
         'recall':('mqar','Memória · 16 distrações'),'long':('mqar','Memória · 64 distrações'),
         'id':('maze','Labirintos · 6 a 14 passos'),'ood':('maze','Labirintos · 18 a 34 passos')}
ink='#152c43'
slate='#475e70'
teal='#007b70'
blue='#2356ad'
orange='#b64914'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':slate,'ytick.color':ink,'font.size':12,'axes.spines.top':False,
                     'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})


def fmt(x,d=1):
    return f'{x:.{d}f}'.replace('.',',')


def load(root):
    rows=[json.loads(p.read_text()) for p in root.glob('*.json')]
    seeds=sorted({r['seed'] for r in rows})
    data={(r['variant'],r['task'],r['seed']):r for r in rows}
    assert len(data)==len(rows)==21*len(seeds) and seeds
    for v in NAMES:
        for task in TASKS:
            for s in seeds:
                r=data[v,task,s]
                assert 247500<=r['params']<=252500
                assert r['step']==(150 if task=='maze' else 300)
    return data,seeds


def header(fig,title,sub):
    fig.text(.035,.954,title,fontsize=25,weight='bold',va='top')
    fig.text(.035,.898,sub,fontsize=14,color=slate,va='top')


def save(fig,name):
    fig.savefig(ROOT/(name+'.png'),dpi=152,facecolor='white')
    plt.close(fig)


def controls():
    def read(name):
        with (ROOT/name).open(encoding='utf-8-sig') as fp:
            return list(csv.reader(fp,delimiter=';'))[1:]
    maze=read('controle_labirintos.csv')
    freq=[100*int(r[2])/int(r[3]) for r in read('controle_memoria.csv') if r[0]=='valor mais frequente']
    return dict(id=float(maze[0][2]),ood=float(maze[1][2]),recall=freq[0],long=freq[1])


def plots(data,seeds):
    refs=controls()
    def values(task,key,stage=None):
        def get(v,s):
            r=data[v,task,s]
            return (r if stage is None else r['curve'][stage])[key]
        return np.array([[get(v,s) for s in seeds] for v in NAMES])

    with (ROOT/'medias.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp,delimiter=';')
        w.writerow(['modelo','tarefa','medida','média','mínimo','máximo','desvio amostral'])
        for task in TASKS:
            for key in [k for k,(t,_) in METRICS.items() if t==task]+['params','peak_mb','examples_s','gflops']:
                for name,arr in zip(NAMES.values(),values(task,key)):
                    w.writerow([name,TASKS[task],key,*[fmt(x,6) for x in
                                (arr.mean(),arr.min(),arr.max(),arr.std(ddof=1) if len(arr)>1 else 0)]])

    fig,axs=plt.subplots(3,2,figsize=(17,14))
    header(fig,'Como os sete modelos se saíram',f'Média de {len(seeds)} treinos por modelo e tarefa   •   Ponto = média   •   Traço = menor e maior resultado   •   Linha azul = referência')
    fig.subplots_adjust(left=.158,right=.925,top=.82,bottom=.10,hspace=.52,wspace=.67)
    for ax,(key,(task,title)) in zip(axs.flat,METRICS.items()):
        a=values(task,key)
        means=a.mean(1)
        lo,hi=a.min(),a.max()
        if key in refs:
            ref=refs[key]
            lo,hi=min(lo,ref),max(hi,ref)
            ax.axvline(ref,color=orange,ls=':',lw=2.2)
            text='Valor mais frequente' if task=='mqar' else 'Seguir a direção do destino'
            ax.text(0,-.20,text+' · '+fmt(ref)+'%',transform=ax.transAxes,color=orange,fontsize=11.5,weight='bold')
        span=max(hi-lo,.01)
        d=3 if key=='bpc' else 1
        label='↓ menor é melhor' if key=='bpc' else '↑ maior é melhor'
        ax.set_title(title+'   '+label,loc='left',fontsize=13,weight='bold',pad=10)
        ax.axvline(means[0],color=blue,lw=1.4,ls='--',alpha=.6)
        for i,(m,arr) in enumerate(zip(means,a)):
            color=blue if i==0 else teal
            ax.hlines(i,arr.min(),arr.max(),lw=4,color=color,alpha=.58)
            ax.plot(m,i,'o',ms=9,color=color)
            ax.text(1.025,i,fmt(m,d)+('' if d==3 else '%'),transform=ax.get_yaxis_transform(),
                    va='center',weight='bold',color=color)
        ax.set_xlim(lo-.09*span,hi+.09*span)
        ax.set_ylim(6.6,-.6)
        ax.set_yticks(range(7),NAMES.values())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos,d=d:fmt(x,d)))
        ax.locator_params(axis='x',nbins=5)
        ax.tick_params(length=0,pad=6,labelsize=11.5)
        ax.grid(axis='x',color='#dbe4ea')
        ax.set_axisbelow(True)
    fig.text(.035,.042,'Híbrido TALA ajustado para 250 mil parâmetros. Os números 4 e 9 indicam a quantidade de células. Cada gráfico usa sua própria escala.',color=slate)
    save(fig,'qualidade')

    for costs in [False,True]:
        fig,axs=plt.subplots(3,1,figsize=(15,13))
        fig.subplots_adjust(left=.23,right=.97,top=.815,bottom=.092,hspace=.63)
        if costs:
            header(fig,'Quanto custa cada modelo','Média por tarefa   •   Velocidade medida com um modelo por vez na RTX 5060 Ti   •   Verde mais forte indica vantagem na coluna')
        else:
            header(fig,'Quanto aprenderam durante o treino','Taxa de acerto em exemplos de teste   •   A cor mais forte indica mais acertos dentro da mesma tarefa')
        for ax,(task,tname),key in zip(axs,TASKS.items(),['acc','recall','ood']):
            if costs:
                keys=['params','peak_mb','examples_s','gflops']
                cols=['Parâmetros','Memória (MiB) ↓','Exemplos/s ↑','GFLOPs¹ ↓']
                mat=np.stack([values(task,k).mean(1) for k in keys],axis=1)
                rel=(mat-mat.min(0))/np.maximum(np.ptp(mat,axis=0),1e-9)
                rel[:,[1,3]]=1-rel[:,[1,3]]
                rel[:,0]=0
                title=tname
            else:
                mat=np.stack([values(task,key,i).mean(1) for i in range(4)],axis=1)
                rel=(mat-mat.min())/max(np.ptp(mat),1e-9)
                cols=['Antes do treino']+[f"Passo {r['step']}" for r in data['loop',task,seeds[0]]['curve'][1:]]
                title=METRICS[key][1]
            from matplotlib.colors import LinearSegmentedColormap
            cmap=LinearSegmentedColormap.from_list('mint',['#f0f5f8','#b2e7dd','#007469'])
            ax.imshow(rel,cmap=cmap,aspect='auto',vmin=0,vmax=1)
            ax.set_yticks(range(7),NAMES.values(),fontsize=13)
            ax.set_xticks(range(4),cols,fontsize=13)
            ax.xaxis.tick_top()
            ax.tick_params(length=0,pad=8)
            ax.set_title(title,loc='left',fontsize=17,pad=14,weight='bold')
            for (i,j),v in np.ndenumerate(mat):
                label=fmt(v,[0,0,0,3][j]) if costs else fmt(v)+'%'
                ax.text(j,i,label,ha='center',va='center',color='white' if rel[i,j]>.79 else ink,weight='bold',fontsize=13)
        note=('¹ Estimativa parcial das operações por exemplo na previsão. Memória de treino alocada pelo PyTorch. ↓ menor é melhor. ↑ maior é melhor.'
              if costs else 'No inglês, o modelo prevê o próximo caractere. Na memória, há 16 distrações. Nos labirintos, só entram os caminhos longos.')
        fig.text(.035,.044,note,color=slate,fontsize=12)
        fig.text(.035,.018,'Híbrido TALA adaptado ao mesmo orçamento. Os números 4 e 9 indicam a quantidade de células.',color=slate,fontsize=11)
        save(fig,'custo' if costs else 'aprendizado')


if __name__=='__main__':
    plots(*load(ROOT))
