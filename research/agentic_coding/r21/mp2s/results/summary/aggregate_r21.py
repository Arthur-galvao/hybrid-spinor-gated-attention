#!/usr/bin/env python3
"""Aggregate 16 independently audited R21 reports without training or inference."""
import argparse, hashlib, importlib.util, json, math, subprocess
from pathlib import Path
from statistics import mean, median
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SEEDS=(913,914,915,916); ARMS=('A','B','C','D'); DEPTHS=tuple(range(1,13))
NAMES=dict(zip(ARMS,['paper_residual_fixed3','paper_sphere_fixed3','paper_sphere_random_depth','paper_sphere_random_anchor']))
LABELS=dict(zip(ARMS,['A · Transformer R3','B · esfera R3','C · esfera R2/3/4','D · C + âncora']))
COLORS=dict(zip(ARMS,['#223D69','#B45127','#007E83','#6556BF']))
MARKS=dict(zip(ARMS,['^','o','s','D']))
DATA='ab1cc1c7f64dc032a5c4703693fed4f83e8aef0ce0442a9b6ba278048e9a3da4'
VAL='992602b4d6adf78719069202e56959f84571e83df1885051e9547c4a65798e38'
PROTOCOL='c32d092285705f6f21dd45772b194603adfd8396973c31fef2e07a3fe755eb86'
SOURCE='8b8c0e3688eff4bfc293fa70aeec743dd52fabc4'; BASE='48e8ae28b559568a120bfb1d4a572503013f72c6'
MANIFEST='cd28cb3a56524f662b30e1495c8370a41c3dc653335eb7d9644db6499baf90e6'
DIAGS=('participation_rank','top_eigen_fraction','mean_angular_step_rad','unit_norm_max_error')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest(p):
 d={}
 for l in p.read_text().splitlines():
  if not l.strip():continue
  h,n=l.split();assert n not in d and len(h)==64;d[n]=h
 return d
def checked(p,man):assert sha(p)==man[p.name],p;return json.loads(p.read_bytes()),man[p.name]
def old_helpers(root):
 p=root/'r19/mp2s_cd/results/summary/aggregate_r20.py'; spec=importlib.util.spec_from_file_location('r20_aggregate_helpers',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def fresh(root,seed,arm,m,au):
 p=root/'r21/mp2s/results'/f's{seed}'/(NAMES[arm]+'.json'); man=manifest(p.parent/'SHA256SUMS.txt');assert set(man)=={NAMES[x]+'.json' for x in ARMS}
 r,d=checked(p,man); c=r['config']; q=c['model_config']; sphere=arm!='A'; fixed=arm in 'AB'
 assert c['name']==NAMES[arm] and c['seed']==seed and c['params']==997568 and c['steps']==1200 and c['batch']==8 and c['context']==64 and c['lr']==.003
 assert c['data_hashes']['stats.json']==DATA and c['validation_digest']==VAL and c['validation_windows']==240 and c['source_pins']['protocol']==PROTOCOL
 assert c['torch']=='2.16.0+cpu' and c['numpy']=='2.3.5' and c['python'].startswith('3.12.16')
 assert q['sphere']==sphere and q['anchor']==(.1 if arm=='D' else 0) and q['train_depth']==('R3' if fixed else 'balanced R2/3/4')
 assert [q[k] for k in ('dim','heads','head_dim','byte_dim','vocab','patch','unique_blocks','core_blocks_per_cycle','ff_width')]==[120,6,20,76,256,4,5,3,272 if sphere else 312]
 assert tuple(t['step'] for t in r['trace'])==(0,100,200,300,600,900,1200) and list(r['trace'][-1]['dev'])==list(map(str,DEPTHS))
 assert r['source_data_rechecked'] and not r['gpu_vram_measured'] and all(m.finite(r[k]) and r[k]>=0 for k in ('train_seconds','peak_process_rss_mib'))
 hist={'2':0,'3':1200,'4':0} if fixed else {'2':400,'3':400,'4':400}
 assert r['actual_train_budget']==c['sampler']['1200'] and r['actual_train_budget']['updates']==1200 and r['actual_train_budget']['ascii_labels']==614400
 assert r['actual_depth_budget']==c['depth_schedule']['1200'] and r['actual_depth_budget']['cycles']==3600 and r['actual_depth_budget']['histogram']==hist
 assert len(c['selected_weights'])==(42 if sphere else 37) and len(c['excluded_weights'])==20
 assert r['actual_hook_counts']==c['expected_hook_counts']==r['trace'][-1]['actual_hook_counts']
 for t in r['trace']:
  for e in t['dev'].values():m.check_eval(e)
  if t['step']:
   assert t['actual_budget']==c['sampler'][str(t['step'])] and t['actual_depth']==c['depth_schedule'][str(t['step'])]
   counts={name:{k:(t['actual_depth']['cycles'] if name.startswith('core.') else t['step'])*(128 if k.endswith('_sites') else 1) for k in ('forward_visits','backward_visits','forward_sites','backward_sites')} for name in c['selected_weights']}
   assert t['actual_hook_counts']==counts and m.finite(t['train_last_loss'])
 f=r['analytic_fp32_bytes']; assert f=={'parameters':3990272,'gradients':3990272,'cov_and_root':18075136 if sphere else 19726336,'momentum':3690240,'adam_excluded_m_v':600064,'capture_grams':9037568 if sphere else 9863168}
 assert au['report_sha256']==d and au['gate_sha256']==c['review_sha256'];assert all(au[k] for k in ('reevaluated_all_12','finite_model_optimizer','exact_eval_json','exact_log_trace'))
 assert [au[k] for k in ('model_tensors','optimizer_tensors','model_elements','optimizer_elements')]==([62,270,997568,5591380] if sphere else [57,245,997568,6004180])
 assert au['finite_depths']==sum(e['finite'] for e in r['trace'][-1]['dev'].values())==12
 assert [au[k] for k in ('optimizer_updates','labels','cycles','hook_visits_per_direction','hook_sites_per_direction','excluded_adam_count')]==[1200,614400,3600,108000 if sphere else 94800,13824000 if sphere else 12134400,20]
 assert au['core_depth_histogram']==hist
 assert all(len(au[k])==64 and all(x in '0123456789abcdef' for x in au[k]) for k in ('checkpoint_sha256','log_sha256','report_sha256','gate_sha256'))
 return r,d,m.row(r,d)
def absolute(rows,arm,m):
 pairs=[]
 for s in SEEDS:
  x,y=rows[str(s)][arm],rows[str(s)]['A'];ok=all(x['finite_by_depth'][str(d)] and y['finite_by_depth'][str(d)] for d in (3,6));pairs.append({'seed':s,'joint_finite_R3_R6':ok,'delta_R3':m.delta(x['R3'],y['R3']) if ok else None,'delta_R6':m.delta(x['R6'],y['R6']) if ok else None,'delta_R12':m.delta(x['R12'],y['R12'])})
 z={k:m.agg([r[k] for r in pairs]) for k in ('delta_R3','delta_R6','delta_R12')};n=sum(r['joint_finite_R3_R6'] for r in pairs);fav=sum(m.finite(r['delta_R6']) and r['delta_R6']<0 for r in pairs)
 return {'pairs':pairs,'joint_finite':n,'favorable_R6':fav,**z,'gate':n>=3 and fav>=3 and z['delta_R6']['median']<=-.01 and z['delta_R3']['median']<=.1}
def summary(rows,arm,m):
 rr=[rows[str(s)][arm] for s in SEEDS];z={k:m.agg([r[k] for r in rr]) for k in ('R3','R6','R12','S','R4_R3','R12_R3','train_seconds','rss_mib')}
 z.update({k:m.agg([r['diagnostics_by_depth']['3'][k] for r in rr]) for k in DIAGS});z['byte_accuracy_R3']=m.agg([r['byte_accuracy_by_depth']['3'] for r in rr]);z['finite_depth_evals']=sum(e for r in rr for e in r['finite_by_depth'].values()); z['R4_ge1_or_nonfinite']=sum(not(r['finite_by_depth']['3'] and r['finite_by_depth']['4']) or (r['R4_R3'] is not None and r['R4_R3']>=1) for r in rr);z['R6_ge1_or_nonfinite']=sum(not(r['finite_by_depth']['3'] and r['finite_by_depth']['6']) or (r['S'] is not None and r['S']>=1) for r in rr);z['within_favorable']=sum(m.finite(r['S']) and r['S']<0 for r in rr);z['within_gate']=z['S']['n']>=3 and z['within_favorable']>=3 and z['S']['median']<=-.01;return z
def hist_row(root,s,arm,m):
 p=root/'r19'/('mp2s' if arm in 'AB' else 'mp2s_cd')/'results'/f's{s}'/(NAMES[arm]+'.json');r,d=checked(p,manifest(p.parent/'SHA256SUMS.txt')); c=r['config'];assert c['name']==NAMES[arm] and c['params']==251008 and c['seed']==s and c['validation_digest']==VAL and c['data_hashes']['stats.json']==DATA and c['steps']==1200;return m.row(r,d)
def showplots(rows,cs,ab,old,out,m):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.hashsalt':'R21-997568','figure.facecolor':'white'})
 def save(fig,name):
  fig.savefig(out/(name+'.png'),dpi=175,bbox_inches='tight',pad_inches=.12,metadata={'Software':'R21 deterministic aggregation'});fig.savefig(out/(name+'.svg'),bbox_inches='tight',pad_inches=.12,metadata={'Date':None,'Creator':'R21 deterministic aggregation'});plt.close(fig)
 def base(ax):ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True)
 def points(ax,key,source=rows):
  for i,a in enumerate(ARMS):
   ys=[source[str(s)][a][key] for s in SEEDS];ax.scatter([i-.09,i-.03,i+.03,i+.09],ys,color=COLORS[a],s=29);val=[y for y in ys if m.finite(y)]
   if val:ax.hlines(median(val),i-.23,i+.23,color=COLORS[a],lw=2.9)
  for j,s in enumerate(SEEDS):ax.plot([i+(-.09,-.03,.03,.09)[j] for i in range(4)],[source[str(s)][a][key] for a in ARMS],color='#8996A5',alpha=.35,lw=.8,zorder=0)
  ax.set_xticks(range(4),['A','B','C','D']);base(ax)
 fig,axs=plt.subplots(1,2,figsize=(12.6,5.3),layout='constrained')
 for ax,dep in zip(axs,(DEPTHS,tuple(range(1,7)))):
  for a in ARMS:
   ys=np.array([[rows[str(s)][a]['bpc_by_depth'][str(d)] for d in dep] for s in SEEDS],dtype=float)
   for y in ys:ax.plot(dep,y,color=COLORS[a],alpha=.23,lw=.9)
   ax.plot(dep,np.nanmean(ys,axis=0),color=COLORS[a],marker=MARKS[a],markersize=3.5,lw=2.5,label=LABELS[a])
  ax.axvline(3,ls=':',color='#8996A5');ax.set_xticks(dep);ax.set_xlabel('Loops de inferência');ax.set_ylabel('BPC DEV ↓');base(ax)
 axs[0].set_title('R1–R12');axs[1].set_title('Detalhe R1–R6');axs[0].legend(fontsize=9,frameon=False);fig.suptitle('997.568 parâmetros · MP-2S · 4 seeds por braço\nCurvas individuais finas, médias fortes; menor BPC é melhor',weight='bold');save(fig,'01_curvas_profundidade')
 fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained');points(axs[0],'S');points(axs[1],'R3');axs[0].axhline(.1,ls='--',color='#333',label='Limite de estabilidade: 0,1');axs[0].axhline(0,color='#8996A5',lw=.7);axs[0].legend(fontsize=9,frameon=False);axs[0].set_ylabel('BPC R6 − R3');axs[1].set_ylabel('BPC R3 ↓');axs[0].set_title('Deriva em profundidade');axs[1].set_title('Qualidade inicial (R3)');fig.suptitle('Estabilidade não equivale a qualidade absoluta · traços = medianas',weight='bold');save(fig,'02_deriva_e_qualidade')
 def paired_bars(ax,pairs,field,threshold,title):
  ys=[r[field] for r in pairs];vals=[v if m.finite(v) else float('nan') for v in ys];ax.bar(range(4),vals,width=.57,color=['#007E83' if m.finite(v) and v<0 else '#B45127' for v in ys]);ax.axhline(0,color='#8996A5',lw=.8);ax.axhline(threshold,color='#263747',ls='--',lw=1.1,label=f'Limite mediana {threshold:+.2f}');ax.set_xticks(range(4),SEEDS);ax.set_title(title);ax.set_ylabel('Δ BPC');base(ax)
 fig,axs=plt.subplots(2,2,figsize=(11.5,7),layout='constrained')
 for i,key in enumerate(('C−B','D−C')):
  paired_bars(axs[i,0],cs[key]['pairs'],'delta_drift',-.01,key+' · Δ da deriva (R6−R3)');paired_bars(axs[i,1],cs[key]['pairs'],'delta_R3',.1,key+' · Δ qualidade R3')
 fig.suptitle('Efeitos isolados por seed · profundidade e âncora\nNegativo favorece o candidato; tracejos: deriva −0,01 / qualidade +0,10 BPC',weight='bold');save(fig,'03_pares_isolados')
 fig,axs=plt.subplots(2,2,figsize=(11.5,7),layout='constrained')
 for a,ax in zip('BCD',axs.flat[:3]):paired_bars(ax,ab[a]['pairs'],'delta_R6',-.01,a+'−A · Δ BPC absoluto R6')
 points(axs.flat[3],'S');axs.flat[3].axhline(-.01,ls='--',color='#263747',label='Limite mediana −0,01');axs.flat[3].axhline(0,color='#8996A5',lw=.7);axs.flat[3].legend(fontsize=8,frameon=False);axs.flat[3].set_ylabel('BPC R6 − R3');axs.flat[3].set_title('Benefício dos próprios loops extras')
 fig.suptitle('Qualidade absoluta versus A recém-treinado e benefício interno\nMenor BPC é melhor; tracejos −0,01 BPC; guarda R3 em tabela',weight='bold');save(fig,'04_qualidade_absoluta')
 fig,axs=plt.subplots(2,3,figsize=(12,7.5),layout='constrained');fields=(('train_seconds','Tempo decorrido CPU (s)'),('rss_mib','Pico RSS processo CPU (MiB)'),('participation_rank','R3 · rank de participação'),('top_eigen_fraction','R3 · fração maior autovalor'),('mean_angular_step_rad','R3 · passo angular (rad)'),('unit_norm_max_error','R3 · erro máx. norma unitária'))
 for ax,(k,title) in zip(axs.flat,fields):
  for i,a in enumerate(ARMS):
   ys=[rows[str(s)][a][k] if k in ('train_seconds','rss_mib') else rows[str(s)][a]['diagnostics_by_depth']['3'][k] for s in SEEDS];vals=[v for v in ys if m.finite(v)];ax.scatter([i-.09,i-.03,i+.03,i+.09][:len(vals)],vals,color=COLORS[a]);
   if vals:ax.hlines(mean(vals),i-.23,i+.23,color=COLORS[a],lw=3)
   else:ax.text(i,.04,'n.a.',transform=ax.get_xaxis_transform(),ha='center',fontsize=9)
  ax.set_xticks(range(4),ARMS);ax.set_xlim(-.45,3.45);ax.set_title(title,fontsize=10.5);base(ax)
  if k=='unit_norm_max_error':ax.ticklabel_format(style='sci',axis='y',scilimits=(0,0))
 fig.suptitle('Custo e diagnósticos descritivos · pontos = seeds, traços = médias\nSem GPU/VRAM; diagnósticos não demonstram significado semântico',weight='bold');save(fig,'05_custo_estado')
 fig,axs=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
 for ax,key in zip(axs,('R3','R6','R12')):
  for i,a in enumerate(ARMS):
   for off,src,alpha in ((-.18,old,.48),(.18,rows,1)):
    vals=[src[str(s)][a][key] for s in SEEDS];good=[v for v in vals if m.finite(v)]
    if good:ax.bar(i+off,mean(good),width=.33,color=COLORS[a],alpha=alpha);ax.scatter([i+off]*len(good),good,color='#202B3A',s=10,alpha=.6)
  ax.set_xticks(range(4),ARMS);ax.set_ylabel('BPC DEV ↓');ax.set_title(key);base(ax)
 fig.suptitle('Contexto descritivo · 251k histórico (claro) vs 997k novo (sólido)\nMesmo DEV e orçamento de alvos; largura e embedding mudaram, não é lei de escala',weight='bold');save(fig,'06_contexto_escala')
def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--raw-commit',required=True);p.add_argument('--audits',required=True,type=Path);p.add_argument('--blind-verdict',required=True,type=Path);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==a.raw_commit;assert not subprocess.check_output(['git','-C',str(root),'diff','HEAD','--','r21/mp2s/results','r21/mp2s/PROTOCOL.md','r21/mp2s/SOURCE_SHA256SUMS.txt']);assert sha(root/'r21/mp2s/PROTOCOL.md')==PROTOCOL and sha(root/'r21/mp2s/SOURCE_SHA256SUMS.txt')==MANIFEST
 sm=manifest(root/'r21/mp2s/SOURCE_SHA256SUMS.txt');assert len(sm)==18 and all(sha(root/n)==h for n,h in sm.items());m=old_helpers(root)
 audits=json.loads(a.audits.read_bytes());assert len(audits)==16;am={(x['seed'],x['arm']):x for x in audits};assert set(am)=={(s,b) for s in SEEDS for b in ARMS}
 rows={};old={}
 for s in SEEDS:
  raw={};rows[str(s)]={};old[str(s)]={}
  for b in ARMS:
   raw[b],_,rows[str(s)][b]=fresh(root,s,b,m,am[(s,b)]);old[str(s)][b]=hist_row(root,s,b,m)
  cb=raw['B']['config'];ca=raw['A']['config'];assert raw['B']['trace'][0]['dev']==raw['C']['trace'][0]['dev'];assert raw['C']['config']['depth_schedule']==raw['D']['config']['depth_schedule']
  for b in ARMS:
   c=raw[b]['config'];assert all(c[k]==cb[k] for k in ('data_hashes','validation_digest','params','seed','steps','batch','context','sampler','rng_digest','shared_initialization_digest','objective','lr','source_pins'))
   if b!='A':assert all(c[k]==cb[k] for k in ('initialization_digest','selected_weights','excluded_weights','analytic_optimizer_bytes'))
 stats={b:summary(rows,b,m) for b in ARMS};cs={x+'−'+y:m.contrast(rows,x,y) for x,y in (('C','B'),('D','B'),('D','C'))};ab={b:absolute(rows,b,m) for b in 'BCD'};oldstats={b:summary(old,b,m) for b in ARMS}
 assert not out.exists() or not any(out.iterdir());out.mkdir(parents=True,exist_ok=True);aggregate={'scope':'16 fresh 997568-param fits, 4 paired seeds, MP2S','source_commit':SOURCE,'raw_commit':a.raw_commit,'historical_251k_commit':BASE,'protocol_sha256':PROTOCOL,'seeds':SEEDS,'per_seed':rows,'summaries':stats,'relative_contrasts':cs,'absolute_R6_against_A':ab,'historical_251k_descriptive':{'per_seed':old,'summaries':oldstats},'audits':audits,'infrastructure_incident':'Initial seed913 attempt stopped by cloud disconnection and VM reset after last verified step300; no surviving checkpoint. Explicit restart from zero of same source/config/gates on fresh VM; checkpoint backup at milestones thereafter. Only terminal verified reports included; no numerical retry.'}
 (out/'aggregate.json').write_text(json.dumps(aggregate,indent=2,ensure_ascii=False,allow_nan=False)+'\n');(out/'checkpoint_audits.json').write_text(json.dumps(audits,indent=2,ensure_ascii=False,allow_nan=False)+'\n');(out/'BLIND_VERDICT.md').write_bytes(a.blind_verdict.read_bytes());showplots(rows,cs,ab,old,out,m)
 def f(v):return 'n.d.' if v is None else f'{v:.6f}'.replace('.',',')
 def st(z):return f"{f(z['mean'])} ± {f(z['sd'])}; med {f(z['median'])} (n={z['n']})"
 def yn(v):return 'PASSOU' if v else 'NÃO PASSOU'
 L=['# R21 — replicação em ~1M de parâmetros','','16 treinos novos e auditados (4 braços × 4 seeds). A residual Transformer R3, B esfera R3, C esfera com R2/3/4 balanceado, D C + âncora latente λ=0,1. Todos 997.568 parâmetros, MP-2S reduzido, 1.200 updates, 614.400 alvos, 3.600 ciclos, DEV Gutenberg de 15.360 alvos. Cada braço de cada seed é treinado do zero; nenhuma referência 251k substitui o baseline A.','',f'Fonte `{SOURCE}`; resultados brutos `{a.raw_commit}`. Método e critérios congelados em [PROTOCOL.md](../../PROTOCOL.md).','', '## BPC e estabilidade por braço','', '| Braço | R3 BPC | R6 BPC | R12 BPC | S = R6−R3 | Tempo CPU (s) | Pico RSS (MiB) | R4≥1 / não finito | R6≥1 / não finito |','|---|---|---|---|---|---|---|---|---|']
 for b in ARMS:
  z=stats[b];L.append('| '+' | '.join([LABELS[b],*[st(z[k]) for k in ('R3','R6','R12','S','train_seconds','rss_mib')],f"{z['R4_ge1_or_nonfinite']}/4",f"{z['R6_ge1_or_nonfinite']}/4"])+' |')
 L+=['','**Leitura dos resultados:** C e D passaram o gate de estabilidade relativa contra B em 4/4 seeds. A redução média da deriva em relação a B foi '+f(100*(1-stats['C']['S']['mean']/stats['B']['S']['mean']))+'% para C e '+f(100*(1-stats['D']['S']['mean']/stats['B']['S']['mean']))+'% para D. A âncora não atingiu o limiar de ganho isolado de estabilidade, embora D tenha menor BPC em R3 e R6 que C em todas as seeds. A continua melhor em qualidade absoluta R3 e R6 nas quatro seeds; nenhum braço melhora do próprio R3 ao R6. B não satisfaz os critérios de colapso R4 ou de deterioração ≥1 BPC em R6, mas se deteriora progressivamente em profundidades posteriores.','', 'A unidade BPC é bits por caractere/byte alvo; menor é melhor. ± DP amostral, n = seeds finitas. Valores de R4/R6 no quadro indicam deterioração em relação a R3, não BPC absoluto.','', '![Curvas](01_curvas_profundidade.png)','', '![Deriva](02_deriva_e_qualidade.png)','', '| Seed | Braço | R3 | R6 | R12 | S | R4−R3 | R12−R3 |','|---|---|---:|---:|---:|---:|---:|---:|']
 for s in SEEDS:
  for b in ARMS:r=rows[str(s)][b];L.append('| '+' | '.join([str(s),b,*[f(r[k]) for k in ('R3','R6','R12','S','R4_R3','R12_R3')]])+' |')
 L+=['','## Contrastes pareados e gates pré-registrados','','Relativa vs B: ≥3/4 pares finitos em R3/R4/R6, ≥3/4 com S menor, mediana do S candidato ≤0,1 e penalidade mediana em R3 ≤0,1. Redução isolada: ≥3/4 favoráveis, mediana ΔS≤−0,01, com os mesmos guardas de pares finitos e qualidade R3. A mediana S candidato também consta abaixo.','','| Contraste | ΔS | ΔR3 | Mediana S candidato | Pares finitos | Favoráveis | Estabilização vs B | Redução isolada |','|---|---|---|---:|---:|---:|---|---|']
 for k,c in cs.items():L.append('| '+' | '.join([k,st(c['delta_S']),st(c['delta_R3']),f(c['candidate_S']['median']),str(c['joint_finite'])+'/4',str(c['favorable_lower_S'])+'/4',yn(c['stabilization_vs_B']) if c['stabilization_vs_B'] is not None else 'n.a.',yn(c['meaningful_isolated_reduction']) if c['meaningful_isolated_reduction'] is not None else 'n.a.'])+' |')
 L+=['','![Contrastes](03_pares_isolados.png)','','| Contraste | Seed | ΔS | ΔR3 |','|---|---|---:|---:|']
 for k,c in cs.items():
  for r in c['pairs']:L.append(f"| {k} | {r['seed']} | {f(r['delta_drift'])} | {f(r['delta_R3'])} |")
 L+=['','## Qualidade absoluta R6 contra A recém-treinado','','Exigência: mediana ΔR6≤−0,01, ≥3/4 favoráveis e finitos conjuntamente em R3/R6, guarda mediana ΔR3≤0,1. R3/R12 são descritivos. Benefício interno dos próprios loops: ≥3/4 S negativo e mediana S≤−0,01; uma curva plana não é benefício.','','| Candidato−A | ΔR3 | ΔR6 | ΔR12 | Finitos | Favoráveis R6 | Gate |','|---|---|---|---|---:|---:|---|']
 for b,c in ab.items():L.append('| '+' | '.join([b+'−A',*[st(c[k]) for k in ('delta_R3','delta_R6','delta_R12')],str(c['joint_finite'])+'/4',str(c['favorable_R6'])+'/4',yn(c['gate'])])+' |')
 L+=['','| Contraste | Seed | ΔR3 | ΔR6 | ΔR12 |','|---|---|---:|---:|---:|']
 for b,c in ab.items():
  for r in c['pairs']:L.append(f"| {b}−A | {r['seed']} | {f(r['delta_R3'])} | {f(r['delta_R6'])} | {f(r['delta_R12'])} |")
 L+=['','| Braço | Mediana S | Favoráveis | Benefício interno R6 |','|---|---:|---:|---|']
 for b,z in stats.items():L.append(f"| {b} | {f(z['S']['median'])} | {z['within_favorable']}/4 | {yn(z['within_gate'])} |")
 L+=['','![Qualidade absoluta](04_qualidade_absoluta.png)','','## Custo e estado','', '![Custo e diagnósticos](05_custo_estado.png)','','Pico RSS e tempo decorrido são do processo CPU, não VRAM, throughput ou tempos GPU. Subtotais analíticos excluem runtime/ativações: A 41.860.352 bytes; esfera 39.383.552 bytes. Rank/concentração/ângulo são diagnósticos relativos a minibatches, não medida absoluta de variância ou semântica.','', '## Contexto histórico 251k (descritivo)','', '![Escala](06_contexto_escala.png)','','Comparação histórica no mesmo DEV e orçamento de alvos, com parâmetros de arquitetura diferentes; não é lei de escala, não é controle novo, não é prova de generalização.','', '## Auditoria e limites','','Todos os 16 relatórios terminais e 192 avaliações terminais de profundidade passaram por reavaliação exata e auditoria dos checkpoints. A primeira tentativa seed 913 sofreu reinicialização de infraestrutura após a última observação finita em 300/1.200; não havia checkpoint recuperável. Reinício explicitamente autorizado com fonte, configuração e gates idênticos desde passo zero. Checkpoints privados preservados nos marcos posteriores; nenhum retry numérico, só relatórios terminais auditados entram no agregado.','', 'Critério de colapso R4−R3≥1 ou não finitude é distinto de deterioração tardia R6. Se o controle não atende ao critério, não se reivindica cura. Sem teste final independente, benchmark de coding, prova de pensamento latente/colapso semântico ou GPU/VRAM; adaptação reduzida dos componentes, não reprodução integral do paper. Quatro seeds emparelhadas, estatística descritiva, sem p-valores ou imputação.','', '[Dados completos](aggregate.json) · [Auditorias](checkpoint_audits.json) · [Revisor cego](BLIND_VERDICT.md)']
 (out/'README.md').write_text('\n'.join(L)+'\n');import shutil;shutil.copyfile(Path(__file__),out/'aggregate_r21.py');(out/'FINAL_STAGE_SHA256.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='FINAL_STAGE_SHA256.txt'));print('R21 stage',out,'files',len(list(out.iterdir())), 'manifest',sha(out/'FINAL_STAGE_SHA256.txt'))
if __name__=='__main__':main()
