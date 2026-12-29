"""Fixed aggregate latent diversity diagnostic, not ranking or training.
Only prompt-only DEV inputs, same fixed 32 per task, masks; no output examples.
Require independently approved exact source/model checkpoint/report/task markers.
"""
from __future__ import annotations
import argparse,hashlib,json,random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import screen_architecture as s
SEED=918701
N=32
NAMES=('lfm_h_consensus','lfm_h_mean')
TASKS=('real_packed','workflow_code')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def task_rows(data,task):
    rows=data['dev']; ix=np.random.default_rng(np.random.SeedSequence([SEED,701 if task=='real_packed' else 401])).permutation(len(rows))[:N]
    out=[list(rows[i].tokens) if task=='real_packed' else [257,*rows[i]['prompt'].encode('utf8')] for i in ix]
    if len(out)!=N or any(len(x)>s.TASKS[task]['context'] or x[0]!=257 or any(not 0<=v<=255 for v in x[1:]) for x in out):raise ValueError('visible prefix drift')
    # Digest exact input lengths/tokens, not record IDs or target metadata.
    h=hashlib.sha256()
    for r in out:h.update(np.asarray([len(r),*r],dtype='<u2').tobytes())
    return out,h.hexdigest()

def combine(parts):
    if not parts or any(x.keys()!=parts[0].keys() for x in parts):raise ValueError('diagnostic aggregate schema drift')
    if any(not np.isfinite(np.asarray(v,dtype=float)).all() for x in parts for v in x.values()):raise ValueError('nonfinite diagnostic')
    n=sum(x['positions'] for x in parts);out={'positions':n};keys=parts[0].keys()
    if n<=0 or any(x['positions']<=0 for x in parts):raise ValueError('empty diagnostic counts')
    for k in keys:
        if k=='positions':continue
        if k=='zero_energy_positions':out[k]=sum(x[k] for x in parts);continue
        if isinstance(parts[0][k],list):
            mat=np.asarray([x[k] for x in parts]);weights=np.asarray([x['positions'] for x in parts]);out[k]=(np.sqrt(np.average(mat**2,axis=0,weights=weights)) if k=='branch_rms_energy' else np.average(mat,axis=0,weights=weights)).tolist()
        else:out[k]=sum(x[k]*x['positions'] for x in parts)/n
    if any(not np.isfinite(np.asarray(v,dtype=float)).all() for v in out.values()):raise ValueError('nonfinite aggregate')
    return out

@torch.inference_mode()
def diagnostics(model,rows):
    model.eval();parts=[];padded=0
    for start in range(0,len(rows),8):
        chunk=rows[start:start+8];l=max(map(len,chunk));x=torch.full((len(chunk),l),256,dtype=torch.long);mask=torch.zeros_like(x,dtype=torch.bool)
        for i,row in enumerate(chunk):x[i,:len(row)]=torch.tensor(row);mask[i,:len(row)]=True
        h=model.pre_norm(model.emb(x));parts.append(model.unit.diagnostic(h,mask));padded+=int((~mask).sum())
    ans=combine(parts);ans['padding_excluded']=padded
    if ans['positions']!=sum(map(len,rows)):raise ValueError('position accounting')
    return ans

def prepare(a):
    root=Path(__file__).resolve().parents[1];arch=root/'arch';module=arch/'lfm_h_parallel.py';test=arch/'test_lfm_h_parallel.py';deps=[arch/n for n in ('lfm_spinor.py','lfm3_reference.py','delta_spinor.py')]
    sources=s.canonical_sources();data={};meta={};models={};
    for task in TASKS:
        d,hashes,dry=s.prepare_task(SimpleNamespace(task=task,real_data=a.real_data,classical_marker=a.classical_marker,r8_neural_marker=a.r8_neural_marker,workflow_data=a.workflow_data,code_data=a.code_data));rows,digest=task_rows(d,task);data[task]=rows;meta[task]={'data_hashes':hashes,'visible_input_digest':digest,'n':N,'visible_positions':sum(map(len,rows))}
        for name in NAMES:
            seed=s.TASKS[task]['seed'];end=s.TASKS[task]['steps'];run=a.results/f'{task}-{name}-250000-s{seed}';rp=run/'report.json';cp=run/'checkpoint.pt';g=a.gates/f'{name}-{task}.json';ar=SimpleNamespace(name=name,task=task,module=module,candidate_test=test,dependency=deps,approval=g);cand=s.candidate_hashes(ar);params,init,review=s.gate(ar,sources,cand,hashes,dry);report=read(rp);cfg=report['config'];trace=report['trace'][-1];expected=dry[str(end)]
            if cfg['candidate']!=cand or cfg['sources']!=sources or cfg['data_hashes']!=hashes or cfg['review_sha256']!=review or cfg['initialization_digest']!=init or cfg['params']!=params or report.get('source_data_rechecked') is not True or trace['step']!=end or report['counts']!=expected['counts'] or report['input_digest']!=(expected['input_digest'] if task=='real_packed' else expected['sample_digest']):raise ValueError('terminal provenance drift')
            if task=='real_packed' and report['selection_digest']!=expected['selection_digest']:raise ValueError('terminal real selection drift')
            models[name+'/'+task]=dict(args=ar,config=cfg,checkpoint=cp,report=rp,review=g)
    pins={'diagnostic_source_sha256':sha(__file__),'diagnostic_test_sha256':sha(Path(__file__).with_name('test_lfm_h_diagnostics.py')),'sources':sources,'tasks':meta,'models':{k:{'candidate':v['config']['candidate'],'checkpoint_sha256':sha(v['checkpoint']),'report_sha256':sha(v['report']),'training_review_sha256':sha(v['review'])} for k,v in models.items()}}
    return data,models,pins

def main():
 p=argparse.ArgumentParser()
 for k in ('real-data','classical-marker','r8-neural-marker','workflow-data','code-data','results','gates','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--approval',type=Path);p.add_argument('--propose-only',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 data,models,pins=prepare(a)
 gate=dict(approved=False,scope='R9 LFM-H fixed visible DEV aggregate latent diagnostics only',**pins)
 if a.propose_only:
  s.json_write(a.out,gate);print('proposal only, no inference');return
 if a.approval is None:raise ValueError('independent diagnostic approval required')
 g=read(a.approval);gate['approved']=True
 if g!=gate:raise ValueError('diagnostic gate drift')
 approval_hash=sha(a.approval);reports={}
 for key,m in models.items():
  ar=m['args'];seed=s.TASKS[ar.task]['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=s.build_candidate(ar);cfg=m['config'];
  if s.initialization_digest(model)!=cfg['initialization_digest']:raise ValueError('init drift')
  initial=diagnostics(model,data[ar.task]);ck=torch.load(m['checkpoint'],map_location='cpu',weights_only=True)
  if ck['config']!=cfg or ck['step']!=s.TASKS[ar.task]['steps']:raise ValueError('checkpoint provenance')
  model.load_state_dict(ck['model'],strict=True);trained=diagnostics(model,data[ar.task]);reports[key]={'initial':initial,'terminal':trained}
 _,_,after=prepare(a)
 if after!=pins or sha(a.approval)!=approval_hash:raise ValueError('diagnostic source/data/checkpoint drift')
 s.json_write(a.out,dict(scope=gate['scope'],pins=pins,approval_sha256=approval_hash,aggregate=reports,note='Diagnostic only, same fixed masked DEV visible prefix set per task, no target labels/context or generation, no training/selection; no raw latents or examples. Weights/angles do not measure accuracy or confidence.'))
if __name__=='__main__':main()
