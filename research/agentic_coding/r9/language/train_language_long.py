"""Fixed longer 1200-update word-level synthetic basic-language sanity, no code/real/final dataset.
Full-vocabulary next-token LM CE over prompt+target+EOS, no target weighting.
Independent per-arm source/data/sampler/initialization approval required.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random,resource,sys,time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter,defaultdict
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'bench'))
import screen_architecture as screen
V=260;PAD=256;BOS=257;EOS=258;SEP=259
SEED=901;STEPS=1200;BATCH=8;CONTEXT=64;POINTS=(0,100,200,300,600,900,1200);FREE_PER_TASK=8;LR=.003

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def json_write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def init_digest(model):return screen.initialization_digest(model)
def validate_record(r):
 required={'prompt_tokens','target_tokens','choices','correct_index','tier','task','template_regime'}
 if not required<=set(r) or not isinstance(r['task'],str) or not isinstance(r['tier'],str) or r['template_regime'] not in ('familiar','withheld'):raise ValueError('record schema')
 prompt=r['prompt_tokens'];target=r['target_tokens'];choices=r['choices'];idx=r['correct_index']
 if not isinstance(prompt,list) or not isinstance(target,list) or not prompt or not target or not all(type(x) is int and 0<=x<V for x in prompt+target):raise ValueError('invalid token ids')
 if prompt[0]!=BOS or any(x in (PAD,BOS,EOS) for x in prompt[1:]) or any(x>=PAD for x in target):raise ValueError('invalid special token policy')
 if len(prompt)+len(target)>CONTEXT or len(target)>8:raise ValueError('context or target limit')
 if not isinstance(choices,list) or len(set(choices))!=len(choices) or len(choices)<2 or not all(type(x) is int and 0<=x<PAD for x in choices) or type(idx) is not int or not 0<=idx<len(choices) or choices[idx]!=target[0]:raise ValueError('invalid first-token options')
 return r

def load(data):
 pins={};rows={};stats=read(Path(data)/'stats.json');vocab=read(Path(data)/'vocab.json');pins['stats.json']=sha(Path(data)/'stats.json');pins['vocab.json']=sha(Path(data)/'vocab.json')
 if stats.get('vocab_size')!=V or stats.get('context')!=CONTEXT or stats.get('final_generated') is not False or len(vocab.get('id_to_token',[]))!=V:raise ValueError('dataset stats/vocab identity')
 for split in ('train','dev'):
  p=Path(data)/f'{split}.jsonl';pins[p.name]=sha(p);a=[validate_record(json.loads(l)) for l in p.read_text().splitlines() if l];
  if not a or len(a)!=stats['counts'][split]['records']:raise ValueError('empty or count drift')
  npy=Path(data)/f'{split}.npy';pins[npy.name]=sha(npy);arr=np.load(npy,allow_pickle=False)
  if arr.shape!=(len(a),CONTEXT+1) or arr.dtype!=np.uint16:raise ValueError('dataset array shape')
  for i,r in enumerate(a):
   seq=[*r['prompt_tokens'],*r['target_tokens'],EOS]
   if r.get('all_tokens')!=seq or arr[i,:len(seq)].tolist()!=seq or not np.all(arr[i,len(seq):]==PAD):raise ValueError('JSONL/NPY mismatch')
  seen=set()
  for r in a:
   key=tuple(r['prompt_tokens'])
   if key in seen:raise ValueError('duplicate visible prompt')
   seen.add(key)
  rows[split]=a
 if {tuple(r['prompt_tokens']) for r in rows['train']}&{tuple(r['prompt_tokens']) for r in rows['dev']}:raise ValueError('prompt leakage')
 tasks=sorted({r['task'] for r in rows['train']});
 if len(tasks)!=4 or set(tasks)!={r['task'] for r in rows['dev']}:raise ValueError('expected four common tasks')
 for split in ('train','dev'):
  if min(Counter(r['task'] for r in rows[split]).values())<FREE_PER_TASK:raise ValueError('insufficient task rows')
 if stats.get('file_sha256')!={k:v for k,v in pins.items() if k!='stats.json'}:raise ValueError('dataset declared hash drift')
 return rows,tasks,pins

def make_batch(rows,ix):
 seq=[[*rows[int(i)]['prompt_tokens'],*rows[int(i)]['target_tokens'],EOS] for i in ix];x=torch.full((len(ix),CONTEXT),PAD,dtype=torch.long);y=x.clone();valid=torch.zeros_like(x,dtype=torch.bool);target=valid.clone()
 for j,(i,q) in enumerate(zip(ix,seq)):
  n=len(q)-1;start=len(rows[int(i)]['prompt_tokens'])-1
  x[j,:n]=torch.tensor(q[:-1]);y[j,:n]=torch.tensor(q[1:]);valid[j,:n]=True;target[j,start:start+len(rows[int(i)]['target_tokens'])]=True
 if torch.any(target&~valid) or not valid.any():raise ValueError('bad masks')
 return x,y,valid,target

def train_draws(rows,tasks):
 pools={t:np.array([i for i,r in enumerate(rows) if r['task']==t],dtype=np.int64) for t in tasks};rng=np.random.default_rng(np.random.SeedSequence([SEED,771]));out=[]
 for _ in range(STEPS):
  order=rng.permutation(np.repeat(np.arange(len(tasks)),BATCH//len(tasks)))
  out.append([int(rng.choice(pools[tasks[int(t)]])) for t in order])
 return np.asarray(out,dtype=np.int64)

def budget_zero():return dict(digest='00'*32,valid_next_tokens=0,target_tokens=0,processed_positions=0,task_draws={},unique_records=0),set()
def budget_add(rows,ix,tensors,state,unique):
 x,y,mask,tar=tensors;h=hashlib.sha256();h.update(bytes.fromhex(state['digest']));h.update(np.asarray(ix,dtype='<i8').tobytes())
 for q in (x,y,mask,tar):h.update(q.numpy().tobytes())
 state['digest']=h.hexdigest();state['valid_next_tokens']+=int(mask.sum());state['target_tokens']+=int(tar.sum());state['processed_positions']+=int(x.numel());c=Counter(state['task_draws']);c.update(rows[int(j)]['task'] for j in ix);state['task_draws']=dict(sorted(c.items()));unique.update(map(int,ix));state['unique_records']=len(unique)

def dry(rows,draws):
 state,unique=budget_zero();out={}
 for i,ix in enumerate(draws,1):
  budget_add(rows,ix,make_batch(rows,ix),state,unique)
  if i in POINTS:out[str(i)]=json.loads(json.dumps(state))
 return out

def majority(rows,tasks):
 out={}
 for t in tasks:
  c=Counter(r['target_tokens'][0] for r in rows if r['task']==t);out[t]=dict(c)
 return out

def ce(logits,labels,mask):return F.cross_entropy(logits[mask],labels[mask])

def eval_stats():return dict(n=0,next_correct=0,forced_correct=0,majority_correct=0,forced_frequency_correct=0,chance_sum=0.,target_ce_sum=0.,target_n=0,all_ce_sum=0.,all_n=0,free_n=0,free_exact=0,free_eos=0)
def finish_stats(d):
 q=dict(d)
 for k,num,den in [('next_accuracy','next_correct','n'),('forced_accuracy','forced_correct','n'),('majority_accuracy','majority_correct','n'),('forced_frequency_accuracy','forced_frequency_correct','n'),('uniform_choice_chance','chance_sum','n'),('target_ce','target_ce_sum','target_n'),('all_token_ce','all_ce_sum','all_n'),('free_exact_accuracy','free_exact','free_n'),('free_eos_accuracy','free_eos','free_n')]:q[k]=q[num]/q[den] if q[den] else None
 return q

@torch.inference_mode()
def evaluate(model,rows,tasks,train_freq,free=True):
 model.eval();groups=defaultdict(eval_stats);all_group=groups['all']
 for start in range(0,len(rows),BATCH):
  ix=list(range(start,min(start+BATCH,len(rows))));x,y,valid,target=make_batch(rows,ix);logits=model(x);prompt_only=x.clone();positions=[len(rows[i]['prompt_tokens'])-1 for i in ix]
  for j,pos in enumerate(positions):prompt_only[j,pos+1:]=PAD
  prefix_logits=model(prompt_only);batch_idx=torch.arange(len(ix));pos_idx=torch.tensor(positions)
  if not torch.allclose(logits[batch_idx,pos_idx],prefix_logits[batch_idx,pos_idx],atol=1e-5,rtol=1e-4):raise ValueError('noncausal first-target logits')
  loss=F.cross_entropy(logits.reshape(-1,V),y.reshape(-1),reduction='none').reshape_as(y)
  for j,i in enumerate(ix):
   r=rows[i];pos=len(r['prompt_tokens'])-1;z=prefix_logits[j,pos];guess=int(z.argmax());choices=r['choices'];forced=choices[int(z[choices].argmax())];gold=r['target_tokens'][0];freq=train_freq[r['task']];maj=min(freq,key=lambda k:(-freq[k],k));forced_freq=min(choices,key=lambda k:(-freq.get(k,0),k))
   for q in (all_group,groups['task/'+r['task']],groups['tier/'+r['task']+'/'+r['tier']],groups['template/'+r['template_regime']]):
    q['n']+=1;q['next_correct']+=int(guess==gold);q['forced_correct']+=int(forced==gold);q['majority_correct']+=int(maj==gold);q['forced_frequency_correct']+=int(forced_freq==gold);q['chance_sum']+=1/len(choices);q['all_ce_sum']+=float(loss[j][valid[j]].sum());q['all_n']+=int(valid[j].sum());q['target_ce_sum']+=float(loss[j][target[j]].sum());q['target_n']+=int(target[j].sum())
 if free:
  indices=[]
  for task in tasks:indices.extend([i for i,r in enumerate(rows) if r['task']==task][:FREE_PER_TASK])
  for i in indices:
   r=rows[i];seq=list(r['prompt_tokens']);gen=[];stop=False
   for _ in range(min(10,CONTEXT-len(seq)+1)):
    z=model(torch.tensor([seq],dtype=torch.long))[0,-1];v=int(z.argmax());
    if v==EOS:stop=True;break
    if v>=PAD or len(seq)>=CONTEXT:break
    gen.append(v);seq.append(v)
   for q in (all_group,groups['task/'+r['task']],groups['tier/'+r['task']+'/'+r['tier']],groups['template/'+r['template_regime']]):q['free_n']+=1;q['free_exact']+=int(stop and gen==r['target_tokens']);q['free_eos']+=int(stop)
 return {k:finish_stats(v) for k,v in sorted(groups.items())}

def source_pins(a):
 files={'trainer':Path(__file__),'trainer_test':Path(__file__).with_name('test_language_long.py'),'short_trainer':Path(__file__).with_name('train_language_sanity.py'),'short_test':Path(__file__).with_name('test_language_sanity.py'),'long_protocol':Path(__file__).with_name('LONGER_SANITY_PROPOSAL.md'),'dataset_source':a.dataset_source,'dataset_test':a.dataset_test};out={k:sha(p) for k,p in files.items()};out['common']=screen.canonical_sources();out['candidate']=screen.candidate_hashes(SimpleNamespace(module=a.module,candidate_test=a.candidate_test,dependency=a.dependency));return out

def build(a):
 # Same reviewed external builders; only vocabulary semantics and context differ.
 if a.module is None:return screen.r7.build_model(a.name,V,target_params=250000,max_seq_len=CONTEXT)
 import importlib.util
 path=a.module.resolve();spec=importlib.util.spec_from_file_location('language_candidate_'+sha(path)[:16],path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;sys.path.insert(0,str(path.parent));spec.loader.exec_module(m);return m.build_model(a.name,V,250000,CONTEXT)
def setup():
 if str(torch.__version__)!='2.7.1+cpu':raise ValueError('CPU torch version drift')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)

def main():
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--module',type=Path);p.add_argument('--candidate-test',type=Path);p.add_argument('--dependency',type=Path,action='append',default=[])
 for k in ('data','dataset-source','dataset-test','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--approval',type=Path);p.add_argument('--propose-only',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args();setup();sources=source_pins(a);sets,tasks,pins=load(a.data);draws=train_draws(sets['train'],tasks);expected=dry(sets['train'],draws);model=build(a);params=sum(q.numel() for q in model.parameters() if q.requires_grad);initial=init_digest(model)
 if abs(params/250000-1)>.01:raise ValueError('matched parameter budget')
 config=dict(name=a.name,scope='R10 longer 1200 fresh word-level synthetic language sanity only',source_pins=sources,data_hashes=pins,n_train=len(sets['train']),n_dev=len(sets['dev']),tasks=tasks,seed=SEED,steps=STEPS,batch=BATCH,context=CONTEXT,params=params,initialization_digest=initial,model_config=model.config,objective='full vocabulary LM next-token CE excluding PAD; EOS included; no target weighting',sampler=expected,lr=LR,torch=str(torch.__version__))
 gate=dict(approved=False,**config)
 if a.propose_only:json_write(a.out,gate);print(a.name,params,initial,'proposal only');return
 if a.approval is None:raise ValueError('independent task gate required')
 gate['approved']=True
 if read(a.approval)!=gate:raise ValueError('approval mismatch')
 review=sha(a.approval);run=a.out/a.name;run.mkdir(parents=True,exist_ok=True);cp=run/'checkpoint.pt';config['review_sha256']=review;opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01);maj=majority(sets['train'],tasks);trace=[];start=0;state,unique=budget_zero()
 if a.resume:
  ck=torch.load(cp,map_location='cpu',weights_only=True)
  if ck['config']!=config:raise ValueError('resume config drift')
  model.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng']);start=ck['step'];trace=ck['trace'];state=ck['budget'];unique=set(ck['unique_records'])
  if start not in POINTS or start==0 or state!=expected[str(start)] or unique!=set(map(int,draws[:start].ravel())) or state['unique_records']!=len(unique) or [x['step'] for x in trace]!=[x for x in POINTS if x<=start]:raise ValueError('resume matched budget drift')
 elif cp.exists():raise FileExistsError(cp)
 else:
  trace.append({'step':0,'dev':evaluate(model,sets['dev'],tasks,maj)});print(json.dumps(trace[-1],allow_nan=False),flush=True)
 began=time.perf_counter()
 for step in range(start,STEPS):
  model.train();ix=draws[step];x,y,valid,target=make_batch(sets['train'],ix);budget_add(sets['train'],ix,(x,y,valid,target),state,unique);opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=screen.lr_schedule(step,STEPS,LR);loss=ce(model(x),y,valid)
  if not torch.isfinite(loss):raise ValueError('nonfinite train loss')
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step+1 in POINTS:
   if state!=expected[str(step+1)]:raise ValueError('actual training budget mismatch')
   point={'step':step+1,'dev':evaluate(model,sets['dev'],tasks,maj),'matched_train_budget':json.loads(json.dumps(state))};trace.append(point);print(json.dumps(point,allow_nan=False),flush=True)
   temp=cp.with_suffix('.tmp');torch.save(dict(config=config,step=step+1,trace=trace,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),budget=state,unique_records=sorted(unique)),temp);temp.replace(cp)
 if state!=expected[str(STEPS)] or source_pins(a)!=sources or load(a.data)[2]!=pins or sha(a.approval)!=review:raise ValueError('terminal source/data/review drift')
 json_write(run/'report.json',dict(config=config,trace=trace,actual_train_budget=state,source_data_rechecked=True,train_seconds=time.perf_counter()-began,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,note='Fresh 1200-step run with LR schedule stretched from scratch (not continuation or isolated step-only ablation). Synthetic word-level grammar sanity, not natural corpus/real language understanding, no raw outputs/final. Target CE excludes EOS (all-token CE includes it). Forced vs unrestricted separate; fixed choice-frequency baseline and familiar/withheld template split. Shared CPU times descriptive.'))
if __name__=='__main__':main()
