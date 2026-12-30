"""R18 fresh matched objective-only K3 trajectory language model.
Story-local windows; train-only sampler; heldout validation byte BPC and fixed
unrestricted next-word continuation. No raw story or generated output logged.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random,resource,sys,time,re,unicodedata
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
LANG=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LANG));sys.path.insert(0,str(LANG.parent/'bench'))
import screen_architecture as screen
import train_language_sanity as common
sys.path.insert(0,str(LANG.parent/'arch'))
from hexode_trajectory_mixture import NAMES,K,objective_terms,mixture_log_probs,diagnostics
V=260;T=64;B=8;STEPS=1200;SEED=912;LR=.003;POINTS=(0,100,200,300,600,900,1200);VAL_WINDOWS=240;WORD_TASKS=128

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):common.json_write(p,obj)
def story_bytes(a,o,i):return bytes(a[int(o[i]):int(o[i+1])].astype(np.uint8))
def norm(b):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',b.decode('ascii')).casefold())).encode('utf8')

def load(data, expected_stats_sha):
 data=Path(data);stats_file=data/'stats.json';stats=read(stats_file);pins={'stats.json':sha(stats_file)};sets={};seen={}
 if pins['stats.json']!=expected_stats_sha or stats.get('public_nongated') is not True or stats.get('ascii_only') is not True or stats.get('final_generated_or_read') is not False or stats.get('byte_vocab')!=V or stats.get('sample_cross_split_exact_overlap')!=0 or stats.get('sample_cross_split_normalized_overlap')!=0:raise ValueError('new corpus manifest/split/provenance drift')
 for split in ('train','dev'):
  path=data/f'{split}.npy';op=data/f'{split}_offsets.npy';pins[path.name]=sha(path);pins[op.name]=sha(op);a=np.load(path,mmap_mode='r',allow_pickle=False);o=np.load(op,allow_pickle=False);st=stats['splits'][split]
  if a.ndim!=1 or a.dtype!=np.uint16 or not a.size or a.max()>127 or o.ndim!=1 or o.dtype!=np.int64 or len(o)<2 or int(o[0])!=0 or int(o[-1])!=len(a) or np.any(np.diff(o)<T+1):raise ValueError('invalid ASCII/story-local arrays')
  if pins[path.name]!=st['data_sha256'] or pins[op.name]!=st['offsets_sha256'] or len(o)-1!=st['retained_stories'] or len(a)!=st['stored_raw_tokens'] or len(a)!=st['ascii_characters'] or len(o)-1!=st['eligible_context64_stories'] or int(np.sum(np.diff(o)-T))!=st['eligible_context64_window_starts']:raise ValueError('declared dataset hash/count drift')
  raw=[];normalized=[];rawset=set();normset=set()
  for i in range(len(o)-1):
   b=story_bytes(a,o,i);rh=hashlib.sha256(b).hexdigest();nh=hashlib.sha256(norm(b)).hexdigest()
   if rh in rawset or nh in normset:raise ValueError('within-split exact or normalized duplicate')
   raw.append(rh);normalized.append(nh);rawset.add(rh);normset.add(nh)
  if hashlib.sha256('\n'.join(raw).encode()).hexdigest()!=st['ordered_raw_story_digest'] or hashlib.sha256('\n'.join(normalized).encode()).hexdigest()!=st['ordered_normalized_story_digest']:raise ValueError('ordered raw/normalized story digest drift')
  seen[split]=(rawset,normset);sets[split]=(a,o)
 if any(seen['train'][i]&seen['dev'][i] for i in (0,1)):raise ValueError('train/dev exact or normalized story overlap')
 p=data/'dev_windows.npy';pins[p.name]=sha(p);starts=np.load(p,allow_pickle=False);o=sets['dev'][1];fixed=stats['fixed_dev_windows'];rng=random.Random(925401);regen=np.asarray([rng.randrange(int(x),int(y)-T) for x,y in zip(o[:-1],o[1:])],dtype=np.int64)
 if fixed['seed']!=925401 or fixed['context']!=T or fixed['n']!=VAL_WINDOWS or fixed['target_characters']!=VAL_WINDOWS*T or fixed['sha256']!=pins[p.name] or starts.dtype!=np.int64 or starts.shape!=(VAL_WINDOWS,) or not np.array_equal(starts,regen) or np.any(starts<o[:-1]) or np.any(starts+T+1>o[1:]):raise ValueError('fixed validation window drift')
 val=np.column_stack((np.arange(VAL_WINDOWS,dtype=np.int64),starts-o[:-1]));return sets,pins,val

def windows(o,n,seed,tag):
 rng=np.random.default_rng(np.random.SeedSequence([seed,tag]));out=[];m=len(o)-1
 for _ in range(n):
  story=int(rng.integers(m));length=int(o[story+1])-int(o[story]);local=int(rng.integers(length-T));out.append((story,local))
 return np.asarray(out,dtype=np.int64)

def batch(a,o,selection):
 x=np.empty((len(selection),T),dtype=np.int64);y=x.copy()
 for j,(story,local) in enumerate(selection):
  start=int(o[int(story)])+int(local);end=start+T+1
  if local<0 or end>int(o[int(story)+1]):raise ValueError('window crosses story boundary')
  z=a[start:end];x[j]=z[:-1];y[j]=z[1:]
 return torch.from_numpy(x),torch.from_numpy(y)

def advance(state,selection,x,y,seen):
 h=hashlib.sha256();h.update(bytes.fromhex(state['digest']));h.update(np.asarray(selection,dtype='<i8').tobytes());h.update(x.numpy().astype('<i8',copy=False).tobytes());h.update(y.numpy().astype('<i8',copy=False).tobytes());state['digest']=h.hexdigest();state['updates']+=1;state['ascii_labels']+=int(y.numel());seen.update(map(tuple,selection.tolist()));state['unique_windows']=len(seen)

def dry(a,o,selection):
 state={'digest':'00'*32,'updates':0,'ascii_labels':0,'unique_windows':0};seen=set();out={}
 for step in range(STEPS):
  sel=selection[step*B:(step+1)*B];x,y=batch(a,o,sel);advance(state,sel,x,y,seen)
  if step+1 in POINTS:out[str(step+1)]=dict(state)
 return out

def isalpha(i):return 65<=i<=90 or 97<=i<=122

def word_tasks(a,o):
 # Fixed local validation positions with >=64 prior bytes, ASCII alphabetic
 # word starts after space, bounded full word of <=12 letters and a delimiter.
 candidates=[]
 for story in range(len(o)-1):
  b=story_bytes(a,o,story)
  for j in range(T,len(b)-1):
   if b[j-1]!=32 or not isalpha(b[j]):continue
   k=j+1
   while k<len(b) and isalpha(b[k]) and k-j<=12:k+=1
   if k<len(b) and 1<=k-j<=12 and not isalpha(b[k]):candidates.append((story,j,k))
 if len(candidates)<WORD_TASKS:raise ValueError('insufficient fixed word tasks')
 rng=np.random.default_rng(np.random.SeedSequence([SEED,883]));idx=rng.permutation(len(candidates))[:WORD_TASKS];out=[candidates[int(i)] for i in idx];return out

def digest_val(a,o,sel,words):
 h=hashlib.sha256()
 for j in range(0,len(sel),B):
  x,y=batch(a,o,sel[j:j+B]);h.update(x.numpy().tobytes());h.update(y.numpy().tobytes())
 for story,start,end in words:
  b=story_bytes(a,o,story);h.update(np.asarray([start,end],dtype='<i8').tobytes());h.update(b[start-T:end])
 return h.hexdigest()

def baselines(a,o):
 byte=np.bincount(a.astype(np.int64),minlength=V);word=Counter()
 for i in range(len(o)-1):
  b=story_bytes(a,o,i);j=1
  while j<len(b):
   if b[j-1]==32 and isalpha(b[j]):
    k=j+1
    while k<len(b) and isalpha(b[k]):k+=1
    if 1<=k-j<=12:word[b[j:k]]+=1
    j=k
   else:j+=1
 most=min(word,key=lambda q:(-word[q],q)) if word else b'';return int(byte.argmax()),most

@torch.inference_mode()
def evaluate(model,a,o,sel,words,majority_byte,majority_word,free=True):
 model.eval();n=0;correct=0;nll=0.;base=0
 for i in range(0,len(sel),B):
  x,y=batch(a,o,sel[i:i+B]);logits=mixture_log_probs(model(x));prefix=x.clone();prefix[:,32:]=256
  isolated=mixture_log_probs(model(prefix))
  if not torch.allclose(logits[:,31],isolated[:,31],atol=1e-5,rtol=1e-4):raise ValueError('noncausal validation prefix logits')
  loss=F.nll_loss(logits.reshape(-1,V),y.reshape(-1),reduction='sum');nll+=float(loss);n+=int(y.numel());correct+=int((logits.argmax(-1)==y).sum());base+=int((y==majority_byte).sum())
 wr=0;first=0;term=0;wbase=0
 if free:
  # Run fixed known prompt only; evaluator uses target word to compare, never input.
  for story,start,end in words:
   story=story_bytes(a,o,story);seq=list(story[start-T:start]);gold=story[start:end];out=[];stopped=False
   for _ in range(13):
    token=int(mixture_log_probs(model(torch.tensor([seq[-T:]],dtype=torch.long)))[0,-1].argmax());
    if token>=128:break
    if not isalpha(token):stopped=True;break
    out.append(token);seq.append(token)
   wr+=int(stopped and bytes(out)==gold);first+=int(bool(out) and out[0]==gold[0]);term+=int(stopped);wbase+=int(majority_word==gold)
 return dict(ascii_labels=n,next_byte_correct=correct,next_byte_accuracy=correct/n,majority_byte_accuracy=base/n,nll_nats=nll/n,bpc=nll/n/math.log(2),word_n=len(words) if free else 0,word_exact=wr,word_first_byte_correct=first,word_terminated=term,word_majority_exact=wbase,word_exact_accuracy=wr/len(words) if free and words else None,word_majority_accuracy=wbase/len(words) if free and words else None,word_sample_policy='128 fixed seeded word boundary tasks from heldout author-disjoint chunks, not IID; exact lexical continuation may have multiple valid alternatives')

def source_pins(a):
 files={'trainer':Path(__file__),'trainer_test':Path(__file__).with_name('test_r18_trajectory_pair.py'),'original_trainer':Path(__file__).with_name('train_tinystories.py'),'original_trainer_test':Path(__file__).with_name('test_tinystories.py'),'r16_trainer':Path(__file__).with_name('train_tinystories_replication.py'),'r16_trainer_test':Path(__file__).with_name('test_tinystories_replication.py'),'r17_fresh_trainer':Path(__file__).with_name('train_r17_fresh_pair.py'),'r17_fresh_test':Path(__file__).with_name('test_r17_fresh_pair.py'),'replication_launcher':LANG.parents[1]/'r18/mixture/run_pair.py','replication_protocol':LANG.parents[1]/'r18/mixture/PROTOCOL.md','dataset_source':a.dataset_source,'dataset_converter':a.dataset_converter,'dataset_test':a.dataset_test,'common_language_trainer':LANG/'train_language_sanity.py'};out={k:sha(p) for k,p in files.items()};out['common']=screen.canonical_sources();out['candidate']=screen.candidate_hashes(SimpleNamespace(module=a.module,candidate_test=a.candidate_test,dependency=a.dependency));return out

def build(a):return common.build(a)

def main():
 p=argparse.ArgumentParser();p.add_argument('--name',required=True,choices=NAMES);p.add_argument('--seed',type=int,required=True,choices=(913,914,915,916));p.add_argument('--module',type=Path);p.add_argument('--candidate-test',type=Path);p.add_argument('--dependency',type=Path,action='append',default=[])
 for k in ('data','dataset-source','dataset-converter','dataset-test','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--manifest-sha',required=True);p.add_argument('--approval',type=Path);p.add_argument('--propose-only',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
 if str(torch.__version__)!='2.16.0+cpu':raise ValueError('torch pin')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 sources=source_pins(a);sets,pins,val=load(a.data,a.manifest_sha);train,to=sets['train'];dev,do=sets['dev'];draws=windows(to,STEPS*B,a.seed,11);wt=word_tasks(dev,do);expected=dry(train,to,draws);vd=digest_val(dev,do,val,wt);majority_byte,majority_word=baselines(train,to);model=build(a);params=sum(x.numel() for x in model.parameters() if x.requires_grad);init=common.init_digest(model)
 if params!=250096:raise ValueError('parameter budget')
 cfg=dict(name=a.name,scope='R18 K3 shared graph paired mean CE versus mixture NLL',source_pins=sources,data_hashes=pins,train_stories=len(to)-1,dev_stories=len(do)-1,train_ascii_bytes=len(train),dev_ascii_bytes=len(dev),validation_digest=vd,validation_windows=VAL_WINDOWS,validation_policy='fixed one window per heldout author-disjoint document chunk seed925401',word_tasks=WORD_TASKS,python=sys.version,numpy=np.__version__,seed=a.seed,steps=STEPS,batch=B,context=T,params=params,initialization_digest=init,model_config=model.config,objective='mean trajectory CE' if a.name==NAMES[0] else 'NLL arithmetic probability mixture',evaluation_distribution='arithmetic mean probabilities over K=3 paths, FP32 logsumexp',trajectories=K,matched_path_labels=STEPS*B*T*K,sampler=expected,lr=LR,torch=str(torch.__version__))
 gate=dict(approved=False,**cfg)
 if a.propose_only:write(a.out,gate);print(a.name,params,init,'proposal only');return
 if a.approval is None:raise ValueError('independent task gate required')
 gate['approved']=True
 if read(a.approval)!=gate:raise ValueError('gate mismatch')
 rev=sha(a.approval);cfg['review_sha256']=rev;run=a.out/a.name;run.mkdir(parents=True,exist_ok=True);cp=run/'checkpoint.pt';
 if (run/'report.json').exists():raise FileExistsError('terminal report exists')
 opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01);state={'digest':'00'*32,'updates':0,'ascii_labels':0,'unique_windows':0};seen=set();trace=[];start=0
 if a.resume:
  ck=torch.load(cp,map_location='cpu',weights_only=True)
  if ck['config']!=cfg:raise ValueError('resume config drift')
  model.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng']);state=ck['state'];seen=set(map(tuple,ck['unique']));trace=ck['trace'];start=ck['step'];
  if start not in POINTS or start==0 or state!=expected[str(start)] or seen!=set(map(tuple,draws[:start*B].tolist())) or [x['step'] for x in trace]!=[x for x in POINTS if x<=start]:raise ValueError('resume digest/count mismatch')
 elif cp.exists():raise FileExistsError(cp)
 else:trace.append(dict(step=0,dev=evaluate(model,dev,do,val,wt,majority_byte,majority_word)));print(json.dumps(trace[-1],allow_nan=False),flush=True)
 began=time.perf_counter();prior_elapsed=float(ck['elapsed_seconds']) if a.resume else 0.;prior_rss=float(ck['peak_process_rss_mib']) if a.resume else 0.
 if not all(math.isfinite(x) and x>=0 for x in (prior_elapsed,prior_rss)):raise ValueError('invalid resume cost')
 for step in range(start,STEPS):
  sel=draws[step*B:(step+1)*B];x,y=batch(train,to,sel);advance(state,sel,x,y,seen);model.train();opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=screen.lr_schedule(step,STEPS,LR);mean_loss,mix_loss,lp,gold=objective_terms(model(x),y);loss=mean_loss if a.name==NAMES[0] else mix_loss
  train_diag=None
  if step+1 in POINTS:
   train_diag=dict(diagnostics(lp.detach(),gold.detach()),mean_ce_nats=float(mean_loss.detach()),mixture_nll_nats=float(mix_loss.detach()),scope='current train minibatch pre-update; descriptive diagnostic, not validation');
   if not all(math.isfinite(z) for k,z in train_diag.items() if k!='scope'):raise ValueError('nonfinite train diagnostics')
  if not torch.isfinite(loss):raise ValueError('nonfinite loss')
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step+1 in POINTS:
   if state!=expected[str(step+1)]:raise ValueError('actual sampler mismatch')
   trace.append(dict(step=step+1,dev=evaluate(model,dev,do,val,wt,majority_byte,majority_word),actual_budget=dict(state),train_diagnostics=train_diag));print(json.dumps(trace[-1],allow_nan=False),flush=True)
   tmp=cp.with_suffix('.tmp');torch.save(dict(config=cfg,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,state=state,unique=sorted(seen),elapsed_seconds=prior_elapsed+time.perf_counter()-began,peak_process_rss_mib=max(prior_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),tmp);tmp.replace(cp)
 if source_pins(a)!=sources or load(a.data,a.manifest_sha)[1]!=pins or sha(a.approval)!=rev or state!=expected[str(STEPS)]:raise ValueError('terminal source/data/marker drift')
 write(run/'report.json',dict(config=cfg,trace=trace,actual_train_budget=state,source_data_rechecked=True,train_seconds=prior_elapsed+time.perf_counter()-began,peak_process_rss_mib=max(prior_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),analytic_fp32_bytes=dict(parameters=4*params,gradients=4*params,adam_m_v=8*params,subtotal=16*params),gpu_vram_measured=False,note='ASCII-normalized public-domain English prose, author-disjoint heldout, no pretraining. Both arms evaluate the same arithmetic probability mixture. BPC raw byte mixture NLL full V260; no PAD/EOS/BOS. K3 matched path compute, not iso-cost relative to R17. Word exact fixed heldout continuations, not reasoning or general writing. No raw outputs or final. Shared CPU time descriptive.'))
if __name__=='__main__':main()
