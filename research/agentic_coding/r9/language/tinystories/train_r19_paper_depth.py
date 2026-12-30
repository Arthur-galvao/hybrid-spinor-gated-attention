"""R19 E2-lite depth study, frozen corpus and matched cycle budgets."""
from __future__ import annotations
import argparse,hashlib,json,math,random,resource,sys,time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
LANG=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LANG));sys.path.insert(0,str(LANG.parent/'bench'));sys.path.insert(0,str(LANG.parent/'arch'))
import train_r17_fresh_pair as data_core
import train_language_sanity as common
import screen_architecture as screen
from paper_sphere_loop import NAMES,PARAMS,V,build_model
T=64;B=8;STEPS=1200;LR=.003;POINTS=(0,100,200,300,600,900,1200);SEEDS=(913,914,915,916)
PAPER_SHA='6905849ac57ccbb7e8247cc299cf2cb765a3478cbd11c86762940ae3fe4ff951'
PAPER_COMMIT='0430bbc2ae9c56a2e8de5e0813cb010916cd4782'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,q):common.json_write(p,q)

def depth_schedule(name,seed):
    if name not in NAMES:raise ValueError('name')
    if name in NAMES[:2]:return np.full(STEPS,3,dtype=np.int64)
    a=np.repeat(np.arange(2,5,dtype=np.int64),STEPS//3)
    np.random.default_rng(np.random.SeedSequence([seed,1903])).shuffle(a);return a
def depth_zero():return {'digest':'00'*32,'updates':0,'cycles':0,'histogram':{'2':0,'3':0,'4':0}}
def depth_advance(q,d):
    h=hashlib.sha256(bytes.fromhex(q['digest'])+np.asarray([d],dtype='<i8').tobytes())
    q['digest']=h.hexdigest();q['updates']+=1;q['cycles']+=int(d);q['histogram'][str(int(d))]+=1
def depth_copy(q):return dict(q,histogram=dict(q['histogram']))
def depth_dry(ds):
    q=depth_zero();out={}
    for i,d in enumerate(ds,1):
        depth_advance(q,d)
        if i in POINTS:out[str(i)]=depth_copy(q)
    return out
def shared_init_digest(m):
    h=hashlib.sha256()
    for k,p in sorted(m.state_dict().items()):
        if any(x in k.split('.') for x in ('left','right','down','linear')):continue
        h.update(k.encode()+b'\0');h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
@torch.inference_mode()
def evaluate(model,a,o,sel,depths):
    model.eval();acc={r:dict(labels=0,correct=0,nll=0.,bad_batches=0,diag_rows=[]) for r in depths}
    for j in range(0,len(sel),B):
        x,y=data_core.batch(a,o,sel[j:j+B]);out,diag=model.forward_depths(x,depths,True)
        if 3 in depths:
            alternate=x.clone();alternate[:,32:]=0;z=model(alternate,3)
            if torch.isfinite(out[3]).all() and not torch.allclose(out[3][:,:32],z[:,:32],atol=3e-5,rtol=4e-5):raise ValueError('noncausal validation prefix')
        for r in depths:
            q=acc[r];z=out[r];q['labels']+=int(y.numel());q['diag_rows'].append(diag[r])
            if not diag[r]['finite_state'] or not torch.isfinite(z).all():q['bad_batches']+=1;continue
            ce=F.cross_entropy(z.reshape(-1,V),y.reshape(-1),reduction='sum')
            if not torch.isfinite(ce):q['bad_batches']+=1;continue
            q['nll']+=float(ce);q['correct']+=int((z.argmax(-1)==y).sum())
    result={}
    for r,q in acc.items():
        ds=q.pop('diag_rows');bad=q['bad_batches'];n=q['labels'];finite=bad==0
        dr={}
        for k in ('participation_rank','top_eigen_fraction','mean_angular_step_rad','unit_norm_max_error'):
            vals=[z[k] for z in ds if z[k] is not None]
            dr[k]=(max(vals) if k=='unit_norm_max_error' else sum(vals)/len(vals)) if vals else None
        result[str(r)]=dict(ascii_labels=n,finite=finite,nonfinite_batches=bad,bpc=q['nll']/n/math.log(2) if finite else None,nll_nats=q['nll']/n if finite else None,next_byte_correct=q['correct'] if finite else None,next_byte_accuracy=q['correct']/n if finite else None,diagnostics=dr,finite_state_batches=sum(d['finite_state'] for d in ds),diagnostic_batches=len(ds),diagnostic_scope='unweighted per-batch centered covariance participation rank, top eigen fraction, mean angular core-cycle step; unit error max over batches; None on undefined/nonfinite')
    return result
def source_pins(a):
    here=Path(__file__).resolve();base=LANG.parents[1]
    files={'trainer':here,'trainer_test':here.with_name('test_r19_paper_depth.py'),'data_core':here.with_name('train_r17_fresh_pair.py'),'data_core_test':here.with_name('test_r17_fresh_pair.py'),'architecture':LANG.parent/'arch/paper_sphere_loop.py','architecture_test':LANG.parent/'arch/test_paper_sphere_loop.py','launcher':base/'r19/paper/run_study.py','protocol':base/'r19/paper/PROTOCOL.md','dataset_source':a.dataset_source,'dataset_converter':a.dataset_converter,'dataset_test':a.dataset_test,'common_language_trainer':LANG/'train_language_sanity.py'}
    q={k:sha(p) for k,p in files.items()};q['common']=screen.canonical_sources()
    return q
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',choices=NAMES,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    for k in ('data','dataset-source','dataset-converter','dataset-test','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--manifest-sha',required=True);p.add_argument('--approval',type=Path);p.add_argument('--propose-only',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if str(torch.__version__)!='2.16.0+cpu':raise ValueError('torch pin')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    sources=source_pins(a);sets,pins,val=data_core.load(a.data,a.manifest_sha);train,to=sets['train'];dev,do=sets['dev']
    draws=data_core.windows(to,STEPS*B,a.seed,11);expected=data_core.dry(train,to,draws);vd=data_core.digest_val(dev,do,val,[])
    ds=depth_schedule(a.name,a.seed);de=depth_dry(ds);model=build_model(a.name,a.seed);params=sum(x.numel() for x in model.parameters() if x.requires_grad)
    if params!=PARAMS or de['1200']['cycles']!=3600:raise ValueError('parameter/depth budget drift')
    cfg=dict(name=a.name,scope='R19 E2-lite sphere/depth/anchor component adaptation',paper_commit=PAPER_COMMIT,paper_sha256=PAPER_SHA,source_pins=sources,data_hashes=pins,train_chunks=len(to)-1,dev_chunks=len(do)-1,train_ascii_bytes=len(train),dev_ascii_bytes=len(dev),validation_digest=vd,validation_windows=len(val),seed=a.seed,steps=STEPS,batch=B,context=T,params=params,initialization_digest=common.init_digest(model),shared_initialization_digest=shared_init_digest(model),rng_digest=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),model_config=model.config,objective='full V256 raw ASCII next-byte CE; target-aligned patch, x0 unused, no PAD/EOS labels',sampler=expected,depth_schedule=de,depth_array_sha256=hashlib.sha256(ds.astype('<i8').tobytes()).hexdigest(),primary='terminal BPC R6 minus R3; collapse R4 minus R3; R1..12 all heldout',lr=LR,torch=str(torch.__version__),python=sys.version,numpy=np.__version__)
    gate=dict(approved=False,**cfg)
    if a.propose_only:write(a.out,gate);print(a.name,params,cfg['initialization_digest'],'proposal only');return
    if a.approval is None:raise ValueError('independent gate required')
    gate['approved']=True
    if read(a.approval)!=gate:raise ValueError('gate mismatch')
    rev=sha(a.approval);cfg['review_sha256']=rev;run=a.out/a.name;run.mkdir(parents=True,exist_ok=True);cp=run/'checkpoint.pt'
    if (run/'report.json').exists() or (run/'failed.json').exists():raise FileExistsError('terminal report/failure exists')
    opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01);state={'digest':'00'*32,'updates':0,'ascii_labels':0,'unique_windows':0};depth_state=depth_zero();seen=set();trace=[];start=0
    if a.resume:
        ck=torch.load(cp,map_location='cpu',weights_only=True)
        if ck['config']!=cfg:raise ValueError('resume config drift')
        model.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng']);state=ck['state'];depth_state=ck['depth_state'];seen=set(map(tuple,ck['unique']));trace=ck['trace'];start=ck['step']
        if start not in POINTS or start==0 or state!=expected[str(start)] or depth_state!=de[str(start)] or seen!=set(map(tuple,draws[:start*B].tolist())) or [x['step'] for x in trace]!=[x for x in POINTS if x<=start]:raise ValueError('resume budget mismatch')
    elif cp.exists():raise FileExistsError(cp)
    else:trace.append(dict(step=0,dev=evaluate(model,dev,do,val,(3,))));print(json.dumps(trace[-1],allow_nan=False),flush=True)
    began=time.perf_counter();prior_elapsed=float(ck['elapsed_seconds']) if a.resume else 0.;prior_rss=float(ck['peak_process_rss_mib']) if a.resume else 0.
    if not all(math.isfinite(x) and x>=0 for x in (prior_elapsed,prior_rss)):raise ValueError('invalid resume cost')
    for step in range(start,STEPS):
        sel=draws[step*B:(step+1)*B];x,y=data_core.batch(train,to,sel);data_core.advance(state,sel,x,y,seen);d=int(ds[step]);depth_advance(depth_state,d);model.train();opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=screen.lr_schedule(step,STEPS,LR)
        loss=F.cross_entropy(model(x,d).reshape(-1,V),y.reshape(-1))
        if not torch.isfinite(loss):
            write(run/'failed.json',dict(config=cfg,attempted_step=step+1,reason='nonfinite loss before optimizer step',attempted_data_budget=state,attempted_depth_budget=depth_state,trace=trace));raise ValueError('nonfinite train loss')
        loss.backward()
        try:torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        except RuntimeError:
            write(run/'failed.json',dict(config=cfg,attempted_step=step+1,reason='nonfinite/error gradient norm before optimizer step',attempted_data_budget=state,attempted_depth_budget=depth_state,trace=trace));raise
        opt.step()
        if not all(torch.isfinite(z).all() for z in model.parameters()):
            write(run/'failed.json',dict(config=cfg,attempted_step=step+1,reason='nonfinite parameters after optimizer step',attempted_data_budget=state,attempted_depth_budget=depth_state,trace=trace));raise ValueError('nonfinite parameters')
        if step+1 in POINTS:
            if state!=expected[str(step+1)] or depth_state!=de[str(step+1)]:raise ValueError('actual budget mismatch')
            trace.append(dict(step=step+1,dev=evaluate(model,dev,do,val,tuple(range(1,13)) if step+1==STEPS else (3,)),actual_budget=dict(state),actual_depth=depth_copy(depth_state),train_last_loss=float(loss.detach())))
            print(json.dumps(trace[-1],allow_nan=False),flush=True)
            tmp=cp.with_suffix('.tmp');torch.save(dict(config=cfg,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,state=state,depth_state=depth_state,unique=sorted(seen),elapsed_seconds=prior_elapsed+time.perf_counter()-began,peak_process_rss_mib=max(prior_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),tmp);tmp.replace(cp)
    if source_pins(a)!=sources or data_core.load(a.data,a.manifest_sha)[1]!=pins or sha(a.approval)!=rev or state!=expected[str(STEPS)] or depth_state!=de[str(STEPS)]:raise ValueError('terminal source/data/depth drift')
    write(run/'report.json',dict(config=cfg,trace=trace,actual_train_budget=state,actual_depth_budget=depth_state,source_data_rechecked=True,train_seconds=prior_elapsed+time.perf_counter()-began,peak_process_rss_mib=max(prior_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),analytic_fp32_bytes=dict(parameters=4*params,gradients=4*params,adam_m_v=8*params,subtotal=16*params),gpu_vram_measured=False,note='E2-lite component adaptation, not exact paper. Final depth sweep shares incremental core states but coda evaluation does not feed back. Different Patches/V256 vs R17/R18, no cross-round comparison. No lexical task or final. CPU times descriptive.'))
if __name__=='__main__':main()
