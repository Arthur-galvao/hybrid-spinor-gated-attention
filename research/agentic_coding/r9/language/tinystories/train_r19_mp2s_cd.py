"""R19 conditional MP2S optimizer-only A/B contrast against pinned AdamW reports."""
from __future__ import annotations
import argparse,hashlib,json,math,random,resource,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
LANG=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LANG));sys.path.insert(0,str(LANG.parent/'bench'));sys.path.insert(0,str(LANG.parent/'arch'))
import train_r19_paper_depth as old
from paper_sphere_loop import NAMES,PARAMS,V,build_model
from mp2s_variable import MP2S
import train_r19_mp2s as legacy
T=old.T;B=old.B;STEPS=old.STEPS;LR=old.LR;POINTS=old.POINTS;SEEDS=old.SEEDS;ARMS=NAMES[2:]
REF_SHA={913: ('9f9ca705a1466f9cf8dc078c2a420df467827c926b74f04c225bd200162ffa68', '3714eb216dc4d16bf7867177adf892139718532be0923debb8687853ffd7ed3b'), 914: ('546ee29d95c2ee9f32d963c07792d39c2741c11b33120e5c2c20e9cca4acf71c', 'def9f3ef5994e7be6ccf0ebdeb9f5aad6eb68358ae40f3588df18447294bda11'), 915: ('d6f2b38f297c430482e16348ac994449e9fc0e6dd6951e44be43c7e8ae9be1ac', 'a838911cbaf3cf9751b4b063b5a3151dcab20ba1678efef7893d18be891a23cb'), 916: ('1223405354f1095eee7177695875896e3d4d32e364dadc84382c1a8ac568dd06', '3d6fb53c5fb6eb25894c1ca91551b9bf5c604d82add7ae027e5b896a8be96989')}
B_SHA={913: '5948a146d08cb802865cfb834c76bf7e08735370e4c9ef0efc89cdd5793fcdf9', 914: 'ee2164598e86eb358f1cea8dea943a87169b5a15e0cdfc4673d7989a75860a73', 915: '2191a24d869dc84aa63adb425e5961aaa1e87cc2106b36f7e2af6660e594cc95', 916: 'c69694b30d96affdfd8a56c7f514d26dfa9331c8d22a3a919070cb5e69740f3b'}
def sha(p):return old.sha(p)
def read(p):return old.read(p)
def write(p,q):return old.write(p,q)
def reference_report(a):
    p=a.reference_dir/f's{a.seed}'/(a.name+'.json');h=sha(p)
    if h!=REF_SHA[a.seed][ARMS.index(a.name)]:raise ValueError('historical report hash drift')
    q=read(p)
    if not q['source_data_rechecked'] or q['trace'][-1]['step']!=STEPS or q['actual_train_budget']!=q['config']['sampler']['1200'] or q['actual_depth_budget']!=q['config']['depth_schedule']['1200']:raise ValueError('invalid reference terminal')
    return q,h
def source_pins(a):
    here=Path(__file__).resolve();base=LANG.parents[1]
    files={'trainer':here,'trainer_test':here.with_name('test_r19_mp2s_cd.py'),'optimizer':LANG.parent/'arch/mp2s_variable.py','optimizer_test':LANG.parent/'arch/test_mp2s_variable.py','launcher':base/'r19/mp2s_cd/run_study.py','protocol':base/'r19/mp2s_cd/PROTOCOL.md','synthetic_dry':base/'r19/mp2s_cd/synthetic_dry.py','synthetic_C':base/'r19/mp2s_cd/dry/C.json','synthetic_D':base/'r19/mp2s_cd/dry/D.json','timing_provenance':base/'r19/mp2s_cd/DRY_TIMING.md'}
    q={k:sha(p) for k,p in files.items()};q['r19_original']=old.source_pins(a);q['legacy_mp2s']=legacy.source_pins(a);return q
def expected_counts(opt,step,cycles):
    return {n:{'forward_visits':(cycles if n.startswith('core.') else step),'backward_visits':(cycles if n.startswith('core.') else step),'forward_sites':(cycles if n.startswith('core.') else step)*B*(T//4),'backward_sites':(cycles if n.startswith('core.') else step)*B*(T//4)} for n in opt.weights}
def clone_counts(opt):
    return {k:dict(v) for k,v in opt.total_counts.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',choices=ARMS,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    for k in ('data','dataset-source','dataset-converter','dataset-test','out','reference-dir','b-reference-dir'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--manifest-sha',required=True);p.add_argument('--approval',type=Path);p.add_argument('--propose-only',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if str(torch.__version__)!='2.16.0+cpu':raise ValueError('torch pin')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    src=source_pins(a);ref,ref_sha=reference_report(a);sets,pins,val=old.data_core.load(a.data,a.manifest_sha);train,to=sets['train'];dev,do=sets['dev']
    draws=old.data_core.windows(to,STEPS*B,a.seed,11);expected=old.data_core.dry(train,to,draws);vd=old.data_core.digest_val(dev,do,val,[])
    ds=old.depth_schedule(a.name,a.seed);de=old.depth_dry(ds);model=build_model(a.name,a.seed);params=sum(x.numel() for x in model.parameters() if x.requires_grad)
    # Reconstruct exact R19 control config without using terminal metrics.
    orig=dict(name=a.name,scope='R19 E2-lite sphere/depth/anchor component adaptation',paper_commit=old.PAPER_COMMIT,paper_sha256=old.PAPER_SHA,source_pins=src['r19_original'],data_hashes=pins,train_chunks=len(to)-1,dev_chunks=len(do)-1,train_ascii_bytes=len(train),dev_ascii_bytes=len(dev),validation_digest=vd,validation_windows=len(val),seed=a.seed,steps=STEPS,batch=B,context=T,params=params,initialization_digest=old.common.init_digest(model),shared_initialization_digest=old.shared_init_digest(model),rng_digest=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),model_config=model.config,objective='full V256 raw ASCII next-byte CE; target-aligned patch, x0 unused, no PAD/EOS labels',sampler=expected,depth_schedule=de,depth_array_sha256=hashlib.sha256(ds.astype('<i8').tobytes()).hexdigest(),primary='terminal BPC R6 minus R3; collapse R4 minus R3; R1..12 all heldout',lr=LR,torch=str(torch.__version__),python=sys.version,numpy=np.__version__)
    historical=dict(ref['config']);old_review=historical.pop('review_sha256')
    if orig!=historical or params!=PARAMS or de['1200']['cycles']!=3600:raise ValueError('historical control parity mismatch')
    initial=old.evaluate(model,dev,do,val,(3,))
    if initial!=ref['trace'][0]['dev']:raise ValueError('historical initial evaluation mismatch')
    bp=a.b_reference_dir/f's{a.seed}'/(NAMES[1]+'.json');bh=sha(bp);bref=read(bp)
    if bh!=B_SHA[a.seed] or bref['config']['source_pins']!=src['legacy_mp2s'] or not bref['source_data_rechecked'] or bref['trace'][-1]['step']!=STEPS:raise ValueError('B MP historical pin')
    bc=bref['config']
    for k in ('data_hashes','validation_digest','seed','steps','batch','context','params','initialization_digest','shared_initialization_digest','rng_digest','objective','sampler','lr','torch','python','numpy'):
        if bc[k]!=orig[k]:raise ValueError('B MP parity '+k)
    if bc['depth_schedule']!=old.depth_dry(old.depth_schedule(NAMES[1],a.seed)) or bref['actual_train_budget']!=expected['1200'] or bref['actual_depth_budget']!=bc['depth_schedule']['1200']:raise ValueError('B MP budgets')
    if a.name==ARMS[0] and initial!=bref['trace'][0]['dev']:raise ValueError('B/C initial evaluation mismatch')
    opt=MP2S(model,lr=LR,weight_decay=.01)
    cfg=dict(orig,scope='R19 MP2S variable depth and anchor contrast',source_pins=src,primary='paired terminal delta R6-R3 and R3 BPC vs fixed B MP, D minus C anchor',optimizer='reduced MP2S betaCov .92, betaMom .95, root12 refresh1/5/..., muon5, graft, gain .45sqrt(maxdim); excluded exact AdamW',historical_control_sha256=ref_sha,historical_b_mp_sha256=bh,historical_review_sha256=old_review,initial_eval_digest=hashlib.sha256(json.dumps(initial,sort_keys=True,separators=(',',':')).encode()).hexdigest(),selected_weights={n:list(p.shape) for n,p in opt.weights.items()},excluded_weights={n:list(p.shape) for n,p in opt.excluded.items()},analytic_optimizer_bytes=opt.analytic_bytes(),expected_hook_counts=expected_counts(opt,STEPS,3600))
    gate=dict(approved=False,**cfg)
    if a.propose_only:write(a.out,gate);opt.capture.close();print(a.name,params,cfg['initialization_digest'],'proposal only');return
    if a.approval is None:raise ValueError('independent gate required')
    gate['approved']=True
    if read(a.approval)!=gate:raise ValueError('gate mismatch')
    rev=sha(a.approval);cfg['review_sha256']=rev;run=a.out/a.name;run.mkdir(parents=True,exist_ok=True);cp=run/'checkpoint.pt'
    if (run/'report.json').exists() or (run/'failed.json').exists():raise FileExistsError('terminal report/failure exists')
    state={'digest':'00'*32,'updates':0,'ascii_labels':0,'unique_windows':0};depth_state=old.depth_zero();seen=set();trace=[];start=0
    if a.resume:
        ck=torch.load(cp,map_location='cpu',weights_only=True)
        if ck['config']!=cfg:raise ValueError('resume config drift')
        model.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng']);state=ck['state'];depth_state=ck['depth_state'];seen=set(map(tuple,ck['unique']));trace=ck['trace'];start=ck['step']
        if start not in POINTS or start==0 or state!=expected[str(start)] or depth_state!=de[str(start)] or opt.step_count!=start or opt.total_counts!=expected_counts(opt,start,depth_state["cycles"]) or seen!=set(map(tuple,draws[:start*B].tolist())) or [x['step'] for x in trace]!=[x for x in POINTS if x<=start]:raise ValueError('resume budget/hooks mismatch')
    elif cp.exists():raise FileExistsError(cp)
    else:trace.append(dict(step=0,dev=initial));print(json.dumps(trace[-1],allow_nan=False),flush=True)
    began=time.perf_counter();prior_elapsed=float(ck['elapsed_seconds']) if a.resume else 0.;prior_rss=float(ck['peak_process_rss_mib']) if a.resume else 0.
    if not all(math.isfinite(x) and x>=0 for x in (prior_elapsed,prior_rss)):raise ValueError('invalid resume cost')
    for step in range(start,STEPS):
        sel=draws[step*B:(step+1)*B];x,y=old.data_core.batch(train,to,sel);old.data_core.advance(state,sel,x,y,seen);d=int(ds[step]);old.depth_advance(depth_state,d);model.train();opt.zero_grad(set_to_none=True);opt.begin()
        try:
            loss=F.cross_entropy(model(x,d).reshape(-1,V),y.reshape(-1))
            if not torch.isfinite(loss):raise ValueError('nonfinite train loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);scale=float((1/(norm+1e-6)).clamp(max=1));lr=old.screen.lr_schedule(step,STEPS,LR)
            opt.step(B*(T//4),int(y.numel()),scale,lr,depth=d)
            if not all(torch.isfinite(z).all() for z in model.parameters()):raise ValueError('nonfinite parameters')
        except (RuntimeError,ValueError) as exc:
            write(run/'failed.json',dict(config=cfg,attempted_step=step+1,reason=str(exc),attempted_data_budget=state,attempted_depth_budget=depth_state,completed_optimizer_updates=opt.step_count,trace=trace));raise
        if step+1 in POINTS:
            if state!=expected[str(step+1)] or depth_state!=de[str(step+1)] or opt.step_count!=step+1 or opt.total_counts!=expected_counts(opt,step+1,depth_state["cycles"]):raise ValueError('actual budget/hooks mismatch')
            trace.append(dict(step=step+1,dev=old.evaluate(model,dev,do,val,tuple(range(1,13)) if step+1==STEPS else (3,)),actual_budget=dict(state),actual_depth=old.depth_copy(depth_state),actual_hook_counts=clone_counts(opt),train_last_loss=float(loss.detach()),last_clip_scale=scale))
            print(json.dumps(trace[-1],allow_nan=False),flush=True)
            tmp=cp.with_suffix('.tmp');torch.save(dict(config=cfg,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,state=state,depth_state=depth_state,unique=sorted(seen),elapsed_seconds=prior_elapsed+time.perf_counter()-began,peak_process_rss_mib=max(prior_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),tmp);tmp.replace(cp)
    if source_pins(a)!=src or old.data_core.load(a.data,a.manifest_sha)[1]!=pins or sha(a.approval)!=rev or reference_report(a)[1]!=ref_sha or sha(bp)!=bh or state!=expected[str(STEPS)] or depth_state!=de[str(STEPS)] or opt.total_counts!=expected_counts(opt,STEPS,3600):raise ValueError('terminal source/data/depth/hooks drift')
    write(run/'report.json',dict(config=cfg,trace=trace,actual_train_budget=state,actual_depth_budget=depth_state,actual_hook_counts=clone_counts(opt),source_data_rechecked=True,train_seconds=prior_elapsed+time.perf_counter()-began,peak_process_rss_mib=max(prior_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),analytic_fp32_bytes=dict(parameters=4*params,gradients=4*params,**opt.analytic_bytes()),gpu_vram_measured=False,note='Reduced paper §8.1/8.2 MP2S; historical R19 AdamW control exact source/config/init/step0, fresh MP fit. Actual per-update depth hook counts; fixed B MP report pinned. Same R19 data/depth/eval; no §8.3 manifold guards, no GPU claim. Memory categories analytic not peak; CPU measured descriptive.'))
    opt.capture.close()
if __name__=='__main__':main()
