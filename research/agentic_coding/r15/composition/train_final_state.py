"""R15 recovery revision: paired final-state-only learning, fresh deterministic run."""
import argparse, hashlib, itertools, json, math, random, resource, sys, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
ARCH=BASE/'r9/arch'
V=260; PAD=256; T=32; B=12; STEPS=600; SEED=1501; LR=.003
POINTS=tuple(range(0,601,100))
ARMS=('nnt_shared_persistent','nnt_shared_pooled_overwrite')
STATES=list(range(8))
PINS={'train.jsonl':'8f29651b568893c61798560a584bc8c7fa124ae228741ab5a5e4bdbab34e2d09','dev.jsonl':'6b1899118f1a3ecf9e579b3853b79fcc418ecb4e3a3902b0b85de3f548bf3cb4','vocab.json':'1029bcc28c8a40a35ffaa6ad82b97d3521c3a72f7fac471537f95924f7c615ca','stats.json':'d25a19b5eba44cda1de1622e0fa06d809e6092e607256f41deaea58a6128f2ed'}
SOURCE_PINS={'r9/arch/nnt_shared_state.py':'516a10b815320a8fbfe46a0c46d29471258fd5c9107c1858cc6d3d375f157747','r9/arch/test_nnt_shared_state.py':'324445b25bb9d27ff488156edde852d2448024f7528f3c813c2f703f0bbfc62e','r9/arch/delta_spinor.py':'b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b','r2/arch/models.py':'84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891','r2/arch/upstream/hybrid_attention_benchmark.py':'1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c','r2/arch/upstream/nns.py':'0c6bf41c521c9d5c0bcf284c7f5ac017c2ee50251381e455aa2beec4aafc6567','r2/arch/upstream/nns_v3.py':'9a5c07f436c6c8675a6c223e76f2aa0bfbf037d4f852c3c437f2609ad4fe6ee1','r15/composition/prepare_composition.py':'113ac13f7711d17cd718b03f4a64e5b33537a2bc93e7f6b3ad10d2902aeac311','r15/composition/test_prepare_composition.py':'630fc481b4344cd49ba8ca443a71bf25958431ec6bf2f77075e51a9ec15acdbd'}
INIT='b81ccb1934fb666848bd6e611eeadc7199bd0d862d248808dd7aedb142e2ec7a'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(c,m):
    if not c: raise ValueError(m)
def json_write(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(p)
def source_hashes():
    s={k:sha(BASE/k) for k in SOURCE_PINS};require(s==SOURCE_PINS,'pinned source drift')
    for n in ('train_final_state.py','test_final_state.py','R15_FINAL_ONLY_PROTOCOL.md'):s['r15/composition/'+n]=sha(HERE/n)
    return s
def load_data(path):
    path=Path(path);h={k:sha(path/k) for k in PINS};require(h==PINS,'data drift')
    stats=json.loads((path/'stats.json').read_text());require(stats['file_sha256']=={k:v for k,v in PINS.items() if k!='stats.json'} and stats['final_generated'] is False and stats['context']==T and stats['vocab_size']==V and stats['state_ids']==STATES,'stats drift')
    op=stats['op_names'];perms=stats['op_permutations'];require(all(sorted(p)==STATES for p in perms.values()),'not a permutation')
    def apply(seq,s):
        for k in seq:s=perms[k][s]
        return s
    splits=[]; groups=[]; prompts=[]; functions=[]
    for split,n in [('train',984),('dev',488)]:
        rs=[json.loads(x) for x in (path/(split+'.jsonl')).read_text().splitlines()];require(len(rs)==n==stats[split+'_records'],'row count')
        by=defaultdict(list);seen=set();func=set()
        for r in rs:
            seq=tuple(r['ops']);s=r['start_id'];d=r['chain_len'];ids=[8+op.index(x) for x in seq]
            require(d==len(seq) and d in ((1,2,3) if split=='train' else (1,2,3,4)) and s in STATES and r['choices']==STATES and r['target_id']==apply(seq,s),'invalid row/oracle')
            alt=split=='dev' and d==1
            expected=[257,14,*ids,13,s,15,16] if alt else [257,13,s,14,*ids,15,16]
            require(r['prompt_tokens']==expected and tuple(expected) not in seen,'prompt mismatch/duplicate')
            seen.add(tuple(expected));by[r['group_id']].append(r)
        for g,rows in by.items():
            require(len(rows)==8 and sorted(r['start_id'] for r in rows)==STATES and sorted(r['target_id'] for r in rows)==STATES and len({tuple(r['ops']) for r in rows})==1,'incomplete group')
            if split=='train' or rows[0]['chain_len']>=2:
                f=tuple(apply(rows[0]['ops'],s) for s in STATES);require(f not in func,'same composite repeated');func.add(f)
        groups.append(set(by));prompts.append(seen);functions.append(func);splits.append(rs)
    require(not groups[0]&groups[1] and not prompts[0]&prompts[1] and not functions[0]&functions[1],'split overlap')
    require(Counter(r['chain_len'] for r in splits[0])=={1:40,2:136,3:808} and Counter(r['chain_len'] for r in splits[1])=={1:40,2:64,3:192,4:192},'tier counts')
    return *splits,h
def draws(rows):
    pools={(d,s):np.array([i for i,r in enumerate(rows) if r['chain_len']==d and r['target_id']==s],dtype=np.int64) for d in (1,2,3) for s in STATES}
    rng=np.random.default_rng(np.random.SeedSequence([SEED,820]));out=[]
    for _ in range(STEPS//2):
        selected=[]
        for d in (1,2,3):
            order=rng.permutation(STATES);selected.append([int(rng.choice(pools[(d,int(s))])) for s in order])
        for p in (0,1):
            ix=[j for ds in selected for j in ds[p*4:(p+1)*4]];out.append(rng.permutation(ix).tolist())
    return np.asarray(out,dtype=np.int64)
def batch(rows,idx):
    x=torch.full((len(idx),T),PAD,dtype=torch.long);pos=[];y=[]
    for j,i in enumerate(idx):
        r=rows[int(i)];p=r['prompt_tokens'];x[j,:len(p)]=torch.tensor(p);pos.append(len(p)-1);y.append(r['target_id'])
    return x,torch.tensor(pos),torch.tensor(y)
def counts():
    return dict(digest='00'*32,processed_positions=0,visible_positions=0,answer_labels=0,depth_draws={str(d):0 for d in (1,2,3)},label_draws={str(s):0 for s in STATES},depth_label_draws={f'{d}/{s}':0 for d in (1,2,3) for s in STATES})
def update(c,u,rows,idx,xb,p,y):
    h=hashlib.sha256(bytes.fromhex(c['digest']))
    for a in (idx,xb,p,y):h.update(np.asarray(a,dtype='<i8').tobytes())
    c['digest']=h.hexdigest();c['processed_positions']+=xb.numel();c['visible_positions']+=int((p+1).sum());c['answer_labels']+=len(idx)
    for i in idx:
        r=rows[int(i)];d=str(r['chain_len']);s=str(r['target_id']);u.add(int(i));c['depth_draws'][d]+=1;c['label_draws'][s]+=1;c['depth_label_draws'][d+'/'+s]+=1
def snap(c,u):return dict(c,unique_records=len(u))
def dry(rows,order):
    c=counts();u=set();out={'0':json.loads(json.dumps(snap(c,u)))}
    for i,idx in enumerate(order):
        update(c,u,rows,idx,*batch(rows,idx))
        if i+1 in POINTS:out[str(i+1)]=json.loads(json.dumps(snap(c,u)))
    require(out['600']['digest']=='243565682cded0411f82baf736eadb0419204bff3064d4c5de4178931aa1209e','original draw digest mismatch')
    return out
def answer(model,x,p):return model(x)[torch.arange(len(x)),p]
def causal(model,x,p,z):
    xx=x.clone();xx[torch.arange(T)[None,:]>p[:,None]]=17
    require(torch.allclose(z,answer(model,xx,p),atol=1e-5,rtol=1e-4),'future padding leakage')
def groups(rows):
    out={'all':list(range(len(rows)))}
    for i,r in enumerate(rows):
        for k in ('depth_'+str(r['chain_len']),r['tier'],'template_'+r['template_regime']):out.setdefault(k,[]).append(i)
    return out
def score(rows,z):
    y=torch.tensor([r['target_id'] for r in rows]);a=z.argmax(-1);f=z[:,:8].argmax(-1)
    ce=F.cross_entropy(z,y,reduction='none');fc=F.cross_entropy(z[:,:8],y,reduction='none')
    def metrics(ix):
        t=torch.tensor(ix);aa=a[t];ff=f[t];yy=y[t]
        return dict(n=len(ix),unrestricted_correct=int((aa==yy).sum()),forced_correct=int((ff==yy).sum()),valid_state=int((aa<8).sum()),full_ce=float(ce[t].double().mean()),forced_ce=float(fc[t].double().mean()))
    out={k:metrics(ix) for k,ix in groups(rows).items()}
    for k,ix in groups(rows).items():
        bins=defaultdict(list);by=defaultdict(list)
        for i in ix:
            r=rows[i];bins[(r['start_id'],tuple(sorted(r['ops'])),r['chain_len'],r['template_regime'])].append(i);by[r['group_id']].append(i)
        pairs=[(i,j) for seq in bins.values() for i,j in itertools.combinations(seq,2) if rows[i]['ops']!=rows[j]['ops'] and y[i]!=y[j]]
        out[k]['order_pairs']=dict(n=len(pairs),both_unrestricted=sum(bool(a[i]==y[i] and a[j]==y[j]) for i,j in pairs),both_forced=sum(bool(f[i]==y[i] and f[j]==y[j]) for i,j in pairs),prediction_changes=sum(bool(a[i]!=a[j]) for i,j in pairs),forced_changes=sum(bool(f[i]!=f[j]) for i,j in pairs))
        complete=[ix for ix in by.values() if len(ix)==8]
        out[k]['complete_groups']=dict(n_groups=len(complete),complete_unrestricted=sum(bool((a[ii]==y[ii]).all()) for ii in complete),complete_forced=sum(bool((f[ii]==y[ii]).all()) for ii in complete))
    return out
@torch.inference_mode()
def evaluate(model,rows):
    model.eval();zs=[]
    for i in range(0,len(rows),B):
        x,p,y=batch(rows,range(i,min(i+B,len(rows))));z=answer(model,x,p);causal(model,x,p,z);require(bool(torch.isfinite(z).all()),'nonfinite');zs.append(z)
    return score(rows,torch.cat(zs))
def lr_schedule(step):
    warm=10
    if step<warm:return LR*(step+1)/warm
    p=(step-warm)/(STEPS-warm);return LR*(.1+.9*.5*(1+math.cos(math.pi*p)))
def build(name):
    require(torch.__version__=='2.7.1+cpu','runtime drift')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    sys.path.insert(0,str(ARCH));from nnt_shared_state import build_model
    m=build_model(name,V,250000,T);h=hashlib.sha256()
    for k,t in sorted(m.state_dict().items()):
        a=t.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    n=sum(p.numel() for p in m.parameters() if p.requires_grad);require(n==250123 and h.hexdigest()==INIT,'init mismatch')
    return m,n,h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',choices=ARMS,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--proposal',type=Path);p.add_argument('--approval',type=Path);p.add_argument('--out',type=Path);p.add_argument('--resume',action='store_true');a=p.parse_args()
    src=source_hashes();tr,dev,dh=load_data(a.data);order=draws(tr);expected=dry(tr,order);m,n,init=build(a.name)
    cfg=dict(scope='R15 recovered matched synthetic final-answer task only',name=a.name,source_pins=src,data_hashes=dh,n_train=len(tr),n_dev=len(dev),states=STATES,seed=SEED,steps=STEPS,batch=B,context=T,parameters=n,initialization_digest=init,model_config=m.config,objective='full-vocabulary CE at one final prompt position only, no intermediate targets or generated tokens',sampler=expected,lr=LR,torch=str(torch.__version__))
    if a.proposal:
        require(not a.approval and not a.out,'proposal only');json_write(a.proposal,dict(cfg,approved=False));return
    require(a.approval and a.out,'approval/out required');require(json.loads(a.approval.read_text())==dict(cfg,approved=True),'exact approval mismatch');gate=sha(a.approval)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/'checkpoint.pt';report=a.out/'report.json';require(not report.exists(),'terminal exists')
    opt=torch.optim.AdamW(m.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01)
    c=counts();u=set();trace=[];start=0;elapsed=0.
    if a.resume:
        old=torch.load(cp,weights_only=True,map_location='cpu');require(old['config']==cfg and old['gate']==gate,'resume drift')
        start=old['step'];require(start in POINTS and start<STEPS,'invalid completed resume')
        c=old['counts'];u=set(old['unique']);trace=old['trace'];elapsed=old['elapsed'];require(snap(c,u)==expected[str(start)] and u==set(order[:start].flatten().tolist()) and [r['step'] for r in trace]==[i for i in POINTS if i<=start],'resume state drift')
        m.load_state_dict(old['model']);opt.load_state_dict(old['optimizer']);torch.set_rng_state(old['rng'])
    else:require(not cp.exists(),'use --resume or fresh output directory')
    t0=time.monotonic()
    def save(step):
        tmp=cp.with_suffix('.tmp');torch.save(dict(config=cfg,gate=gate,step=step,counts=c,unique=sorted(u),trace=trace,elapsed=elapsed+time.monotonic()-t0,model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state()),tmp);tmp.replace(cp)
    def point(step):
        require(snap(c,u)==expected[str(step)],'actual sampler mismatch');metric=evaluate(m,dev);trace.append(dict(step=step,metrics=metric));print(json.dumps(dict(step=step,metrics=metric['all'])),flush=True);save(step)
    if start==0 and not trace:point(0)
    for i in range(start,STEPS):
        m.train();idx=order[i];x,p,y=batch(tr,idx);update(c,u,tr,idx,x,p,y)
        for g in opt.param_groups:g['lr']=lr_schedule(i)
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(answer(m,x,p),y);require(bool(torch.isfinite(loss)),'nonfinite loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if i+1 in POINTS:point(i+1)
    require(source_hashes()==src and {k:sha(a.data/k) for k in PINS}==dh and sha(a.approval)==gate,'terminal pin drift')
    json_write(report,dict(cfg,review_sha256=gate,trace=trace,actual_train_budget=snap(c,u),source_data_rechecked=True,train_seconds=elapsed+time.monotonic()-t0,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,optimizer_storage_bytes=dict(parameters=4*n,gradients=4*n,adam_m_v=8*n,subtotal=16*n),gpu_vram_measured=False,recovery='fresh run; previous 100-step processes lost before terminal; trainer reconstructed and re-reviewed',limitation='single seed synthetic final answer only; no intermediate supervision, no dense-equivalent parameter or hardware claims'))
if __name__=='__main__':main()
