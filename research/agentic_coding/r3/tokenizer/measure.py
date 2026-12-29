"""Local aggregate-only BPE diagnostic; no tokenizer or learned merges persisted."""
import os
os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["RAYON_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse,json,hashlib,random,time,re
from urllib.parse import urlsplit
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, models, trainers
ROOT=Path(__file__).resolve().parent
def sibling_data(round_name):
    """Resolve either live spinor-rN or publication rN sibling trees."""
    family=ROOT.parent
    prefix='spinor-' if family.name.startswith('spinor-') else ''
    candidates=[family.parent/f'{prefix}{round_name}'/'data',
                family.parent/f'{"" if prefix else "spinor-"}{round_name}'/'data']
    return next((p for p in candidates if p.is_dir()),candidates[0])

def setup(argv=None):
    global R1,R2,SR
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r1-data',type=Path,default=sibling_data('r1'),
                        help='R1 directory with locally rebuilt arrays and provenance; read only')
    parser.add_argument('--r2-data',type=Path,default=sibling_data('r2'),
                        help='R2 approved train/dev arrays, JSONL, and approval file; read only')
    parser.add_argument('--output',type=Path,default=ROOT/'aggregate.replay.json',
                        help='new aggregate-only JSON output file; existing files not overwritten')
    args=parser.parse_args(argv)
    R1,R2=args.r1_data.resolve(),args.r2_data.resolve()
    SR=R2/'trajectory_review_approval.json'
    output=args.output.resolve()
    if any(output.is_relative_to(p) for p in (R1,R2)):
        parser.error('output must be outside both read-only input directories')
    if output.exists(): parser.error('output already exists; choose a new aggregate path')
    return output
ALPH=[chr(256+b) for b in range(256)]
MAPPING={b:chr(256+b) for b in range(256)}
SPECIAL=['[PAD]','[BOS]','[EOS]','[SEP]']
# Aggregate-only provenance pins recovered from unchanged R1 attribution files.
R1_ATTR_SHA={
    'train':'9c54e5b7ba3a2010f93fe63fb68aa7884ce857b0b4eeddd50ba2ee1603d81540',
    'val':'052943044026c5c412974f3f121ae9eac209c74cc807b42a427f54b53d5afcb0',
}
# Ordered source digest from R1's independently emitted code_stats provenance.
R1_SOURCE_SHA={
    'train':'513f1899fcce4906329a4bfc8b489b56e33c32da9af9bca18195ebfd4cd29f3b',
    'val':'3b9d3e9fa140001d03493152495eb97bf44317c16c0ebb0320965c17c2453e58',
}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonl(p):
    with p.open() as f:
        for s in f:
            yield json.loads(s)
def code_records(path,attr):
    a=np.load(path,mmap_mode='r'); starts=np.where(a==257)[0]; ends=np.where(a==258)[0]
    assert len(starts)==len(ends) and len(starts)>0
    assert starts[0]==0 and ends[-1]==len(a)-1 and np.array_equal(starts[1:],ends[:-1]+1)
    attrs=list(jsonl(attr)); assert len(attrs)==len(starts)
    for s,e,row in zip(starts,ends,attrs):
        b=a[s+1:e]; assert np.all(b<=255)
        yield row['repo'].lower(), (bytes(b.astype(np.uint8)),)
def trace_records(path,arr):
    # Exact arrays reviewed; preserve prompt/completion split, never merge across it.
    a=np.load(arr,mmap_mode='r'); i=0
    for row in jsonl(path):
        parts=(row["prompt"].encode("utf8"),row["completion"].encode("utf8"))
        expected=np.asarray([257,*parts[0],*parts[1],258],np.uint16)
        assert np.array_equal(expected,a[i:i+len(expected)])
        i+=len(expected)
        yield row['repository'].lower(),parts
    assert i==len(a)
def verify_r1_alignment(split, stats):
    """Verify metadata order against R1 provenance and count frame-aligned records."""
    attr=R1/f'attribution_{split}.jsonl'
    digest=sha(attr)
    if digest!=R1_ATTR_SHA[split]:
        raise ValueError(f'R1 {split} attribution digest mismatch')
    rows=list(jsonl(attr))
    a=np.load(R1/f'code_{split}.npy',mmap_mode='r')
    if a.ndim!=1 or a.dtype!=np.uint16:
        raise ValueError(f'R1 {split} array shape/dtype mismatch')
    starts=np.where(a==257)[0]; ends=np.where(a==258)[0]
    if (not len(starts) or len(rows)!=len(starts) or len(starts)!=len(ends)
        or starts[0]!=0 or ends[-1]!=len(a)-1
        or not np.all(ends>starts) or not np.array_equal(starts[1:],ends[:-1]+1)
        or len(rows)!=stats['records'] or len(a)!=stats['tokens']):
        raise ValueError(f'R1 {split} frame/attribution count mismatch')
    repos=set()
    for row in rows:
        url=urlsplit(row['url'])
        repo=row['repo'].lower()
        if (url.scheme!='https' or url.netloc!='github.com'
            or '/'.join(url.path.strip('/').split('/')[:2]).lower()!=repo
            or not re.fullmatch(r'[a-fA-F0-9]{64}',row['record_sha256'])):
            raise ValueError(f'R1 {split} malformed repository attribution')
        repos.add(repo)
    ordered=hashlib.sha256('\n'.join(row['url'] for row in rows).encode()).hexdigest()
    if ordered!=R1_SOURCE_SHA[split] or ordered!=stats['data_sources_sha256'] or len(repos)!=stats['repos']:
        raise ValueError(f'R1 {split} ordered provenance digest/repository count mismatch')
    return digest,repos

def verify():
    approval=json.loads(SR.read_text())
    assert approval['approved']
    filelist=[R2/f'{s}_512.{e}' for s in ['train','dev'] for e in ['jsonl','npy']]
    for p in filelist: assert sha(p)==approval['hashes'][p.name],p
    stats=json.loads((R1/'code_stats.json').read_text())
    out={p.name:sha(p) for p in filelist}
    repo_sets={}
    for s in ('train','val'):
        array_sha=sha(R1/f'code_{s}.npy')
        if array_sha!=stats['splits'][s]['sha256']:
            raise ValueError(f'R1 {s} array digest mismatch')
        attr_sha, repo_sets[s]=verify_r1_alignment(s,stats['splits'][s])
        out[f'R1_code_{s}.npy']=array_sha
        out[f'R1_attribution_{s}.jsonl']=attr_sha
    if repo_sets['train'] & repo_sets['val']:
        raise ValueError('R1 train/val repository overlap')
    return out
def load():
    # Before fit, consult development *repository names only* to avoid cross-source overlap.
    code_dev_repos={r['repo'].lower() for r in jsonl(R1/'attribution_val.jsonl')}
    trace_dev_repos={r['repository'].lower() for r in jsonl(R2/'dev_512.jsonl')}
    blocked=code_dev_repos|trace_dev_repos
    code=list(code_records(R1/'code_train.npy',R1/'attribution_train.jsonl'))
    trace=list(trace_records(R2/'train_512.jsonl',R2/'train_512.npy'))
    fit={}; details={}
    for name,data in [('code',code),('trace',trace)]:
        accepted=[p for repo,p in data if repo not in blocked]
        rejected=len(data)-len(accepted)
        rng=random.Random(20261229);rng.shuffle(accepted)
        # use max 1.2MB per domain, complete records only
        picked=[];size=0
        for rec in accepted:
            if size+sum(map(len,rec))>1_200_000: continue
            size+=sum(map(len,rec));picked.append(rec)
        fit[name]=picked
        details[name]={'eligible_records':len(accepted),'excluded_cross_source_repo_records':rejected,
                       'sample_records':len(picked),'sample_bytes':size}
    return fit,details

def mapbytes(b): return b.decode('latin1').translate({i:256+i for i in range(256)})
def old_ids(t):
    # IDs remapping for integration: byte 0..255, PAD/BOS/EOS/SEP 256..259; merges >=260.
    v=t.get_vocab(); out={v[ch]:i for i,ch in enumerate(ALPH)}
    out.update({v[ch]:256+i for i,ch in enumerate(SPECIAL)})
    remap=[i for i in sorted(v.values()) if i not in out]
    out.update({i:260+j for j,i in enumerate(remap)})
    assert set(out.values())==set(range(len(v)))
    return out
class TK:
    def __init__(self,t):
        self.t=t; self.remap=old_ids(t)
        self.inverse={self.remap[i]:bytes(ord(ch)-256 for ch in text) for text,i in t.get_vocab().items() if i not in [t.token_to_id(s) for s in SPECIAL]}
    def encode(self,b):return [self.remap[i] for i in self.t.encode(mapbytes(b),add_special_tokens=False).ids]
    def decode(self,ids): return b''.join(self.inverse[i] for i in ids)
def fit_tokenizer(train,v):
    t=Tokenizer(models.BPE())
    tr=trainers.BpeTrainer(vocab_size=v,special_tokens=SPECIAL,initial_alphabet=ALPH,min_frequency=2,max_token_length=16,show_progress=False)
    t.train_from_iterator((mapbytes(b) for recs in train.values() for rec in recs for b in rec),tr)
    return TK(t)
def metrics(data,tk=None):
    nbyte=0; npos=0; frame=0;nrec=0; exact=0; target_b=target_n=0
    limits=(128,256,512,1024,2048)
    fit={k:0 for k in limits}; cover={k:0 for k in limits}; lens=[];ratio=[]
    for _,parts in data:
        p=[list(b) if tk is None else tk.encode(b) for b in parts]
        for b,ids in zip(parts,p):
            assert (bytes(ids) if tk is None else tk.decode(ids))==b
        # Add identical reserved marker positions to baseline as to BPE; SEP between R2 prompt/target.
        nrec+=1; n=sum(map(len,parts)); count=sum(map(len,p)); f=2+(len(parts)-1)
        nbyte+=n; npos+=count; frame+=f; exact+=1
        lens.append(count+f);ratio.append(n/max(count,1))
        if len(parts)==2: target_b+=len(parts[1]);target_n+=len(p[1])
        for k in limits:
            fit[k]+=int(count+f<=k)
            # exact prefix payload bytes visible in k positions incl BOS and SEP; EOS consumes no payload
            remaining=k-1
            for j,ids in enumerate(p):
                q=ids[:max(0,remaining)]
                cover[k]+= len(q) if tk is None else len(tk.decode(q))
                remaining=max(0,remaining-len(ids)-1)
    return {'n_records':nrec,'payload_bytes':nbyte,'payload_positions':npos,'frame_positions':frame,
            'total_positions':npos+frame,'positions_per_byte':npos/nbyte,'positions_per_byte_with_frame':(npos+frame)/nbyte,
            'target_positions_per_byte':target_n/target_b if target_b else None,'target_bytes':target_b,
            'record_position_quantiles':{str(x):float(np.quantile(lens,x)) for x in [.5,.9,.95,.99]},
            'record_bytes_per_position_quantiles':{str(x):float(np.quantile(ratio,x)) for x in [.1,.5,.9]},
            'whole_record_fit_pct':{str(k):100*fit[k]/nrec for k in limits},
            'prefix_payload_coverage_pct':{str(k):100*cover[k]/nbyte for k in limits},'roundtrip_records_exact':exact}
def main(argv=None):
    output=setup(argv)
    hashes=verify()
    train,detail=load()
    # All fit models before reading dev payloads; no held-out model selection or mutation.
    models_map={}
    timings={}
    for v in (512,1024,2048,4096):
        start=time.monotonic();t=fit_tokenizer(train,v);timings[v]=time.monotonic()-start
        test=[bytes(range(256)),bytes(range(255,-1,-1)),bytes([0,255])*128,b'\x00\xff\xc3\x28']
        for b in test: assert t.decode(t.encode(b))==b
        models_map[v]=t
        print('fit',v,len(t.remap),'elapsed',round(timings[v],2),flush=True)
    data={'code':list(code_records(R1/'code_val.npy',R1/'attribution_val.jsonl')),
          'trace':list(trace_records(R2/'dev_512.jsonl',R2/'dev_512.npy'))}
    results={}
    for name,rows in data.items():
        results[name]={'260':metrics(rows)}
        for v,t in models_map.items():
            results[name][str(v)]={'actual_vocab':len(t.remap),**metrics(rows,t)}
            print('measured',name,v,round(results[name][str(v)]['positions_per_byte_with_frame'],4),flush=True)
    report={'data_hashes':hashes,'fit_sample':detail,'fit_seconds':timings,'tokenizers_version':__import__('tokenizers').__version__,
            'train_policy':'Complete records, deterministic shuffled subset (<=1.2MB/domain); remove repo overlap across both dev sets before fit; prompt and completion split as separate BPE sequences; no final/official SWE benchmark data read.',
            'max_merge_byte_length':16,'metrics':results}
    with output.open('x',encoding='utf-8') as f:
        f.write(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
