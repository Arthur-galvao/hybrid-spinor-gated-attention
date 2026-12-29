"""Deterministic offline conversion of acquired TinyStories sample to raw ASCII LM arrays.
No network, no final/test, no raw text export. Original acquisition pins retained.
"""
from pathlib import Path
import argparse,json,random
import numpy as np
from prepare_tinystories import digest,REV,LICENSE,BOS,EOS,LIMIT
DEV_WINDOW_SEED=925401
CONTEXT=64

def convert(source,out):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=json.loads((source/'stats.json').read_text());assert raw['revision']==REV and raw['license']==LICENSE and not raw['final_generated_or_read'] and raw['network_budget_reserved_bytes']<=LIMIT
    stats=dict(raw);stats['acquisition_stats_sha256']=digest((source/'stats.json').read_bytes());stats['splits']={};stats['arrays']='Flat uint16 raw ASCII 0..127; no special tokens, no BOS/EOS/PAD; int64 monotonic offsets n+1; story-local windows only.';stats['metric']='ASCII byte=character; BPC=next-token cross entropy nats/log(2). All scored targets raw ASCII, no special tokens in data. V260 model retained.';stats['official_validation_is_dev']=True
    for orig,split in [('train','train'),('validation','dev')]:
        q=dict(raw['splits'][orig]);p=source/f'{orig}.npy';op=source/f'{orig}_offsets.npy'
        assert digest(p.read_bytes())==q['data_sha256'] and digest(op.read_bytes())==q['offsets_sha256']
        a=np.load(p,allow_pickle=False);o=np.load(op,allow_pickle=False)
        assert a.dtype==np.uint16 and o.dtype==np.int64 and o.shape==(q['retained_stories'],2) and o[0,0]==0 and o[-1,1]==len(a) and np.all(o[1:,0]==o[:-1,1]);assert np.all(a[o[:,0]]==BOS) and np.all(a[o[:,1]-1]==EOS)
        lengths=o[:,1]-o[:,0]-2;assert np.all(lengths>=CONTEXT+1)
        data=np.concatenate([a[s+1:e-1] for s,e in o]);assert len(data)==q['ascii_characters'] and np.all(data<128)
        offsets=np.concatenate((np.array([0],dtype=np.int64),np.cumsum(lengths,dtype=np.int64)));assert offsets[-1]==len(data)
        f=out/f'{split}.npy';of=out/f'{split}_offsets.npy';np.save(f,data,allow_pickle=False);np.save(of,offsets,allow_pickle=False)
        q['source_split']=orig;q['acquisition_bos_eos_data_sha256']=q.pop('data_sha256');q['acquisition_pair_offsets_sha256']=q.pop('offsets_sha256');q['data_sha256']=digest(f.read_bytes());q['offsets_sha256']=digest(of.read_bytes());q['stored_raw_tokens']=len(data);q['eligible_context64_stories']=len(lengths);q['eligible_context64_window_starts']=int(np.sum(lengths-CONTEXT));stats['splits'][split]=q
        if split=='dev':
            rng=random.Random(DEV_WINDOW_SEED);starts=np.asarray([rng.randrange(int(s),int(e)-CONTEXT) for s,e in zip(offsets[:-1],offsets[1:])],dtype=np.int64)
            vf=out/'dev_windows.npy';np.save(vf,starts,allow_pickle=False);stats['fixed_dev_windows']={'seed':DEV_WINDOW_SEED,'context':CONTEXT,'n':len(starts),'sample_policy':'one uniformly random legal T+1 window start per dev story in source order, no cross-story, no model/data-driven selection','target_characters':len(starts)*CONTEXT,'sha256':digest(vf.read_bytes())}
    (out/'stats.json').write_text(json.dumps(stats,indent=2)+'\n');return stats
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();print(json.dumps(convert(a.source,a.out),indent=2))
