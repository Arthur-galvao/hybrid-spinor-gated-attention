"""Pinned TinyStories bounded ASCII byte sample, official train/validation only.
No remote dataset code, no full files, no test/final, no raw text export.
"""
from __future__ import annotations
import argparse,hashlib,io,json,re,urllib.request,unicodedata
from pathlib import Path
from collections import Counter
import numpy as np
import pyarrow.parquet as pq

DATASET='roneneldan/TinyStories'
REV='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
LICENSE='cdla-sharing-1.0'
FILES={
 'data/train-00000-of-00004-2d5a1467fff1081b.parquet':(248731111,'77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b'),
 'data/train-00001-of-00004-5852b56a2bd28fd9.parquet':(248171980,'e2f173a6dcc2b5895183e8ad376e115bd5c06764eb0cfc01ce1add156b2d017f'),
 'data/train-00002-of-00004-a26307300439e943.parquet':(245894874,'cac73cd1a0973a7fccde022a5a5c78f8ba58ea6849541835c58e7c5fc747f2ef'),
 'data/train-00003-of-00004-d243063613e5a057.parquet':(247988350,'081ccde441777b0b5fd7fc43a1bf481227c8d61a'),
 'data/validation-00000-of-00001-869c898b519ad725.parquet':(9989127,'33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab'),
}
# Last train shard LFS object hash, not git pointer oid.
FILES['data/train-00003-of-00004-d243063613e5a057.parquet']=(247988350,'862514ae75723ddd339337f1ef7617b88f82290dcddd57445e1d38d257ca7891')
PLAN={'train':2400,'validation':240}
BLOCK=256*1024;LIMIT=18_000_000
BOS=257;EOS=258;PAD=256;SEP=259;VOCAB=260

def digest(b):return hashlib.sha256(b).hexdigest()

class Budget:
    def __init__(self):self.used=0;self.metadata=0;self.ranges=0
    def reserve(self,n,tag):
        if n<0 or self.used+n>LIMIT:raise RuntimeError('strict network byte budget exceeded; no full-file fallback')
        self.used+=n
        if tag=='meta':self.metadata+=n
        else:self.ranges+=n
    def json(self,url):
        cap=128*1024
        self.reserve(cap,'meta') # conservative reserve even if smaller reply
        with urllib.request.urlopen(url,timeout=30) as r:
            b=r.read(cap+1)
        if len(b)>cap:raise RuntimeError('oversized metadata')
        # Budget remains conservative upper bound; no retry.
        return json.loads(b)

class Remote(io.RawIOBase):
    """Read-only pinned HTTP ranges, cached only in RAM. Reject ignored range."""
    def __init__(self,path,budget):
        self.path=path;self.size=FILES[path][0];self.url=f'https://huggingface.co/datasets/{DATASET}/resolve/{REV}/{path}';self.budget=budget;self.cache={};self.pos=0;self.received=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos={0:n,1:self.pos+n,2:self.size+n}[whence]
        if not 0<=self.pos<=self.size:raise ValueError('seek out of bounds')
        return self.pos
    def read(self,size=-1):
        end=min(self.size,self.pos+size) if size>=0 else self.size
        if size<0 and end-self.pos>LIMIT:raise RuntimeError('no unbounded whole-file read')
        p=self.pos;out=[]
        while p<end:
            k=p//BLOCK;first=k*BLOCK;last=min(self.size,first+BLOCK)-1
            if k not in self.cache:
                n=last-first+1;self.budget.reserve(n,'range')
                req=urllib.request.Request(self.url,headers={'Range':f'bytes={first}-{last}','Accept-Encoding':'identity'})
                with urllib.request.urlopen(req,timeout=60) as r:
                    expected=f'bytes {first}-{last}/{self.size}'
                    if r.status!=206 or r.headers.get('Content-Range')!=expected:raise RuntimeError(f'Range not honored: {r.status}; no fallback')
                    b=r.read(n+1)
                if len(b)!=n:raise RuntimeError('incorrect range body length')
                self.cache[k]=b;self.received+=len(b)
            q=min(end,last+1);out.append(self.cache[k][p-first:q-first]);p=q
        self.pos=end;return b''.join(out)
    def readinto(self,b):
        z=self.read(len(b));b[:len(z)]=z;return len(z)

def verify_metadata(budget):
    info=budget.json(f'https://huggingface.co/api/datasets/{DATASET}/revision/{REV}')
    if info.get('sha')!=REV or info.get('private') or info.get('gated') or info.get('cardData',{}).get('license')!=LICENSE:raise RuntimeError('public/license/revision changed')
    tree=budget.json(f'https://huggingface.co/api/datasets/{DATASET}/tree/{REV}/data')
    actual={z['path']:(z.get('size'),z.get('lfs',{}).get('oid')) for z in tree if z.get('path','').endswith('.parquet')}
    if actual!=FILES:raise RuntimeError('pinned file tree mismatch')

def read_first(pf,n):
    if pf.schema_arrow.names!=['text']:raise RuntimeError('unexpected dataset schema')
    out=[];groups=[]
    for k in range(pf.num_row_groups):
        groups.append(k)
        for batch in pf.iter_batches(batch_size=256,row_groups=[k],columns=['text'],use_threads=False):
            out.extend(batch.column(0).to_pylist()[:n-len(out)])
            if len(out)==n:return out,groups
    raise RuntimeError('insufficient exact raw rows')

def normalized(s):
    # Conservative normalized identity ignoring case, punctuation and whitespace.
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))

def eligible(s):
    if not isinstance(s,str):return None,'non_text'
    # Trim boundary whitespace only, keep original internal characters verbatim.
    s=s.strip()
    if len(s)<64 or len(s)>4096:return None,'length'
    if not s.isascii():return None,'non_ascii'
    if any(ord(c)<32 and c not in '\n\t\r' or ord(c)==127 for c in s):return None,'control_char'
    if not normalized(s):return None,'no_words'
    return s,None

def select(rows,seen_raw,seen_norm):
    kept=[];reasons=Counter();nsha=[]
    for raw_idx,text in enumerate(rows):
        s,reason=eligible(text)
        if reason:reasons[reason]+=1;continue
        b=s.encode('ascii');h=digest(b);n=digest(normalized(s).encode())
        if h in seen_raw:reasons['duplicate_exact']+=1;continue
        if n in seen_norm:reasons['duplicate_normalized']+=1;continue
        seen_raw.add(h);seen_norm.add(n);kept.append((raw_idx,b));nsha.append(n)
    return kept,dict(reasons),nsha

def arrays(kept):
    tokens=[];offsets=[]
    for idx,b in kept:
        offsets.append((len(tokens),len(tokens)+len(b)+2))
        tokens.extend([BOS,*b,EOS])
    return np.asarray(tokens,dtype=np.uint16),np.asarray(offsets,dtype=np.int64)

def write(out):
    out.mkdir(parents=True,exist_ok=True);budget=Budget();verify_metadata(budget)
    rem={};meta={};pfs={}
    for path in FILES:
        r=Remote(path,budget);pf=pq.ParquetFile(r);rem[path]=r;pfs[path]=pf
        meta[path]={'size_bytes':FILES[path][0],'lfs_sha256':FILES[path][1],'num_rows':pf.metadata.num_rows,'row_groups':pf.num_row_groups,'schema':pf.schema_arrow.names}
    # Sample fixed first N rows of first train shard and the official validation shard.
    # All other shard contents untouched; footers only for exact dataset split counts.
    paths={'train':next(k for k in FILES if '/train-' in k),'validation':next(k for k in FILES if '/validation-' in k)}
    stats={'dataset':DATASET,'revision':REV,'license':LICENSE,'public_nongated':True,'schema':'text','byte_vocab':VOCAB,'ascii_only':True,'special_ids':{'BOS':BOS,'EOS':EOS,'PAD':PAD,'SEP':SEP},'strict_network_budget_upper_bound_bytes':LIMIT,'sampling':'first fixed N rows of first official train shard and first N official validation rows, no resampling after filter; other train shards metadata only','source_files':meta,'official_split_rows':{'train':sum(v['num_rows'] for k,v in meta.items() if '/train-' in k),'validation':sum(v['num_rows'] for k,v in meta.items() if '/validation-' in k)},'splits':{},'final_generated_or_read':False,'dedup':'Sampled train first; exact SHA of boundary-trimmed ASCII story plus normalized casefolded alphanumeric-word whitespace SHA. Validation rejected if matches sampled train or earlier validation. No full-corpus near-duplicate guarantee.','metric':'ASCII byte=character; BPC = next-token CE nats / ln(2), score ASCII targets only, exclude BOS/EOS/PAD; tokenizer fixed V260, no learned vocab.'}
    raw_seen=set();norm_seen=set();all_norm={};all_raw={}
    for split,path in paths.items():
        raw,rg=read_first(pfs[path],PLAN[split]);kept,reasons,normalized_shas=select(raw,raw_seen,norm_seen);all_norm[split]=set(normalized_shas);all_raw[split]={digest(b) for _,b in kept}
        if len(kept)<int(.5*PLAN[split]):raise RuntimeError('more than half ineligible; report rather than silently resample')
        a,o=arrays(kept);fn=out/f'{split}.npy';of=out/f'{split}_offsets.npy';np.save(fn,a,allow_pickle=False);np.save(of,o,allow_pickle=False)
        lens=[len(b) for _,b in kept];active=sorted(set(int(x) for x in a if x<128))
        stats['splits'][split]={'source_file':path,'first_raw_rows':len(raw),'read_rowgroups':rg,'retained_stories':len(kept),'excluded':reasons,'ascii_characters':sum(lens),'total_tokens_with_bos_eos':len(a),'mean_chars_per_story':sum(lens)/len(lens),'min_chars':min(lens),'max_chars':max(lens),'active_ascii_ids':active,'ordered_source_row_digest':digest(json.dumps([i for i,_ in kept],separators=(',',':')).encode()),'ordered_raw_story_digest':digest('\n'.join(digest(b) for _,b in kept).encode()),'ordered_normalized_story_digest':digest('\n'.join(normalized_shas).encode()),'data_sha256':digest(fn.read_bytes()),'offsets_sha256':digest(of.read_bytes())}
    assert not all_norm['train']&all_norm['validation'] and not all_raw['train']&all_raw['validation']
    stats['sample_cross_split_exact_overlap']=0;stats['sample_cross_split_normalized_overlap']=0
    stats['range_bytes_received']=sum(r.received for r in rem.values());stats['network_budget_reserved_bytes']=budget.used;stats['metadata_conservative_reserved_bytes']=budget.metadata;stats['range_bytes_by_file']={k:r.received for k,r in rem.items()}
    assert stats['range_bytes_received']==budget.ranges and budget.used<=LIMIT
    # Arrays are local restricted benchmark data, never raw text or full stories in published stage.
    (out/'stats.json').write_text(json.dumps(stats,indent=2)+'\n');return stats

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();print(json.dumps(write(a.out),indent=2))
