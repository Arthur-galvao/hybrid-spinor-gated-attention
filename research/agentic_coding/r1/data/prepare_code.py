"""Pinned public MIT dataset sample, read only selected parquet columns/ranges; no dataset code execution."""
import io,hashlib,json,urllib.request,random,re
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
REV="e7b053345de5afdd7999699ba040ebf65f77ef9f"
DS="PiotrSty/code-search-net-mit"
URL=f"https://huggingface.co/datasets/{DS}/resolve/{REV}/code_search_net_mit.parquet"
N=169397938
BLOCK=1024*1024
LIMIT=90*1024*1024
class Remote(io.RawIOBase):
    def __init__(self):
        self.pos=0; self.cache={}; self.downloaded=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos={0:n,1:self.pos+n,2:N+n}[whence]
        return self.pos
    def read(self,size=-1):
        end=min(N,self.pos+size if size>=0 else N)
        p=self.pos; out=[]
        while p<end:
            k=p//BLOCK; first=k*BLOCK; last=min(N,first+BLOCK)-1
            if k not in self.cache:
                if self.downloaded+last-first+1>LIMIT:raise ValueError("Network byte budget exceeded")
                cache_path=ROOT/"range_cache"/f"{k:03d}.bin"
                cache_path.parent.mkdir(exist_ok=True)
                if cache_path.exists(): b=cache_path.read_bytes()
                else:
                    req=urllib.request.Request(URL,headers={"Range":f"bytes={first}-{last}"})
                    with urllib.request.urlopen(req,timeout=60) as r:
                        expected=f"bytes {first}-{last}/{N}"
                        if r.status!=206 or r.headers.get("Content-Range")!=expected:
                            raise ValueError(f"Range not honored ({r.status}, {r.headers.get('Content-Range')})")
                        b=r.read(last-first+2)
                    if len(b)!=last-first+1:raise ValueError("Wrong range length")
                    cache_path.write_bytes(b)
                self.cache[k]=b;self.downloaded+=len(b)
            q=min(end,last+1);out.append(self.cache[k][p-first:q-first]);p=q
        self.pos=end
        return b"".join(out)
    def readinto(self,b):
        data=self.read(len(b)); b[:len(data)]=data; return len(data)

def main():
    r=Remote(); pf=pq.ParquetFile(r)
    print("n rowgroups",pf.num_row_groups,"cache bytes",r.downloaded,flush=True)
    sizes=[]
    for i in range(pf.num_row_groups):
        m=pf.metadata.row_group(i)
        sizes.append(m.total_byte_size)
    print("rows",pf.metadata.num_rows,"group sizes",sizes[:100],flush=True)
    # fixed row group picks independent of content, stratified by location
    picks=sorted(set([0,pf.num_row_groups//5,pf.num_row_groups//2,4*pf.num_row_groups//5,pf.num_row_groups-1]))
    print("picks",picks,flush=True)
    cols=["id","repo","path","url","split","language","docstring","code","record_sha256","license","license_class","license_source"]
    rows=[]
    for idx in picks:
        data=pf.read_row_group(idx,columns=cols).to_pylist()
        print("read",idx,len(data),"cache bytes",r.downloaded,flush=True)
        rows.extend(data)
    (ROOT/"raw_rows.jsonl").write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in rows))
    prepare(rows,r.downloaded,picks)

def prepare(rows,size,picks):
    # Train on upstream training ONLY (avoid official CodeSearchNet held-out benchmark).
    # Our holdout assigned by hash of repository within that training set.
    rng=random.Random(16148)
    rng.shuffle(rows)
    seen=set(); norm_seen=set(); shingle_index=defaultdict(list); other_sets=[]
    split_rows=defaultdict(list); reasons=Counter(); projects=defaultdict(set)
    # Explicit known benchmark/test markers, heuristic not a guarantee of broad decontamination.
    marker=re.compile(r"humaneval|human_eval|mbpp|swe[_-]bench|livecodebench|benchmark|codewars|leetcode|projecteuler",re.I)
    def shingles(s):
        tokens=re.findall(r"\w+|[^\s\w]",s)
        return {hashlib.blake2s(" ".join(tokens[i:i+5]).encode(),digest_size=8).digest() for i in range(max(0,len(tokens)-4))}
    for row in rows:
        if row.get("split")!="train": reasons["not_upstream_train"]+=1;continue
        if row.get("license")!="MIT" or row.get("license_class")!="permissive":reasons["not_mit"]+=1;continue
        code=row.get("code","").strip(); doc=(row.get("docstring") or "").strip()
        repo=row.get("repo","").lower();path=row.get("path","")
        if not code or not repo or not path or not row.get("license_source"):reasons["missing"]+=1;continue
        if marker.search(" ".join([repo,path,doc,code])):reasons["benchmark_marker"]+=1;continue
        raw=(doc+"\n\n"+code).encode("utf-8")
        if len(raw)<80 or len(raw)>8192:reasons["length"]+=1;continue
        norm=re.sub(r"\s+","",code)
        sha=hashlib.sha256(code.encode()).hexdigest(); nsh=hashlib.sha256(norm.encode()).hexdigest()
        if sha in seen or nsh in norm_seen:reasons["exact_norm_duplicate"]+=1;continue
        split="val" if int(hashlib.sha256(repo.encode()).hexdigest()[:8],16)%10<2 else "train"
        if len(split_rows[split]) >= (2400 if split=="train" else 600):continue
        ss=shingles(code)
        # Candidate retrieval via 8 lowest shingle hashes, then exact Jaccard.
        cand=set(j for h in sorted(ss)[:8] for j in shingle_index[h])
        if any(len(ss & other_sets[j])/max(1,len(ss | other_sets[j]))>=.8 for j in cand):
            reasons["near_duplicate"]+=1;continue
        seen.add(sha);norm_seen.add(nsh); index=len(other_sets);other_sets.append(ss)
        for h in sorted(ss)[:8]:shingle_index[h].append(index)
        split_rows[split].append((row,raw));projects[split].add(repo)
        if len(split_rows["train"])>=2400 and len(split_rows["val"])>=600:break
    assert projects["train"].isdisjoint(projects["val"])
    stats={"dataset":DS,"revision":REV,"url":URL,"download_range_bytes":size,"row_groups":picks,"byte_vocab":260,"raw_rows":len(rows),"exclusion_counts":dict(reasons),"splits":{},"limitations":"License attribution per card is repo-level, not file-level; no PII scrub or independent license verification. Exact and whitespace-normalized dedup; near-dedup Jaccard >=0.8 among candidates sharing one of eight lowest 5-token shingle hashes. No guarantee of all benchmark overlap removal; upstream validation/test excluded and marker heuristic."}
    for split,selected in split_rows.items():
        vals=np.asarray([x for _,raw in selected for x in [257,*raw,258]],dtype=np.uint16)
        fn=ROOT/f"code_{split}.npy";np.save(fn,vals)
        stats["splits"][split]={"records":len(selected),"repos":len(projects[split]),"tokens":len(vals),"languages":dict(Counter(row["language"] for row,_ in selected)),"sha256":hashlib.sha256(fn.read_bytes()).hexdigest(),"data_sources_sha256":hashlib.sha256("\n".join(row["url"] for row,_ in selected).encode()).hexdigest()}
        # local-only attribution metadata, never raw text or sources in public git.
        (ROOT/f"attribution_{split}.jsonl").write_text("".join(json.dumps({k:row[k] for k in ("id","repo","url","license_source","record_sha256")},sort_keys=True)+"\n" for row,_ in selected))
    if not split_rows["val"] or not split_rows["train"]:raise ValueError("Empty split")
    print(json.dumps(stats,indent=2));(ROOT/"code_stats.json").write_text(json.dumps(stats,indent=2)+"\n")
if __name__=="__main__":main()
