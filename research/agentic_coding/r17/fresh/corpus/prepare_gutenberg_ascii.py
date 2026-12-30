"""Offline fixed public-domain corpus conversion; no network or code execution."""
import argparse, hashlib, json, re, random, unicodedata, zipfile
from pathlib import Path
import numpy as np
ARCHIVE_SHA="2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
URL="https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
SOURCES={"train": ("austen-emma","austen-persuasion","austen-sense","chesterton-brown","chesterton-thursday","melville-moby_dick"),"dev":("carroll-alice","edgeworth-parents")}
DEATHS={"austen":1817,"chesterton":1936,"melville":1891,"carroll":1898,"edgeworth":1849}
TOTAL={"train":1991367,"dev":216152}
COUNTS={"train":2211,"dev":240}
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):return sha(p.read_bytes())
def norm(b):return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",b.decode("ascii")).casefold())).encode()
def alloc(total,weights):
    den=sum(weights); q=[total*w//den for w in weights]
    order=sorted(range(len(wts:=weights)),key=lambda i:(-(total*wts[i]%den),i))
    for i in order[:total-sum(q)]:q[i]+=1
    assert sum(q)==total
    return q
def clean(b):
    assert not any(x not in {9,10,13} and not 32<=x<127 for x in b)
    t=b.replace(b"\r\n",b"\n").replace(b"\r",b"\n")
    header,sep,t=t.partition(b"\n")
    assert sep and header.startswith(b"[") and header.endswith(b"]")
    t=t.strip()
    assert b"project gutenberg" not in t.lower()
    return t
def prepare(archive,out):
    assert archive.stat().st_size==4251829 and file_sha(archive)==ARCHIVE_SHA
    out.mkdir(parents=True,exist_ok=False)
    meta={"dataset":"nltk/gutenberg-selections","revision":"sha256:"+ARCHIVE_SHA,"license":"public domain","public_nongated":True,"ascii_only":True,"byte_vocab":260,"final_generated_or_read":False,"source_url":URL,"download_bytes":4251829,"source_metadata_url":"https://github.com/nltk/nltk_data/blob/gh-pages/index.xml","source_documentation":"https://www.nltk.org/book/ch02","upstream_license":"https://www.gutenberg.org/policy/license.html","normalization":"ASCII identity; CRLF/CR to LF; remove first bracketed editorial-title line and strip whole-source outer whitespace. Contiguous prefix per document; no semantic labels, no specials. Chunk boundaries artificial, not stories.","sampling":"Train proportional source-length allocation to fixed 1991367 chars and 2211 nearly equal chunks by largest remainder. Dev 108076 chars per source,120 chunks per source; fixed one T64 window per chunk using random.Random925401. No sampling by model performance.","excluded":"All non-allowlisted files, incl Bryant/Burgess author death dates insufficient for conservative life+70, Chesterton-ball footer, religious/poetry/play works, README. All selected authors died before 1940; works published pre-1928. Original NLTK package declares public domain; trademark not asserted.","splits":{},"documents":{}}
    seen={}
    with zipfile.ZipFile(archive) as z:
        assert sum(x.file_size for x in z.infolist())==11802669
        for split,names in SOURCES.items():
            raw=[z.read("gutenberg/"+n+".txt") for n in names]
            docs=[clean(b) for b in raw]; lens=list(map(len,docs))
            quota=alloc(TOTAL[split],lens) if split=="train" else [108076,108076]
            counts=alloc(COUNTS[split],quota) if split=="train" else [120,120]
            chunks=[]; table=[]
            for n,b,t,k,c in zip(names,raw,docs,quota,counts):
                assert len(t)>=k and k>=65*c
                start=0; ci=len(chunks)
                for size in alloc(k,[1]*c):
                    chunks.append(t[start:start+size]);start+=size
                assert start==k
                table.append(dict(name=n,author_death=DEATHS[n.split("-")[0]],source_sha256=sha(b),clean_source_sha256=sha(t),clean_size=len(t),kept_prefix=k,first_chunk=ci,n_chunks=c,kept_sha256=sha(t[:k])))
            rh=[sha(b) for b in chunks];nh=[sha(norm(b)) for b in chunks]
            assert len(set(rh))==len(rh)==len(set(nh))==COUNTS[split]
            a=np.frombuffer(b"".join(chunks),dtype=np.uint8).astype(np.uint16)
            o=np.array([0]+list(np.cumsum([len(b) for b in chunks])),dtype=np.int64)
            np.save(out/(split+".npy"),a,allow_pickle=False);np.save(out/(split+"_offsets.npy"),o,allow_pickle=False)
            meta["splits"][split]=dict(retained_stories=len(chunks),stored_raw_tokens=len(a),ascii_characters=len(a),eligible_context64_stories=len(chunks),eligible_context64_window_starts=int(sum(np.diff(o)-64)),data_sha256=file_sha(out/(split+".npy")),offsets_sha256=file_sha(out/(split+"_offsets.npy")),ordered_raw_story_digest=sha("\n".join(rh).encode()),ordered_normalized_story_digest=sha("\n".join(nh).encode()),min_chars=min(map(len,chunks)),max_chars=max(map(len,chunks)))
            meta["documents"][split]=table;seen[split]=(set(rh),set(nh),chunks)
    assert set(n.split("-")[0] for n in SOURCES["train"]).isdisjoint(n.split("-")[0] for n in SOURCES["dev"])
    meta["sample_cross_split_exact_overlap"]=len(seen["train"][0]&seen["dev"][0]);meta["sample_cross_split_normalized_overlap"]=len(seen["train"][1]&seen["dev"][1])
    assert meta["sample_cross_split_exact_overlap"]==meta["sample_cross_split_normalized_overlap"]==0
    o=np.load(out/"dev_offsets.npy",allow_pickle=False);rng=random.Random(925401)
    starts=np.asarray([rng.randrange(int(x),int(y)-64) for x,y in zip(o[:-1],o[1:])],dtype=np.int64)
    np.save(out/"dev_windows.npy",starts,allow_pickle=False)
    meta["fixed_dev_windows"]=dict(seed=925401,context=64,n=len(starts),target_characters=64*len(starts),sha256=file_sha(out/"dev_windows.npy"))
    train_docs=[]
    for doc in meta["documents"]["train"]:
        i=doc["first_chunk"];train_docs.append(b"".join(seen["train"][2][i:i+doc["n_chunks"]]))
    eval_65=[b[int(s-o[i]):int(s-o[i])+65] for i,(s,b) in enumerate(zip(starts,seen["dev"][2]))]
    meta["dev_fixed_65byte_exact_occurrences_train"]=sum(any(b in d for d in train_docs) for b in eval_65)
    assert meta["dev_fixed_65byte_exact_occurrences_train"]==0
    (out/"stats.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();prepare(a.archive,a.out)
