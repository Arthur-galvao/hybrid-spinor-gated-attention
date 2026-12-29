"""Public HF Dataset Viewer fixed sample; revision observed separately, API not immutable."""
import json, urllib.request, concurrent.futures, hashlib
from pathlib import Path
from prepare_code import prepare,ROOT,DS,REV
BASE=f"https://datasets-server.huggingface.co/rows?dataset=PiotrSty%2Fcode-search-net-mit&config=default&split=train&offset="
OFFSETS=[0,23100,41200,62000,81000,101000,123000,143000,166000,188000,210000,232000,252000,272000,292000,307000]
def get(offset):
    p=ROOT/f"viewer_{offset}.json"
    if offset==0: p=ROOT/"rows.probe"
    if p.exists(): b=p.read_bytes()
    else:
        try:
            with urllib.request.urlopen(BASE+str(offset)+"&length=100",timeout=35) as r:
                b=r.read(2_000_001)
            if len(b)>2_000_000: raise Exception("response over 2MB budget")
            p.write_bytes(b)
        except Exception as e:
            print("offset failure",offset,repr(e),flush=True);return [],0
    x=json.loads(b)
    assert x["num_rows_total"]==311005
    rows=[z["row"] for z in x["rows"] if not z["truncated_cells"]]
    print("offset",offset,"rows",len(rows),"+bytes",len(b),flush=True)
    return rows,len(b)
def main():
    # Concurrent independent offsets, no retries following access failure.
    rows=[];size=0
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        for r,n in ex.map(get,OFFSETS):rows.extend(r);size+=n
    prepare(rows,size,[])
    p=ROOT/"code_stats.json";s=json.loads(p.read_text());s["acquisition"]="HF public Dataset Viewer: fixed offsets, not immutable revision API; dataset head observed before sample, row sample hash/metadata pinned locally";s["viewer_offsets"]=OFFSETS;s["limitations"]+=" Viewer sample served against default branch; not a proof of exact pinned parquet source. Row record hashes preserved locally."
    p.write_text(json.dumps(s,indent=2)+"\n")
if __name__=="__main__":main()
