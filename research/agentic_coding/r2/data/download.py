import pyarrow.parquet as pq
import range_io as m
import json
from pathlib import Path
m.URL='https://huggingface.co/datasets/SWE-at-Scale/SWE-at-Scale-Trajectories/resolve/5b07a4343abee4680f5ff28cf10ef2d38eb11059/data/train-00000-of-00001.parquet'
m.N=44729640;m.LIMIT=18000000
PICKS=[0,1,2,3,4,5,6,18,29,34,42]
r=m.Remote();p=pq.ParquetFile(r)
assert p.metadata.num_rows==2723 and p.num_row_groups==43
# Only upstream train file. Omit gold patch and reasoning even in projected schema (ranges may contain co-located bytes).
cols=["trajectory_id","repository","domain","messages.list.element.role","messages.list.element.content","messages.list.element.tool_call_id","messages.list.element.tool_calls","code_language","task_type_l1"]
for i in PICKS:
 d=p.read_row_group(i,columns=cols).to_pylist()
 print(i,len(d),len({x['repository'] for x in d}),r.downloaded,flush=True)
 Path(f'raw_group_{i:02}.jsonl').write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in d))
Path("download_stats.json").write_text(json.dumps({"revision":"5b07a4343abee4680f5ff28cf10ef2d38eb11059","file":m.URL,"download_range_bytes":r.downloaded,"row_groups":PICKS,"official_train_rows":2723,"official_val_accessed":False},indent=2)+"\n")
