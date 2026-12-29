"""Conservative repository license evidence from public GitHub metadata; historical source commit not assured."""
import json,urllib.request,concurrent.futures,glob
from datetime import datetime,timezone
from pathlib import Path
P=Path(__file__).resolve().parent
rows=[json.loads(l) for f in sorted(P.glob("raw_group_*.jsonl")) for l in f.open()]
repos=sorted({r['repository'] for r in rows})
fn=P/'repo_license_current.json'
data=json.loads(fn.read_text()) if fn.exists() else {}
def get(repo):
 if repo in data:return repo,data[repo]
 url=f"https://api.github.com/repos/{repo}"
 try:
  req=urllib.request.Request(url,headers={"Accept":"application/vnd.github+json","User-Agent":"spinor-data-research"})
  with urllib.request.urlopen(req,timeout=20) as r:
   j=json.load(r)
   x={"spdx":(j.get("license") or {}).get("spdx_id"),"source":url,"default_branch":j.get("default_branch"),"observed_at":datetime.now(timezone.utc).date().isoformat(),"historical_base_commit_verified":False}
 except Exception as e:
  x={"spdx":None,"source":url,"error":str(e),"historical_base_commit_verified":False}
 return repo,x
with concurrent.futures.ThreadPoolExecutor(4) as ex:
 for name,x in ex.map(get,repos):
  print(name,x['spdx'],x.get('error',''),flush=True)
  data[name]=x
fn.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
