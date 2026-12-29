"""Pair candidate and transformer by seed; report descriptive deltas only."""
from pathlib import Path
import json,statistics,argparse

def compare(root):
    reports=[json.loads(p.read_text()) for p in sorted(root.glob("*/report.json"))]
    base={r["config"]["seed"]:r for r in reports if r["config"]["name"]=="transformer"}
    names=sorted({r["config"]["name"] for r in reports} - {"transformer"})
    out={}
    for name in names:
        records=[]
        for r in reports:
            if r["config"]["name"]!=name: continue
            seed=r["config"]["seed"]
            if seed not in base: continue
            b=base[seed]
            for key in ("data_hashes","context","batch","steps","threads","harness_sha256","model_code_sha256","upstream_code_hashes"):
                if r["config"][key]!=b["config"][key]: raise ValueError(f"inconsistent pair {key}")
            v=r["trace"][-1]; bv=b["trace"][-1]
            a=r["agent_eval"]; ba=b["agent_eval"]
            if a["n"]!=ba["n"] or a["decoded"]!=ba["decoded"]: raise ValueError("evaluation coverage mismatch")
            ar={q["id"]:q for q in a["score_rows"]}; br={q["id"]:q for q in ba["score_rows"]}
            if ar.keys()!=br.keys(): raise ValueError("mismatched evaluation records")
            match={"win":0,"loss":0,"both_correct":0,"both_wrong":0}
            for k,q in ar.items():
                p=br[k]
                if q["expected_action"]!=p["expected_action"]: raise ValueError("mismatched labels")
                c=q["expected_action"]==q["constrained_choice"]
                bc=p["expected_action"]==p["constrained_choice"]
                match[("both_correct" if c else "both_wrong") if c==bc else ("win" if c else "loss")]+=1
            records.append(dict(seed=seed,code_nll_delta=v["code_val_nll"]-bv["code_val_nll"],agent_nll_delta=v["agent_val_nll"]-bv["agent_val_nll"],throughput_ratio=r["steady_median_tokens_s"]/b["steady_median_tokens_s"],
                 rss_ratio=r["peak_process_rss_mib"]/b["peak_process_rss_mib"],choice_delta_pp=100*(a["constrained_action_correct"]-ba["constrained_action_correct"])/a["n"],
                 unrestricted_delta_pp=100*(a["unrestricted_first_byte_correct"]-ba["unrestricted_first_byte_correct"])/a["n"],pair_counts=match))
        if records: out[name]=dict(n_pairs=len(records),pairs=records,median={k:statistics.median(q[k] for q in records) for k in records[0] if k not in ("seed","pair_counts")})
    return dict(results=out,limitations="Three seeds are descriptive, not a population confidence interval. Synthetic cases reuse fixed templates; don't pretend 1200 IID tasks. Throughput includes shared host load; no independent GPU data.")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root",type=Path); p.add_argument("--out",type=Path); a=p.parse_args(); s=json.dumps(compare(a.root),indent=2)
    if a.out: a.out.write_text(s+"\n")
    print(s)
