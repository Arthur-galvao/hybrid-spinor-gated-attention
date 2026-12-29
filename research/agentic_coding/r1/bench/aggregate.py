"""Summarize matched token and overlapping train-time points, no extrapolation."""
import argparse,json,statistics
from pathlib import Path

def summarize(reports):
    buckets={}
    for p in reports:
        r=json.loads(p.read_text())
        buckets.setdefault(r["config"]["name"],[]).append(r)
    if not buckets: raise ValueError("No reports")
    flat=[r for rows in buckets.values() for r in rows]
    keys=("target","steps","context","batch","lr","threads","val_batches","eval_every","data_hashes","model_code_sha256","harness_sha256","upstream_code_hashes")
    for k in keys:
        if any(r["config"][k] != flat[0]["config"][k] for r in flat): raise ValueError(f"incompatible runs: {k}")
    shared_t=min(r["train_total_s"] for r in flat)
    shared_steps={r["trace"][-1]["step"] for r in flat}
    if len(shared_steps)!=1: raise ValueError("unequal steps")
    results={}
    for name,rows in buckets.items():
        seeds=[r["config"]["seed"] for r in rows]
        if len(set(seeds))!=len(seeds): raise ValueError("duplicate seeds")
        end=[r["trace"][-1] for r in rows]
        tpoint=[max((q for q in r["trace"] if q["train_time_s"]<=shared_t),key=lambda q:q["train_time_s"]) for r in rows]
        agent=[r["agent_eval"] for r in rows]
        results[name]=dict(seeds=seeds,params=rows[0]["config"]["params"],tokens=rows[0]["training_positions"],
          code_nll=[e["code_val_nll"] for e in end],agent_nll=[e["agent_val_nll"] for e in end],
          median_code_nll=statistics.median(e["code_val_nll"] for e in end),
          median_agent_nll=statistics.median(e["agent_val_nll"] for e in end),
          median_tokens_s=statistics.median(r["steady_median_tokens_s"] for r in rows),
          median_peak_process_rss_mib=statistics.median(r["peak_process_rss_mib"] for r in rows),
          median_train_time_s=statistics.median(r["train_total_s"] for r in rows),
          choice_accuracy=[a["constrained_action_correct"]/a["n"] for a in agent],unrestricted_action_accuracy=[a["unrestricted_first_byte_correct"]/a["n"] for a in agent],
          structured_valid_accuracy=[a["structured_valid"]/a["decoded"] for a in agent],
          exact_completion_accuracy=[a["completion_exact"]/a["decoded"] for a in agent],
          prior_observed_checkpoints_at_shared_training_seconds=tpoint)
    return dict(shared_training_seconds=shared_t,matched_tokens=next(iter(shared_steps))*flat[0]["config"]["context"]*flat[0]["config"]["batch"],results=results,
                note="At equal time, reports last completed checkpoint at/below shared shortest run duration (not continuous interpolation); different exact times shown. Not measured GPU speed or FLOP counts. Medians across seed runs; per-seed raw values retained.")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root",type=Path); p.add_argument("--out",type=Path,default=None)
    a=p.parse_args(); summary=summarize(sorted(a.root.glob("*/report.json")))
    out=json.dumps(summary,indent=2)
    if a.out:a.out.write_text(out+"\n")
    print(out)
