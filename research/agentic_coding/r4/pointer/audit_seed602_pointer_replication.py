"""Aggregate-only two-seed R4 matched copy vs scrambled summaries."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def audit(copy602,scramble602,prior601,dry):
    c=copy602["config"];s=scramble602["config"]
    assert copy602["schema"]==scramble602["schema"]=="repair_r4_pointer_replication_train_v1"
    assert c["name"]=="transformer_pointer_copy" and s["name"]=="transformer_pointer_scrambled"
    assert c["seed"]==s["seed"]==602 and c["params"]==s["params"]==249122
    assert copy602["sample_digest"]==scramble602["sample_digest"]==dry["sample_digest"]
    assert copy602["counts"]==scramble602["counts"]==dry["counts"]
    assert copy602["unique_train_records_sampled"]==scramble602["unique_train_records_sampled"]==dry["unique_records"]
    keys=("source","target","seed","params","context","batch","steps","threads","lr","objective","action_weight","decode_count","case_seed","baseline_seed","max_steps","decode_limit","lr_schedule","sampler","train_hashes","expected_dev_hashes","source_hashes","dry_seed602_sha256","baseline_report_sha256","copy_report_sha256","scrambled_report_sha256")
    assert all(c[k]==s[k] for k in keys)
    assert {k:v for k,v in c["model_config"].items() if k not in ("variant","copy_mode")}=={k:v for k,v in s["model_config"].items() if k not in ("variant","copy_mode")}
    for k in ("source_hashes","baseline_same_cases","selection","limits"):
        assert copy602["dev"][k]==scramble602["dev"][k]
    assert copy602["dev"]["baseline_same_cases"]==prior601["same_case_baselines"]
    out={"schema":"repair_r4_pointer_two_seed_summary_v1","cases_per_seed":24,"seed602_digest":dry["sample_digest"],
         "seed602_counts":dry["counts"],"seed601_counts":prior601["counts"],"same_case_baselines":prior601["same_case_baselines"],
         "seed601":{"copy":prior601["copy"],"scrambled":prior601["scrambled"]},"seed602":{}}
    for nm,r in (("copy",copy602),("scrambled",scramble602)):
        out["seed602"][nm]={"params":r["config"]["params"],"train_seconds":r["train_seconds"],"eval_seconds":r["eval_seconds"],
                            "median_positions_s":r["median_positions_s"],"last20_loss":sum(r["losses"][-20:])/20,
                            "dev":r["dev"]["model"],"generation":r["dev"]["generation"]}
    out["descriptive_seed_mean_hidden_pass"]={k:sum(out[f"seed{seed}"][k]["dev"]["all"]["hidden_pass_rate_at_submit"] for seed in (601,602))/2 for k in ("copy","scrambled")}
    out["note"]="Two matched training seeds, same 24 DEV cases across seeds; descriptive robustness, not 48 independent tasks or paired per-task significance. No final/raw; known pointer-copy mechanism, no real coding/novelty claim."
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("copy602",type=Path);p.add_argument("scrambled602",type=Path);p.add_argument("seed601",type=Path);a=p.parse_args()
    out=audit(json.loads(a.copy602.read_text()),json.loads(a.scrambled602.read_text()),json.loads(a.seed601.read_text()),json.loads((ROOT/"prospective_seed602_digest.json").read_text()))
    print(json.dumps(out,indent=2,allow_nan=False))
