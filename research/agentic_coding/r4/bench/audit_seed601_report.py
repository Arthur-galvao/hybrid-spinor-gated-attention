"""Aggregate-only check for preregistered R4 seed601 Transformer run."""
import argparse,json
from pathlib import Path
EXPECTED_DIGEST="0f5729ae98c5c4a040d88c9d033f2a5e474cf887efdccffa6a2017cc2e5bca04"
EXPECTED={"steps":600,"records":2400,"processed_positions":614400,"valid_positions":200596,
          "completion_positions":21120,"action_positions":2400,"padding_positions":413804,
          "supervised_positions":21120,"aux_action_positions":2400,
          "action_targets":{"R":590,"W":581,"T":609,"S":620},"categories":{"op":1173,"k":1227}}
def audit(report):
    c=report["config"];d=report["dev"];o=d["model"]["all"]
    assert c["source"]=="repair_r4" and c["schedule"]=="repair_only" and c["name"]=="transformer"
    assert (c["target"],c["seed"],c["context"],c["batch"],c["steps"],c["threads"])==(250000,601,256,4,600,1)
    assert c["objective"]=="completion_action" and c["decode_count"]==24
    assert report["sample_digest"]==EXPECTED_DIGEST and report["counts"]==EXPECTED
    assert report["unique_train_records_sampled"]==2009 and report["total_train_records"]==6400
    assert d["split"]=="dev" and d["tasks"]==24 and d["source_hashes"]==c["expected_dev_hashes"]
    return {"verified_sampler_digest":report["sample_digest"],"counts":report["counts"],"params":c["params"],
            "train_seconds":report["train_seconds"],"eval_seconds":report["eval_seconds"],"median_positions_s":report["median_positions_s"],
            "mean_last20_train_loss":sum(report["losses"][-20:])/20,"closed_loop_dev_cases":d["tasks"],
            "model":d["model"],"generation":d["generation"],"baseline_same_cases":d["baseline_same_cases"],
            "note":"Synthetic R4 dev only; no final, no model weights, no raw records."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("report",type=Path);a=p.parse_args()
    print(json.dumps(audit(json.loads(a.report.read_text())),indent=2,allow_nan=False))
