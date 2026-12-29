"""R4 dev-only paired inference intervention over an immutable local seed601 checkpoint.
Candidate commands depend only on visible inventory and fixed DSL vocabulary.
No hidden state, gold patch, test outcomes or oracle used in candidate scoring.
"""
from __future__ import annotations
import argparse,hashlib,json,re,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from train_repair import ROOT,R3,source_hashes,sha256,atomic_json
from arch.models_r3 import build_model
from model_eval import (SOURCE,V,BOS,EOS,PAD,COMMAND_RESERVE,load_dev_tasks,choose_cases,
                        generate_dsl,reference_for_cases,group_scores)
from repair_env import RepairEnv,OPS,KS,FILE_RE,parse_command

PROTOCOL={"context":256,"max_steps":12,"max_tokens":32,"cases":24,"case_seed":4617,
          "baseline_seed":42017,"threads":1,"score":"mean log probability of command UTF-8 bytes including newline and EOS",
          "tie_break":"lexicographic command ascending","candidate_set":"all visible inventory files: R; W op each of 5; W k each of 4; T:all; S:all"}

def candidate_commands(prompt):
    # Read ONLY visible inventory header. Do not parse issue target outputs or H history.
    m=re.match(r"^P=p[0-9a-f]{7};files=([^;]+);fix=",prompt)
    if not m:raise ValueError("Malformed visible inventory header")
    names=m.group(1).split(",")
    if not 1<=len(names)<=4 or len(set(names))!=len(names) or any(not re.fullmatch(FILE_RE,k) for k in names):
        raise ValueError("Malformed inventory")
    cmds=["T:all\n","S:all\n"]
    for f in names:
        cmds.append(f"R:{f}\n")
        cmds.extend(f"W:{f}:op:{op}\n" for op in OPS)
        cmds.extend(f"W:{f}:k:{k}\n" for k in KS)
    result=tuple(sorted(cmds))
    if len(result)!=10*len(names)+2 or len(set(result))!=len(result):
        raise ValueError("Candidate count/uniqueness mismatch")
    if any(parse_command(c) is None for c in result):
        raise ValueError("Invalid enumerated command")
    return result

class Counted(torch.nn.Module):
    def __init__(self,model):
        super().__init__();self.base=model;self.calls=0;self.positions=0
    def forward(self,x):
        self.calls+=1;self.positions+=x.numel()
        return self.base(x)

def device_of(model):
    try:return next(model.parameters()).device
    except StopIteration:return torch.device("cpu")

def check_shape(z,x):
    if z.shape!=(x.shape[0],x.shape[1],V) or not torch.isfinite(z).all():
        raise ValueError("Expected finite B,T,260 causal logits")

@torch.inference_mode()
def score_candidates(model,prompt,context=256,max_tokens=32):
    """Complete command candidate scoring, not just action-token masking."""
    prefix=[BOS,*prompt.encode("utf8")]
    if len(prefix)+COMMAND_RESERVE+1>context:return None,{"context_limit":1}
    cmds=candidate_commands(prompt);device=device_of(model)
    # All finite commands fit fixed decoding budget, never truncate. EOS scored
    # but newline is the command terminator, matching observed training framing.
    targets=[[*(c.encode()),EOS] for c in cmds]
    if any(len(t)-1>max_tokens for t in targets):raise ValueError("Candidate exceeds fixed byte budget")
    sequences=[prefix+t for t in targets];maxlen=max(len(s)-1 for s in sequences)
    if maxlen>context:return None,{"context_limit":1}
    x=torch.full((len(cmds),maxlen),PAD,dtype=torch.long,device=device)
    for j,s in enumerate(sequences):x[j,:len(s)-1]=torch.tensor(s[:-1],dtype=torch.long,device=device)
    z=model(x);check_shape(z,x)
    # Check same action-boundary logits against prefix-only input with identical
    # batch/sequence shape. Candidate set and maxlen depend only on visible inventory.
    p=torch.full_like(x,PAD);p[:,:len(prefix)]=torch.tensor(prefix,dtype=torch.long,device=device)
    p_logits=model(p);check_shape(p_logits,p)
    start=len(prefix)-1;expected=p_logits[:,start]
    if not torch.allclose(z[:,start],expected,atol=1e-5,rtol=1e-4):
        raise ValueError("Causal/padding leak: candidate action-boundary logits differ")
    scores=[]
    for i,t in enumerate(targets):
        labels=torch.tensor(t,dtype=torch.long,device=device)
        # Score complete command with fixed length normalization, all 260 tokens.
        lp=F.log_softmax(z[i,start:start+len(t)],dim=-1)
        scores.append(float(lp.gather(1,labels[:,None]).mean()))
    # cmds sorted; max first occurrence implements lexical tie breaker.
    winner=max(range(len(cmds)),key=lambda j:scores[j])
    return cmds[winner],{"candidates_scored":len(cmds),"candidate_target_tokens":sum(map(len,targets)),
                         "candidate_batch_positions":x.numel(),"prefix_check_positions":p.numel(),
                         "legal_candidates":len(cmds)}

def run_arm(model,tasks,constrained):
    wrapped=Counted(model);wrapped.eval()
    scores=[];stops=Counter();cost=Counter();before=time.perf_counter()
    for task in tasks:
        env=RepairEnv(task,max_steps=PROTOCOL["max_steps"])
        while not env.done:
            prompt=env.prompt()
            if constrained:
                cmd,counts=score_candidates(wrapped,prompt,PROTOCOL["context"],PROTOCOL["max_tokens"])
                cost.update(counts)
                reason="context_limit" if cmd is None else "candidate_selected"
            else:
                cmd,reason=generate_dsl(wrapped,prompt,PROTOCOL["context"],PROTOCOL["max_tokens"])
            stops[reason]+=1
            if cmd is None:env.abort_context();break
            stops["attempted"]+=1
            if parse_command(cmd) is not None:stops["syntactic_valid"]+=1
            env.step(cmd)
        score=env.score()
        if constrained and score["invalid_commands"]:
            raise ValueError("Constrained enumeration produced illegal command")
        scores.append((task.category,score))
    elapsed=time.perf_counter()-before
    return scores,{"model_calls":wrapped.calls,"processed_positions":wrapped.positions,
                   "wall_seconds":elapsed,"command_counts":dict(stops),"candidate_compute":dict(cost)}

def paired(a,b):
    if len(a)!=len(b):raise ValueError("Paired sample mismatch")
    c=Counter()
    for (ka,x),(kb,y) in zip(a,b):
        if ka!=kb:raise ValueError("Paired category/order mismatch")
        c[("both_pass" if x["hidden_pass"] and y["hidden_pass"] else
           "unrestricted_only" if x["hidden_pass"] else "constrained_only" if y["hidden_pass"] else "both_fail")]+=1
    return {k:c[k] for k in ("both_pass","unrestricted_only","constrained_only","both_fail")}

def approval_payload(checkpoint,report):
    # No dev record or model scoring; hash immutable local checkpoint and aggregate old report.
    report=Path(report);c=json.loads(report.read_text())["config"]
    return {"source":"repair_r4_constrained_dev","protocol":PROTOCOL,
            "checkpoint_sha256":sha256(checkpoint),"prior_report_sha256":sha256(report),
            "decoder_source_sha256":sha256(Path(__file__)),"trainer_source_hashes":source_hashes(),
            "expected_dev_hashes":c["expected_dev_hashes"]}

def verify_approval(path,payload):
    x=json.loads(Path(path).read_text())
    if x.get("approved") is not True or any(x.get(k)!=v for k,v in payload.items()):
        raise ValueError("Independent constrained decode review missing/mismatched")
    return sha256(path)

def load_frozen(checkpoint,prior,payload):
    prior_config=prior["config"]
    if (prior_config["source"],prior_config["name"],prior_config["seed"],prior_config["target"],prior_config["context"],prior_config["steps"],prior_config["batch"],prior_config["objective"])!=(SOURCE,"transformer",601,250000,256,600,4,"completion_action"):
        raise ValueError("Wrong preregistered R4 seed601 checkpoint")
    if prior_config["source_hashes"]!=payload["trainer_source_hashes"]:
        raise ValueError("Existing training source hash drift")
    if (prior_config["decode_count"],prior_config["case_seed"],prior_config["baseline_seed"],prior_config["max_steps"],prior_config["decode_limit"])!=(24,4617,42017,12,32):
        raise ValueError("Original dev selection/budget mismatch")
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if state["config"]!=prior_config or state["step"]!=600 or state["sample_digest"]!=prior["sample_digest"] or state["counts"]!=prior["counts"]:
        raise ValueError("Checkpoint/report mismatch")
    model=build_model(prior_config["name"],V,target_params=prior_config["target"],max_seq_len=prior_config["context"])
    model.load_state_dict(state["model"],strict=True);model.eval()
    return model

@torch.inference_mode()
def evaluate_paired(model,tasks):
    # Only DEV tasks; pairing selection done by fixed existing function.
    if not tasks or any(t.split!="dev" for t in tasks):raise ValueError("Dev tasks only")
    selected=choose_cases(tasks,24,4617)
    a,ac=run_arm(model,selected,False);b,bc=run_arm(model,selected,True)
    baseline=reference_for_cases(selected,256,42017,12,32)
    return {"cases":len(selected),"unrestricted":group_scores(a),"constrained":group_scores(b),
            "paired_hidden_pass":paired(a,b),"unrestricted_compute":ac,"constrained_compute":bc,
            "baseline_same_cases":baseline}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--prior-report",type=Path,required=True)
    p.add_argument("--approval",type=Path,required=True)
    p.add_argument("--data",type=Path,default=ROOT/"env")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError("Do not overwrite paired result")
    payload=approval_payload(a.checkpoint,a.prior_report);approved_sha=verify_approval(a.approval,payload)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    prior=json.loads(a.prior_report.read_text());model=load_frozen(a.checkpoint,prior,payload)
    tasks,dev_hashes=load_dev_tasks(a.data,source=SOURCE)
    if dev_hashes!=payload["expected_dev_hashes"]:raise ValueError("Pinned dev source mismatch")
    result=evaluate_paired(model,tasks)
    if result["unrestricted"]!=prior["dev"]["model"] or result["baseline_same_cases"]!=prior["dev"]["baseline_same_cases"]:
        raise ValueError("Reproduced unrestricted/baseline aggregate differs from preregistered run")
    if approval_payload(a.checkpoint,a.prior_report)!=payload or sha256(a.approval)!=approved_sha:
        raise ValueError("Post-inference provenance drift")
    result.update(schema="repair_r4_constrained_paired_v1",source=SOURCE,split="dev",
                  protocol=PROTOCOL,source_pins=payload,approval_sha256=approved_sha,dev_hashes=dev_hashes,
                  note="Same checkpoint/cases/budgets; constrained inference scaffolding intervention, not architecture or training. No final, no raw commands, no hidden state used by scorer.")
    atomic_json(a.out,result);print(json.dumps(result,allow_nan=False))
if __name__=="__main__":main()
