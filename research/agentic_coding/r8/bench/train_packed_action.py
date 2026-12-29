"""R8 single fixed packed-prefix neural action diagnostic.
Reuse exact R7 model/optimizer/sampler/action loss; pack only visible T512
prefix within native T256 byte cap. No code/argument objective or generation.
The reconstructed markers authorize classical diagnostics only; an additional
independent R8 neural marker is mandatory before training.
"""
from __future__ import annotations
import argparse,hashlib,json,random,resource,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1];R7=ROOT.with_name("r7");R2=ROOT.with_name("r2")
sys.path.insert(0,str(R7/"bench"))
import train_context_action as r7
from train_context_action import (Record,CLASSES,PARAMS,SEED,STEPS,BATCH,V,align,
    model_for as transformer_for,build_model,select_indices,make_batch,action_logits,
    selection_digest,input_digest,counts_zero,update_counts,expected,verify_counts,
    initialization_digest,evaluate,lr_schedule,sha256,checkpoint_write,json_write)
sys.path.insert(0,str(ROOT/"bench"))
from pack_visible_context import pack,POLICY

PIN_BASELINE_SOURCE="d199ab7777e9a7891a75fd99a4de71694605ec0a023f77e54f859f6fdcea11cf"
PIN_PACK_SOURCE="068b34c882fc185714e6a0e7e7e282a25d01e73e2da68a90e2b5ea81060a7960"
PIN_PACK_TEST="683eb4ef15caaf13d7d2cc9b82249dce170cdea307eabf5fac88a6e9308b7843"
PIN_RECONSTRUCTED_MARKER="93204ecf86819f7e5c7414c86a214be1db48d7f00b55abbff729b64520e932b8"
PIN_CLASSICAL_MARKER="01244c7464f59c74c22f75226a350901b3a5165e2714bba531b35108c8d3acf5"
PIN_CLASSICAL_AGGREGATE="31925cd1b11244649cfd30b16e899a5052c84aa9c7c826058b4382649bd33cd4"
PIN_BASELINE_REPORTS={"T256-s701.json":"f56f7eb189863db5e795125ae07e091bdda79245d30bf3c1abde2a48b46391ff",
                      "T512-s701.json":"b3e09f57abd4d0d6a47f44f8963b3b45e869aeb181966ebec51bfdc7c981f21f",
                      "matched_summary.json":"23dfc85cf14bb9c33f469354115491d51ae74e801a6d55704f2c60a7cc90ea72"}
PIN_PREP={"prepare_trajectories.py":"9518e3a88f98884ea132eaf6df1fb13f41a892f868b93ee3e265149115cc2ed1",
          "test_prepare.py":"73c35c6761eea3fcf6c02d5c18c255825f212fd4e43eaa7f26cb443707ad1922"}
PIN_PACKED_DRY={'native256': {'100': {'selection_digest': 'c27d724cb59701f7a4e058c3b5d299d1ece56e0ce07085183c9bbd1b89825586',
                       'input_digest': '839661a8867f0222b1e2f4b081095ce980d80ab3d0863078e8957350ab867c0d',
                       'counts': {'actions': 800,
                                  'visible_positions': 152166,
                                  'processed_positions': 155200,
                                  'padding_positions': 3034,
                                  'by_action': {'R': 160, 'W': 160, 'T': 160, 'S': 160, 'O': 160}},
                       'unique_records': 648},
               '200': {'selection_digest': 'e3971b6021f9095490e21f432002b45f3e0e38d49c2b771774cc15a1c7887caa',
                       'input_digest': '49b6fa1e033dd34cbba6e6d7c0233005d821fecaa739435550f739f55fb1e3c4',
                       'counts': {'actions': 1600,
                                  'visible_positions': 304774,
                                  'processed_positions': 310400,
                                  'padding_positions': 5626,
                                  'by_action': {'R': 320, 'W': 320, 'T': 320, 'S': 320, 'O': 320}},
                       'unique_records': 1094},
               '300': {'selection_digest': 'e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68',
                       'input_digest': 'a5bd15c39c8659d2fa5299606db43ba149e99b18049a2063b524f2db15283459',
                       'counts': {'actions': 2400,
                                  'visible_positions': 457108,
                                  'processed_positions': 465600,
                                  'padding_positions': 8492,
                                  'by_action': {'R': 480, 'W': 480, 'T': 480, 'S': 480, 'O': 480}},
                       'unique_records': 1426}},
 'native512': {'100': {'selection_digest': 'c27d724cb59701f7a4e058c3b5d299d1ece56e0ce07085183c9bbd1b89825586',
                       'input_digest': '15997f16e76f50da96bc8e7b6ae2ae64271a0c465c8f4abe54a802102248cefc',
                       'counts': {'actions': 800,
                                  'visible_positions': 352182,
                                  'processed_positions': 360000,
                                  'padding_positions': 7818,
                                  'by_action': {'R': 160, 'W': 160, 'T': 160, 'S': 160, 'O': 160}},
                       'unique_records': 648},
               '200': {'selection_digest': 'e3971b6021f9095490e21f432002b45f3e0e38d49c2b771774cc15a1c7887caa',
                       'input_digest': '6023adcca98b83515e771cf4dce00b00996dcd2d9dd7a16cd97e21e87a85e732',
                       'counts': {'actions': 1600,
                                  'visible_positions': 705798,
                                  'processed_positions': 720000,
                                  'padding_positions': 14202,
                                  'by_action': {'R': 320, 'W': 320, 'T': 320, 'S': 320, 'O': 320}},
                       'unique_records': 1094},
               '300': {'selection_digest': 'e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68',
                       'input_digest': '35e0ce5621f15323b891cb188c0e1042e04e68150e2d6a1fda298c4a2cca135c',
                       'counts': {'actions': 2400,
                                  'visible_positions': 1058628,
                                  'processed_positions': 1080000,
                                  'padding_positions': 21372,
                                  'by_action': {'R': 480, 'W': 480, 'T': 480, 'S': 480, 'O': 480}},
                       'unique_records': 1426}},
 'packed256': {'100': {'selection_digest': 'c27d724cb59701f7a4e058c3b5d299d1ece56e0ce07085183c9bbd1b89825586',
                       'input_digest': '5a2a0a33f5a8af5914d8b8f5a775cb2bb075b028a9823abd5811d7a4dee53f83',
                       'counts': {'actions': 800,
                                  'visible_positions': 132940,
                                  'processed_positions': 155200,
                                  'padding_positions': 22260,
                                  'by_action': {'R': 160, 'W': 160, 'T': 160, 'S': 160, 'O': 160}},
                       'unique_records': 648},
               '200': {'selection_digest': 'e3971b6021f9095490e21f432002b45f3e0e38d49c2b771774cc15a1c7887caa',
                       'input_digest': 'c0bda7f4b877e4cfac3a543beef78041f5b2d84fdf6b243651d16b49ee5718c4',
                       'counts': {'actions': 1600,
                                  'visible_positions': 264606,
                                  'processed_positions': 310400,
                                  'padding_positions': 45794,
                                  'by_action': {'R': 320, 'W': 320, 'T': 320, 'S': 320, 'O': 320}},
                       'unique_records': 1094},
               '300': {'selection_digest': 'e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68',
                       'input_digest': 'a94abcb547fd318075e2aa7d07a48789e4ec4c5c2f22af19337dcdc088f92605',
                       'counts': {'actions': 2400,
                                  'visible_positions': 398487,
                                  'processed_positions': 465600,
                                  'padding_positions': 67113,
                                  'by_action': {'R': 480, 'W': 480, 'T': 480, 'S': 480, 'O': 480}},
                       'unique_records': 1426}},
 'train_coverage': {'n': 3348,
                    'native_visible': 624752,
                    'packed_visible': 526441,
                    'cap_violations': 0},
 'dev_coverage': {'n': 837,
                  'native_visible': 155703,
                  'packed_visible': 122726,
                  'cap_violations': 0}}

def source_hashes():
    sources=r7.source_hashes()
    files={"r8/train_packed_action.py":Path(__file__),
           "r8/test_train_packed_action.py":ROOT/"bench"/"test_train_packed_action.py",
           "r8/pack_visible_context.py":ROOT/"bench"/"pack_visible_context.py",
           "r8/test_pack_visible_context.py":ROOT/"bench"/"test_pack_visible_context.py",
           "r8/packing_aggregate.json":ROOT/"bench"/"packing_aggregate.json",
           "r8/packed_sampler_dry.json":ROOT/"bench"/"packed_sampler_dry.json"}
    files.update({f"r7/prior/{n}":R7/"observations"/"neural_context"/n for n in PIN_BASELINE_REPORTS})
    sources.update({k:sha256(p) for k,p in files.items()})
    return sources

def verify_baseline_sources(sources):
    if any(sources.get(k)!=v for k,v in r7.PIN_SOURCES.items()):
        raise ValueError("frozen R7 backbone source drift")
    checks={"r7/train_context_action.py":PIN_BASELINE_SOURCE,"r8/pack_visible_context.py":PIN_PACK_SOURCE,
            "r8/test_pack_visible_context.py":PIN_PACK_TEST,"r8/packing_aggregate.json":PIN_CLASSICAL_AGGREGATE,
            **{f"r7/prior/{k}":v for k,v in PIN_BASELINE_REPORTS.items()}}
    if any(sources.get(k)!=v for k,v in checks.items()):raise ValueError("baseline/pack source drift")

def check_reconstructed_inputs(data,classical_marker):
    """Classical scope only. This is not sufficient authorization to train."""
    original=sha256(data/"trajectory_review_approval.json")
    classic=sha256(classical_marker)
    if original!=PIN_RECONSTRUCTED_MARKER or classic!=PIN_CLASSICAL_MARKER:
        raise ValueError("reconstruction/classical marker changed")
    a=json.loads((data/"trajectory_review_approval.json").read_text())
    b=json.loads(classical_marker.read_text())
    if a.get("approved") is not True or a.get("reconstructed_from_previous_approval_sha256")!=r7.PIN_MARKER:
        raise ValueError("original reconstruction provenance mismatch")
    if b.get("approved") is not True or b.get("original_approval_sha256")!=original or b.get("source_sha256")!=PIN_PACK_SOURCE or b.get("policy")!=POLICY:
        raise ValueError("classical review scope/source mismatch")
    if any(sha256(data/k)!=v or a["reviewed_source_hashes"].get(k)!=v for k,v in PIN_PREP.items()):
        raise ValueError("fixed target reserve source drift")
    for k,v in r7.PIN_DATA.items():
        if sha256(data/k)!=v or a["hashes"].get(k)!=v:raise ValueError("real train/dev exact byte pin mismatch")
    return original,classic

def check_neural_review(approval,sources,reconstructed,classical,name):
    verify_baseline_sources(sources)
    if reconstructed!=PIN_RECONSTRUCTED_MARKER or classical!=PIN_CLASSICAL_MARKER:raise ValueError("prior marker mismatch")
    a=json.loads(Path(approval).read_text())
    if a.get("approved") is not True or a.get("scope")!="R8 packed prompt-only restricted next-action neural diagnostic only":
        raise ValueError("separate R8 neural reviewer approval required")
    if (a.get("source_hashes")!=sources or a.get("data_hashes")!=r7.PIN_DATA or a.get("sampler")!=PIN_PACKED_DRY or
        a.get("reconstructed_review_sha256")!=reconstructed or a.get("classical_packing_review_sha256")!=classical or
        a.get("allowed_models")!=["transformer"] or name not in a["allowed_models"]):
        raise ValueError("R8 exact model/source/data/sampler review mismatch")

def verified_rows(data,split,context):
    """Read only explicitly named train/dev. Validate JSONL/NPY equality, then
    strip target text in original R7 align() before any model input.
    """
    if split not in ("train","dev") or context not in (256,512):raise ValueError("invalid train/dev route")
    stem=f"{split}_{context}"
    rows=[json.loads(s) for s in (data/f"{stem}.jsonl").read_text().splitlines() if s]
    expected_count={("train",256):3348,("train",512):3349,("dev",256):837,("dev",512):837}
    if len(rows)!=expected_count[(split,context)]:raise ValueError("row count drift")
    for row in rows:
        if not row["prompt"] or not row["completion"] or row["completion"][0]!=row["action"] or 1+len((row["prompt"]+row["completion"]).encode("utf8"))>context:
            raise ValueError("invalid reviewed target boundary")
    rebuilt=np.asarray([t for row in rows for t in [257,*(row["prompt"]+row["completion"]).encode("utf8"),258]],dtype=np.uint16)
    if not np.array_equal(rebuilt,np.load(data/f"{stem}.npy",allow_pickle=False)):
        raise ValueError("reviewed JSONL/NPY bytes differ")
    return rows

def packed_records(data):
    """Returns original native256, native512 and packed prompt-only aligned
    records. Pack called with two visible values only, never record label/key.
    """
    sets={}
    repositories={}
    for split,labels in (("train",r7.EXPECTED_TRAIN),("dev",r7.EXPECTED_DEV)):
        l=verified_rows(data,split,256);r=verified_rows(data,split,512)
        repositories[split]={row["repository"].lower() for row in l+r}
        a=align(l,r,labels,256);b=align(l,r,labels,512)
        packed=[]
        for q,v in zip(a,b):
            if q.key!=v.key or q.label!=v.label:raise ValueError("matched label/key drift")
            native=bytes(q.tokens[1:]).decode("utf8")
            long=bytes(v.tokens[1:]).decode("utf8")
            result=pack(long,len(native.encode("utf8")))
            toks=(257,*result.encode("utf8"))
            if len(toks)>len(q.tokens):raise ValueError("packed visible cap exceeded")
            packed.append(Record(q.key,q.label,toks))
        sets[split]=(a,b,packed)
    if repositories["train"]&repositories["dev"]:raise ValueError("repository split overlap")
    if {q.key for q in sets["train"][0]}&{q.key for q in sets["dev"][0]}:raise ValueError("train/dev call overlap")
    return sets

def dry_metadata(data,classical_marker):
    """No model training, generation or evaluation, only reconstruct draws."""
    reconstructed,classical=check_reconstructed_inputs(data,classical_marker)
    sets=packed_records(data)
    train256,train512,train=sets["train"];dev256,dev512,dev=sets["dev"]
    indices=select_indices(train256)
    if not np.array_equal(indices,select_indices(train512)) or not np.array_equal(indices,select_indices(train)):
        raise ValueError("original example selection drift")
    metadata={}
    for name,rows in (("native256",train256),("native512",train512),("packed256",train)):
        metadata[name]={str(k):v for k,v in expected(rows,indices,{100,200,300}).items()}
    for ctx in (256,512):
        if metadata[f"native{ctx}"]!=r7.PIN_SAMPLER[str(ctx)]:raise ValueError("recovered R7 sampler mismatch")
    for point in ("100","200","300"):
        native=metadata["native256"][point];p=metadata["packed256"][point]
        if p["selection_digest"]!=native["selection_digest"] or p["unique_records"]!=native["unique_records"] or p["counts"]["by_action"]!=native["counts"]["by_action"] or p["counts"]["processed_positions"]>native["counts"]["processed_positions"]:
            raise ValueError("packed selection/position budget violation")
    for split,rows in (("train",sets["train"]),("dev",sets["dev"])):
        native,_,packed=rows
        metadata[split+"_coverage"]={"n":len(native),"native_visible":sum(len(q.tokens) for q in native),
                                     "packed_visible":sum(len(q.tokens) for q in packed),
                                     "cap_violations":sum(len(p.tokens)>len(q.tokens) for q,p in zip(native,packed))}
    return train,dev,indices,metadata,reconstructed,classical

def build_backbone(name):
    """Same diagnostic interface for future separately reviewed model arms.
    Current gate authorizes Transformer only; other names require a new review.
    """
    if name=="transformer":return transformer_for(256)
    if name not in ("spinor","spinor_local"):raise ValueError("unknown backbone")
    return build_model(name,V,target_params=250000,max_seq_len=256)

def load_pinned(args):
    sources=source_hashes()
    # New neural review required before any actual model training.
    reconstructed,classical=check_reconstructed_inputs(args.data,args.classical_marker)
    check_neural_review(args.approval,sources,reconstructed,classical,args.name)
    train,dev,indices,meta,reconstructed,classical=dry_metadata(args.data,args.classical_marker)
    if meta!=PIN_PACKED_DRY:raise ValueError("reviewed exact packed sampler drift")
    return train,dev,indices,sources,reconstructed,classical

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",default="transformer",choices=("transformer","spinor","spinor_local"))
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--classical-marker",type=Path,required=True)
    ap.add_argument("--approval",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--resume",action="store_true");ap.add_argument("--stop-after",type=int)
    args=ap.parse_args()
    if args.stop_after is not None and not 1<=args.stop_after<=STEPS:raise ValueError("invalid stop-after")
    if str(torch.__version__)!="2.7.1+cpu":raise ValueError("baseline torch version drift")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    train,dev,indices,sources,reconstructed,classical=load_pinned(args)
    model=build_backbone(args.name);initial=initialization_digest(model)
    if initial!=r7.PIN_INITIALIZATION or sum(p.numel() for p in model.parameters() if p.requires_grad)!=PARAMS:
        raise ValueError("prior Transformer initialization or parameter count drift")
    opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),weight_decay=.01)
    conf=dict(name=args.name,context="packed256",seed=SEED,steps=STEPS,batch=BATCH,threads=1,lr=.003,eval_every=100,
              objective="restricted 5-class CE at true visible prefix end; no code/argument CE",params=PARAMS,
              model_config=model.config,initialization_digest=initial,data_hashes=r7.PIN_DATA,source_hashes=sources,
              reconstructed_review_sha256=reconstructed,classical_packing_review_sha256=classical,review_sha256=sha256(args.approval),torch=str(torch.__version__),
              position_policy="same R7 dynamic right pad to longest packed visible prefix, no native cap exceeded",
              classes=list(CLASSES),pack_policy=POLICY,prior_r7_commit="045d4a5a1ac602574b060272fac8ce5244d130ea")
    run_dir=args.out/f"{args.name}-packed256-action-s701";run_dir.mkdir(parents=True,exist_ok=True)
    cp=run_dir/"checkpoint.pt";start=0;counts=counts_zero();sel="00"*32;inp="00"*32;trace=[];times=[];losses=[]
    if args.resume:
        last=torch.load(cp,map_location="cpu",weights_only=True)
        if last["config"]!=conf:raise ValueError("checkpoint provenance mismatch")
        model.load_state_dict(last["model"]);opt.load_state_dict(last["optimizer"]);torch.set_rng_state(last["rng"])
        start=last["step"];counts=last["counts"];sel=last["selection_digest"];inp=last["input_digest"]
        trace=last["trace"];times=last["times"];losses=last["losses"]
        if len(times)!=start or len(losses)!=start:raise ValueError("checkpoint step mismatch")
    elif cp.exists():raise FileExistsError(cp)
    else:trace.append(dict(step=0,dev=evaluate(model,dev)))
    end=STEPS if args.stop_after is None else args.stop_after
    if not start<=end<=STEPS:raise ValueError("invalid resumed range")
    expect=expected(train,indices,{0,start,end,100,200,300})
    verify_counts(counts,sel,inp,expect[start])
    if [q["step"] for q in trace]!=[0,*range(100,start+1,100)]:raise ValueError("checkpoint trace coverage mismatch")
    for q in trace[1:]:verify_counts(q["counts"],q["selection_digest"],q["input_digest"],expect[q["step"]])
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g["lr"]=lr_schedule(step,STEPS,.003)
        ix=indices[step];x,l,y=make_batch(train,ix)
        sel=selection_digest(sel,step,train,ix);inp=input_digest(inp,step,x,l,y)
        update_counts(counts,x,l,y);loss=F.cross_entropy(action_logits(model,x,l),y)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(loss.detach()))
        if (step+1)%100==0 or step+1==end:
            verify_counts(counts,sel,inp,expect[step+1])
            if (step+1)%100==0:
                trace.append(dict(step=step+1,counts=json.loads(json.dumps(counts)),selection_digest=sel,input_digest=inp,dev=evaluate(model,dev)))
                print(json.dumps(trace[-1],allow_nan=False),flush=True)
            checkpoint_write(cp,dict(config=conf,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,times=times,losses=losses,counts=counts,selection_digest=sel,input_digest=inp))
    if end<STEPS:return
    _,_,_,post_sources,post_reconstructed,post_classical=load_pinned(args)
    if (post_sources,post_reconstructed,post_classical,sha256(args.approval))!=(sources,reconstructed,classical,conf["review_sha256"]):
        raise ValueError("post-run source/data/marker drift")
    report=dict(config=conf,trace=trace,counts=counts,unique_records=expect[STEPS]["unique_records"],selection_digest=sel,input_digest=inp,
                source_data_rechecked=True,train_seconds=sum(times),peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                params_positions_proxy=6*PARAMS*counts["processed_positions"],
                note="Restricted five-class prompt-only diagnostic; no full-vocab/generation/code/argument/command correctness. Same examples/model init as published R7, restored pinned CPU torch. Packed <= native input cap, positions may decline; not iso-FLOPs or controlled hardware speed.")
    json_write(run_dir/"report.json",report)
if __name__=="__main__":main()
