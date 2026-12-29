"""Train-only record sampler for R2 (no heldout access). Independent of frozen R1."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"data"))
from prepare_agent import generate,tok
PAD,BOS,EOS=256,257,258

def records(data=BASE/"data"):
    rows=generate(12000,"train",834)
    # Direct regeneration of published synthetic training stream, fail closed
    # if generation settings or source data changed.
    expected=np.asarray([t for r in rows for t in tok(r)],dtype=np.uint16)
    actual=np.load(data/"agent_train.npy",allow_pickle=False)
    if not np.array_equal(expected,actual):
        raise ValueError("declared training records do not reconstruct train array")
    return rows

def agent_batch(rows,batch_size,context,seed,step):
    """Return right-padded tokens and valid/completion/first-action target masks."""
    ids=np.random.default_rng(np.random.SeedSequence([seed,step,7723])).integers(0,len(rows),size=batch_size)
    x=np.full((batch_size,context),PAD,dtype=np.int64)
    y=x.copy()
    valid=np.zeros((batch_size,context),dtype=bool)
    completion=valid.copy()
    action=valid.copy()
    for j,i in enumerate(ids):
        row=rows[int(i)]
        prefix=[BOS,*row["prompt"].encode("utf8")]
        response=[*row["completion"].encode("utf8"),EOS]
        seq=prefix+response
        l=len(seq)-1
        if l>context:
            raise ValueError("record cannot fit context; no silent truncation")
        x[j,:l]=seq[:-1]; y[j,:l]=seq[1:]
        valid[j,:l]=True
        completion[j,len(prefix)-1:l]=True
        action[j,len(prefix)-1]=True
    return tuple(torch.from_numpy(v) for v in (x,y,valid,completion,action))

def agent_loss(logits,y,valid,completion,action,objective,action_weight=1.0):
    """Both objectives use identical model positions, masks differ intentionally.

    Completion-only is completion/EOS mean + action_weight*first action mean;
    full stream LM is all unpadded next-token mean. First-action term uses the
    full vocabulary, not restricted R/W/T/S logits. No loss on padded targets.
    """
    if objective not in ("record_lm","completion_action"):
        raise ValueError("unknown objective")
    z=logits.reshape(-1,logits.shape[-1]); targets=y.reshape(-1)
    if objective=="record_lm":
        m=valid.reshape(-1); return F.cross_entropy(z[m],targets[m])
    c=completion.reshape(-1); a=action.reshape(-1)
    return F.cross_entropy(z[c],targets[c])+action_weight*F.cross_entropy(z[a],targets[a])
