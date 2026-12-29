"""Isolated R6 dispatch/initialization/provenance tests, no training/data reads."""
import torch
from train_linear_pointer_workflow import (build_model, source_hashes, confirm_pins, PINNED_DATA, PINNED_CODE, parser, validate_args)
from pointer_copy import build_pointer

def test_frozen_pins():
    h=source_hashes()
    confirm_pins(PINNED_DATA,PINNED_CODE,h)
    for key in ("r6/arch/linear_copy.py","r5/train_pointer_workflow.py","r5/arch/pointer_copy.py","r1/arch/models.py"):
        bad=dict(h);bad[key]="x"
        try:confirm_pins(PINNED_DATA,PINNED_CODE,bad)
        except ValueError:pass
        else:raise AssertionError("source drift accepted "+key)

def test_matched_copy_budget_and_init():
    torch.manual_seed(401);a=build_pointer("transformer",250000,128,8,"copy")
    torch.manual_seed(401);b=build_model("transformer_kernel_pointer_copy",260,250000,128)
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())==249122
    assert a.state_dict().keys()==b.state_dict().keys()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    x=torch.tensor([[257,65,66,65,67,0,256]])
    la,lb=a(x),b(x)
    assert la.shape==lb.shape==(1,7,260)
    assert torch.isfinite(la).all() and torch.isfinite(lb).all()
    assert not torch.equal(la,lb)
    assert torch.allclose(lb.exp().sum(-1),torch.ones(1,7),atol=1e-6)

def test_fixed_protocol():
    args=parser().parse_args(["--name","transformer_kernel_pointer_copy","--source","workflow_r3","--seed","401","--schedule","code1_workflow1","--objective","completion_action"])
    validate_args(args)
    args.steps=300
    try:validate_args(args)
    except ValueError:pass
    else:raise AssertionError("changed budget accepted")

if __name__=="__main__":
    torch.set_num_threads(1)
    test_frozen_pins()
    test_matched_copy_budget_and_init()
    test_fixed_protocol()
    print("3 isolated R6 trainer tests passed")
