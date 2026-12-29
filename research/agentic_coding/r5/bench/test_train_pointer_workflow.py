"""Isolated R5 dispatch/pin/matched-init checks, no data/model training or final."""
import torch
from train_pointer_workflow import (build_model, source_hashes, confirm_pins, PINNED_DATA, PINNED_CODE, parser, validate_args)

def test_frozen_pins():
    h=source_hashes()
    confirm_pins(PINNED_DATA,PINNED_CODE,h)
    bad=dict(PINNED_DATA);bad["train_128.npy"]="x"
    try:confirm_pins(bad,PINNED_CODE,h)
    except ValueError:pass
    else:raise AssertionError("data drift accepted")
    bad=dict(h);bad["r1/arch/models.py"]="x"
    try:confirm_pins(PINNED_DATA,PINNED_CODE,bad)
    except ValueError:pass
    else:raise AssertionError("pointer base drift accepted")
    bad=dict(h);bad["r5/arch/pointer_copy.py"]="x"
    try:confirm_pins(PINNED_DATA,PINNED_CODE,bad)
    except ValueError:pass
    else:raise AssertionError("pointer source drift accepted")

def test_matched_budget_and_init():
    torch.manual_seed(401);a=build_model("transformer_pointer_copy",260,250000,128)
    torch.manual_seed(401);b=build_model("transformer_pointer_scrambled",260,250000,128)
    na=sum(p.numel() for p in a.parameters());nb=sum(p.numel() for p in b.parameters())
    assert na==nb and abs(na/250000-1)<.01
    assert a.state_dict().keys()==b.state_dict().keys()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    x=torch.tensor([[257,65,66,65,67,0,256]])
    la,lb=a(x),b(x)
    assert la.shape==lb.shape==(1,7,260)
    assert torch.isfinite(la).all() and torch.isfinite(lb).all()
    assert not torch.equal(la,lb)
    assert torch.allclose(la.exp().sum(-1),torch.ones(1,7),atol=1e-6)
    assert torch.allclose(lb.exp().sum(-1),torch.ones(1,7),atol=1e-6)

def test_protocol_validation():
    args=parser().parse_args(["--name","transformer_pointer_copy","--source","workflow_r3","--seed","401","--schedule","code1_workflow1","--objective","completion_action"])
    validate_args(args)
    args.steps=300
    try:validate_args(args)
    except ValueError:pass
    else:raise AssertionError("changed budget accepted")

if __name__=="__main__":
    torch.set_num_threads(1)
    test_frozen_pins()
    test_matched_budget_and_init()
    test_protocol_validation()
    print("3 isolated R5 trainer tests passed")
