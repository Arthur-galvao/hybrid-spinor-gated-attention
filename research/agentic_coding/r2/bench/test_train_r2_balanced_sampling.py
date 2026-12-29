"""Pure sampling/mask tests; no raw corpus or final reads."""
import numpy as np
import torch
from train_r2_balanced_sampling import (group_train_actions,record_indices,sampled_agent_batch,batch_rows,sampling_summary,agent_batch,agent_loss)

def rows():
    labels=["R"]*20+["W"]*5+["O"]*4+["T"]*2+["S"]
    return [{"action":a,"prompt":f"x{i}:","completion":a+str(i)} for i,a in enumerate(labels)]

def test_original_uniform_records_bitwise():
    train=rows(); groups=group_train_actions(train)
    for seed in (301,302):
        for s in (3,7,11):
            actual,indices=sampled_agent_batch(train,groups,4,64,seed,s,"uniform_records")
            expected=agent_batch(train,4,64,seed,s)
            assert all(torch.equal(a,b) for a,b in zip(actual,expected))
            assert indices==np.random.default_rng(np.random.SeedSequence([seed,s,7723])).integers(0,len(train),size=4).tolist()
            z=torch.randn(4,64,260)
            assert torch.equal(agent_loss(z,*actual[1:],"completion_action"),agent_loss(z,*expected[1:],"completion_action"))

def test_uniform_classes_deterministic_and_known_train_rows():
    train=rows();groups=group_train_actions(train)
    for s in range(3,100,4):
        actual,indices=sampled_agent_batch(train,groups,4,64,301,s,"uniform_classes")
        expected=batch_rows([train[i] for i in indices],64)
        assert all(torch.equal(a,b) for a,b in zip(actual,expected))
        assert indices==record_indices(groups,len(train),4,301,s,"uniform_classes")
        assert all(0<=i<len(train) for i in indices)
        assert int(actual[-1].sum())==4
        assert int((actual[-1]&~actual[-2]).sum())==0

def test_train_class_uniformity_and_coverage():
    train=rows();groups=group_train_actions(train)
    counts={a:0 for a in groups};unique={a:set() for a in groups}
    assert sum(map(len,groups.values()))==len(train)
    for s in range(3,8000,4):
        ii=record_indices(groups,len(train),4,301,s,"uniform_classes")
        for i in ii:
            a=train[i]["action"];counts[a]+=1;unique[a].add(i)
    summary=sampling_summary(groups,counts,unique)
    assert sum(counts.values())==8000
    assert all(abs(n/8000-0.2)<0.025 for n in counts.values())
    assert all(0<d["coverage_fraction"]<=1 for d in summary.values())
    assert all(d["sampled"]>=d["unique_train_rows"] for d in summary.values())
    try:record_indices({"R":[0]},1,4,301,3,"uniform_classes")
    except ValueError:pass
    else:raise AssertionError("missing class accepted")

if __name__=="__main__":
    test_original_uniform_records_bitwise()
    test_uniform_classes_deterministic_and_known_train_rows()
    test_train_class_uniformity_and_coverage()
    print("3 isolated class-balanced sampling tests passed")
