"""Unit-only checks, no train/dev/final file reads or generated command execution."""
import torch
import torch.nn.functional as F
from train_r2_balanced import action_balance, balanced_agent_loss, agent_loss

def fixture():
    torch.manual_seed(31)
    z=torch.randn(3,5,260,dtype=torch.float64)
    y=torch.tensor([[10,65,88,258,256],[11,66,88,258,256],[12,66,88,258,256]])
    valid=torch.tensor([[True,True,True,True,False]]*3)
    completion=torch.tensor([[False,True,True,True,False]]*3)
    action=torch.tensor([[False,True,False,False,False]]*3)
    return z,y,valid,completion,action

def test_no_balance_is_bitwise_original_loss_and_gradient():
    z,y,v,c,a=fixture()
    for objective in ("record_lm","completion_action"):
        for w in (None,torch.ones(260)):
            x=z.clone().requires_grad_();q=z.clone().requires_grad_()
            l=agent_loss(x,y,v,c,a,objective,1.0);r=balanced_agent_loss(q,y,v,c,a,objective,1.0,w,"inverse_frequency_global")
            assert torch.equal(l,r)
            assert torch.equal(torch.autograd.grad(l,x)[0],torch.autograd.grad(r,q)[0])

def test_inverse_frequency_training_only():
    train=[{"action":"A"}]*6+[{"action":"B"}]*2
    w,s=action_balance(train,"inverse_frequency")
    assert s["A"]["count"]==6 and s["B"]["count"]==2
    assert abs(float(w[65])-2/3)<1e-7 and float(w[66])==2.0
    assert abs(6*float(w[65])+2*float(w[66])-8)<1e-6
    assert int((w>0).sum())==2
    assert torch.equal(w,action_balance(list(reversed(train)),"inverse_frequency")[0])
    assert action_balance(train,"none")==(None,{})
    try:action_balance([],"inverse_frequency")
    except ValueError:pass
    else:raise AssertionError("empty train accepted")

def test_weighted_ce_exact_mask_and_gradients():
    z,y,v,c,a=fixture();w,_=action_balance([{"action":"A"}]*6+[{"action":"B"}]*2,"inverse_frequency")
    x=z.clone().requires_grad_()
    l=balanced_agent_loss(x,y,v,c,a,"completion_action",1.0,w)
    first=F.cross_entropy(x[a],y[a],reduction="none")
    manual=F.cross_entropy(x[c],y[c])+(first*w[y[a]]).sum()/w[y[a]].sum()
    assert torch.allclose(l,manual,atol=1e-7,rtol=1e-7)
    g=torch.autograd.grad(l,x)[0]
    assert torch.count_nonzero(g[~c])==0
    z2=z.clone();z2[~c]+=123.0
    assert torch.equal(l,balanced_agent_loss(z2,y,v,c,a,"completion_action",1.0,w))
    bad=y.clone();bad[a]=67
    try:balanced_agent_loss(z,bad,v,c,a,"completion_action",1.0,w)
    except ValueError:pass
    else:raise AssertionError("unseen target accepted")

def test_global_weighted_auxiliary_expected_mass_and_mask():
    train=[{"action":"A"}]*6+[{"action":"B"}]*2
    w,stats=action_balance(train,"inverse_frequency_global")
    for label,s in stats.items():
        assert abs(s["count"]*s["weight"]/len(train)-0.5)<1e-7
    z,y,v,c,a=fixture();x=z.clone().requires_grad_()
    l=balanced_agent_loss(x,y,v,c,a,"completion_action",1.0,w,"inverse_frequency_global")
    first=F.cross_entropy(x[a],y[a],reduction="none")
    manual=F.cross_entropy(x[c],y[c])+(first*w[y[a]]).sum()/int(a.sum())
    self_normalized=balanced_agent_loss(x,y,v,c,a,"completion_action",1.0,w,"inverse_frequency")
    assert torch.allclose(l,manual,atol=1e-7,rtol=1e-7)
    assert not torch.allclose(l,self_normalized,atol=1e-7,rtol=1e-7)
    assert torch.count_nonzero(torch.autograd.grad(l,x)[0][~c])==0
    z2=z.clone();z2[~c]+=123.0
    assert torch.equal(l,balanced_agent_loss(z2,y,v,c,a,"completion_action",1.0,w,"inverse_frequency_global"))

if __name__=="__main__":
    test_no_balance_is_bitwise_original_loss_and_gradient()
    test_inverse_frequency_training_only()
    test_weighted_ce_exact_mask_and_gradients()
    test_global_weighted_auxiliary_expected_mass_and_mask()
    print("4 isolated class-balanced tests passed")
