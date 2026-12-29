"""Synthetic pure-GDN architecture tests; no training, corpus, or holdout."""
import torch
from torch.nn import functional as F
from delta_standalone import build_model, ScalarGatedMemory, models_r2

def test_exact_scalar_gdn_reference_and_reset():
    torch.manual_seed(701);m=ScalarGatedMemory(80)
    x=torch.randn(2,17,80);h=m.norm(x);B,T,_=x.shape
    q=F.normalize(m.wq(h).reshape(B,T,4,8).float(),dim=-1,eps=1e-6)
    k=F.normalize(m.wk(h).reshape(B,T,4,8).float(),dim=-1,eps=1e-6)
    v=m.wv(h).reshape(B,T,4,20).float()
    a=m.alpha(h).reshape(B,T,4,8).float().mean(-1,keepdim=True).sigmoid()
    beta=((m.erase(h).reshape(B,T,4,8).float().mean(-1,keepdim=True)+m.write(h).reshape(B,T,4,20).float().mean(-1,keepdim=True))*.5).sigmoid()
    y,s=models_r2.matrix_memory(q,k,v,a,beta,"delta")
    expected=m.wo(y.reshape(B,T,80)*m.out_gate(h).sigmoid())
    actual,state=m.forward_with_state(x)
    assert torch.allclose(actual,expected,atol=1e-6,rtol=1e-6)
    assert torch.allclose(state,s,atol=1e-6,rtol=1e-6)
    y1,s1=m.forward_with_state(x[:,:5]);y2,s2=m.forward_with_state(x[:,5:],s1)
    assert torch.allclose(torch.cat([y1,y2],dim=1),actual,atol=1e-6,rtol=1e-6)
    assert torch.allclose(s2,state,atol=1e-6,rtol=1e-6)
    continued,_=m.forward_with_state(x,state)
    assert not torch.equal(actual,continued)
    assert torch.equal(actual,m(x))

def test_budget_deterministic_no_attention():
    torch.manual_seed(701);a=build_model("standalone_gdn_tied")
    torch.manual_seed(701);b=build_model("standalone_gdn_tied")
    n=sum(p.numel() for p in a.parameters() if p.requires_grad)
    assert abs(n/250000-1)<.01 and n==a.config["parameters"]
    assert a.state_dict().keys()==b.state_dict().keys()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert len(a.blocks)==2 and all(isinstance(l.memory,ScalarGatedMemory) for l in a.blocks)
    for k,m in a.named_modules():
        assert not any(s in type(m).__name__.lower() for s in ("spinor","gqa","attention","tala"))
    assert a.emb.weight is not a.lm_head.weight
    assert a.config["memory_state_bytes_fp32_per_sequence_two_layers"]==5120

def test_actual_length_causality_gradient_batch_reset():
    torch.manual_seed(701);m=build_model("standalone_gdn_tied")
    x=torch.randint(0,260,(2,256));z=x.clone();z[:,200:]=torch.randint(0,260,z[:,200:].shape)
    pad=torch.cat((x[:,:200],torch.full((2,56),256)),dim=1)
    with torch.no_grad():
        full=m(x); changed=m(z); shorter=m(x[:,:200]);padded=m(pad);solo=m(x[:1])
        assert full.shape==(2,256,260) and torch.isfinite(full).all()
        assert torch.allclose(full[:,:200],changed[:,:200],atol=2e-5,rtol=2e-5)
        assert torch.allclose(full[:,:200],shorter,atol=2e-5,rtol=2e-5)
        assert torch.allclose(full[:,:200],padded[:,:200],atol=2e-5,rtol=2e-5)
        assert torch.allclose(full[:1],solo,atol=2e-5,rtol=2e-5)
        assert torch.equal(full,m(x))
        print("T256 prefix maximum differences",float((full[:,:200]-changed[:,:200]).abs().max()),float((full[:,:200]-shorter).abs().max()))
    y=m(x);y[:,199].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    for b in m.blocks:
        assert b.memory.alpha.weight.grad.abs().sum()>0 and b.memory.erase.weight.grad.abs().sum()>0 and b.memory.write.weight.grad.abs().sum()>0

if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    test_exact_scalar_gdn_reference_and_reset()
    test_budget_deterministic_no_attention()
    test_actual_length_causality_gradient_batch_reset()
    print("3 pure GDN standalone test groups passed")
    print(build_model("standalone_gdn_tied").config)
