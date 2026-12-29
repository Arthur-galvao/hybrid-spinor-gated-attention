"""Deterministic synthetic unit tests only; no corpus, final, or training runs."""
import math
import torch
from torch.nn import functional as F
from delta_spinor import matrix_memory,DecoupledMemory,build_model,VARIANTS,HALF_LIVES

def fixture():
    torch.manual_seed(17)
    q,k=[F.normalize(torch.randn(2,11,4,8),dim=-1) for _ in range(2)]
    v=torch.randn(2,11,4,20)
    alpha=torch.rand(2,11,4,8)*.2+.8
    e=torch.rand(2,11,4,8);w=torch.rand(2,11,4,20)
    return q,k,v,alpha,e,w

def test_recurrence_against_explicit_matrix():
    q,k,v,a,e,w=fixture()
    y,state=matrix_memory(q,k,v,a,e,w)
    m=torch.zeros(2,4,20,8);out=[]
    eye=torch.eye(8)
    for t in range(11):
        kt=k[:,t];et=e[:,t]*kt
        erase_matrix=eye-et.unsqueeze(-1)@kt.unsqueeze(-2)
        m=(m*a[:,t].unsqueeze(-2))@erase_matrix+(w[:,t]*v[:,t]).unsqueeze(-1)@kt.unsqueeze(-2)
        out.append((m@q[:,t].unsqueeze(-1)).squeeze(-1))
    assert torch.allclose(y,torch.stack(out,1),rtol=1e-5,atol=1e-6)
    assert torch.allclose(state,m,rtol=1e-5,atol=1e-6)
    # Exact erase-only and write-only on a unit key, no unintended other-column edit.
    zq=torch.tensor([[[[1.,0.]]]]);zv=torch.tensor([[[[8.,9.]]]]);ones=torch.ones_like(zq)
    initial=torch.tensor([[[[3.,5.],[7.,11.]]]])
    _,erased=matrix_memory(zq,zq,zv,ones,ones,torch.zeros_like(zv),initial)
    assert torch.equal(erased,torch.tensor([[[[0.,5.],[0.,11.]]]]))
    _,written=matrix_memory(zq,zq,zv,ones,torch.zeros_like(zq),torch.ones_like(zv),initial)
    assert torch.equal(written,torch.tensor([[[[11.,5.],[16.,11.]]]]))

def test_chunk_state_reset_and_gradients():
    z=fixture();full,state=matrix_memory(*z)
    ya,sa=matrix_memory(*(x[:,:5] for x in z))
    yb,sb=matrix_memory(*(x[:,5:] for x in z),initial_state=sa)
    assert torch.equal(torch.cat((ya,yb),1),full)
    assert torch.equal(sb,state)
    again,_=matrix_memory(*z)
    assert torch.equal(again,full)
    solo,_=matrix_memory(*(x[:1] for x in z))
    assert torch.equal(solo,full[:1])
    x=[v.clone().requires_grad_() for v in z]
    y,state=matrix_memory(*x);loss=y.square().mean()+state.square().mean()
    grads=torch.autograd.grad(loss,x)
    assert all(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)

def test_gate_initialization_and_reset():
    torch.manual_seed(101);m=DecoupledMemory(80,"decoupled")
    expected=torch.tensor([2**(-1/t) for t in HALF_LIVES]).repeat_interleave(8)
    assert torch.allclose(m.alpha.bias.sigmoid(),expected,atol=1e-7,rtol=1e-7)
    assert torch.equal(m.erase.bias.sigmoid(),torch.full((32,),0.5))
    assert torch.equal(m.write.bias.sigmoid(),torch.full((80,),0.5))
    z=torch.randn(2,9,80)
    out1=m(z);_,state=m.forward_with_state(z)
    continued,_=m.forward_with_state(z,state)
    assert not torch.equal(out1,continued)
    assert torch.equal(out1,m(z))

def test_full_model_matched_params_init_causality_grad():
    torch.manual_seed(701);a=build_model(VARIANTS[0])
    torch.manual_seed(701);b=build_model(VARIANTS[1])
    torch.manual_seed(701);c=build_model(VARIANTS[2])
    assert a.state_dict().keys()==b.state_dict().keys()==c.state_dict().keys()
    assert all(torch.equal(v,b.state_dict()[k]) and torch.equal(v,c.state_dict()[k]) for k,v in a.state_dict().items())
    n=sum(p.numel() for p in a.parameters() if p.requires_grad)
    assert n==sum(p.numel() for p in b.parameters() if p.requires_grad)==sum(p.numel() for p in c.parameters() if p.requires_grad)
    assert abs(n/250000-1)<.01
    assert a.config["memory_layer_parameters"]==sum(p.numel() for p in a.attn.parameters())
    x=torch.randint(0,260,(2,13));z=x.clone();z[:,7:]=torch.randint(0,260,z[:,7:].shape)
    y=a(x);yb=b(x);yc=c(x)
    assert y.shape==(2,13,260) and torch.isfinite(y).all() and torch.isfinite(yc).all()
    assert torch.allclose(y,yb,atol=1e-6,rtol=1e-6)
    assert not torch.equal(y,yc)
    for m in (a,b,c):
        full=m(x)
        assert torch.allclose(full[:,:7],m(z)[:,:7],atol=2e-5,rtol=2e-5)
        assert torch.allclose(full[:,:7],m(x[:,:7]),atol=2e-5,rtol=2e-5)
        pad=torch.cat((x[:,:7],torch.full((2,6),256,dtype=x.dtype)),dim=1)
        assert torch.allclose(full[:,:7],m(pad)[:,:7],atol=2e-5,rtol=2e-5)
        full.square().mean().backward()
        grads=[p.grad for p in m.attn.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert m.attn.erase.weight.grad.abs().sum()>0 and m.attn.write.weight.grad.abs().sum()>0

if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    test_recurrence_against_explicit_matrix()
    test_chunk_state_reset_and_gradients()
    test_gate_initialization_and_reset()
    test_full_model_matched_params_init_causality_grad()
    print("4 R9 Delta-Spinor test groups passed")
    for name in VARIANTS:
        torch.manual_seed(701);m=build_model(name);print(name,m.config)
