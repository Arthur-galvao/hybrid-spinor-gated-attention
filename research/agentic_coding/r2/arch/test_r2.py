import unittest
import torch
from torch.nn import functional as F
from .models_r2 import *

def oracle(q,k,v,a,b,rule):
    B,T,H,K=q.shape
    V=v.shape[-1]
    M=torch.zeros((B,H,V,K),dtype=q.dtype)
    I=torch.eye(K,dtype=q.dtype)
    ys=[]
    for t in range(T):
        outer_v=v[:,t].unsqueeze(-1)*k[:,t].unsqueeze(-2)
        outer_k=k[:,t].unsqueeze(-1)*k[:,t].unsqueeze(-2)
        A=a[:,t].unsqueeze(-1)*(I-b[:,t].unsqueeze(-1)*outer_k) if rule=='delta' else a[:,t].unsqueeze(-1)*I
        M=M@A+b[:,t].unsqueeze(-1)*outer_v
        ys.append(torch.einsum('bhvk,bhk->bhv',M,q[:,t]))
    return torch.stack(ys,1),M

class TestR2(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_delta_matches_independent_dense_oracle_and_grad(self):
        for rule in ('delta','additive'):
            for T in (1,7,33):
                torch.manual_seed(17)
                raw=[torch.randn((2,T,3,d),dtype=torch.float32,requires_grad=True) for d in (4,4,5,1,1)]
                q,k=map(lambda z:F.normalize(z,dim=-1),raw[:2])
                v,a,b=raw[2],raw[3].sigmoid(),raw[4].sigmoid()
                got,state=matrix_memory(q,k,v,a,b,rule)
                ref,ref_state=oracle(q,k,v,a,b,rule)
                self.assertTrue(torch.allclose(got,ref,rtol=1e-5,atol=2e-6))
                self.assertTrue(torch.allclose(state,ref_state,rtol=1e-5,atol=2e-6))
                grad=lambda y,m:torch.autograd.grad((y*y).sum()+(m*m).sum(),raw,retain_graph=True)
                for x,z in zip(grad(got,state),grad(ref,ref_state)):
                    self.assertTrue(torch.allclose(x,z,atol=1e-5,rtol=1e-4))

    def test_memory_overwrite_and_zero_gate(self):
        # same k receives changed value: delta overwrite succeeds, additive sums.
        q=k=torch.tensor([[[[1.,0.]],[[1.,0.]]]])
        v=torch.tensor([[[[2.]],[[3.]]]])
        a=b=torch.ones((1,2,1,1))
        delta,_=matrix_memory(q,k,v,a,b,'delta')
        add,_=matrix_memory(q,k,v,a,b,'additive')
        self.assertEqual(delta.flatten().tolist(),[2.,3.])
        self.assertEqual(add.flatten().tolist(),[2.,5.])
        zero,_=matrix_memory(q,k,v,a,b*0,'delta')
        self.assertEqual(zero.count_nonzero().item(),0)

    def test_memory_chunk_carry_and_amp_fp32(self):
        for rule in ('delta','additive'):
            torch.manual_seed(9)
            m=MatrixMemory(80,rule)
            x=torch.randn(2,32,80)
            y,s=m.forward_with_state(x)
            y1,s1=m.forward_with_state(x[:,:11])
            y2,s2=m.forward_with_state(x[:,11:],s1)
            self.assertTrue(torch.allclose(y,torch.cat((y1,y2),1),atol=1e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(s,s2,atol=1e-6,rtol=1e-5))
            with torch.autocast('cpu',dtype=torch.bfloat16):
                yy,ss=m.forward_with_state(x)
            self.assertEqual(ss.dtype,torch.float32)
            self.assertTrue(torch.isfinite(ss).all())
            self.assertTrue(torch.isfinite(yy).all())

    def test_budget_and_matched_initialization(self):
        for target in (250_000,500_000,1_000_000):
            models=[]
            for name in VARIANTS:
                torch.manual_seed(101)
                model=build_model(name,260,target)
                self.assertLess(abs(model.config['parameters']/target-1),0.003)
                models.append(model)
            self.assertEqual(models[0].config['parameters'],models[1].config['parameters'])
            for n,p in models[0].state_dict().items():
                self.assertTrue(torch.equal(p,models[1].state_dict()[n]),n)

    def test_causality_gradient_and_rules(self):
        torch.manual_seed(101)
        x=torch.randint(260,(2,35))
        x2=x.clone();x2[:,13:]=torch.randint(260,(2,22))
        outs=[]
        for name in VARIANTS:
            torch.manual_seed(101)
            m=build_model(name,260)
            y=m(x)
            self.assertEqual(y.shape,(2,35,260))
            self.assertTrue(torch.equal(y,m(x)))
            self.assertTrue(torch.allclose(y[:,:13],m(x2)[:,:13],atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(y[:,:13],m(x[:,:13]),atol=2e-6,rtol=1e-5))
            F.cross_entropy(y.reshape(-1,260),x.flatten()).backward()
            missing=[n for n,p in m.named_parameters() if p.grad is None]
            self.assertEqual(missing,[] if name=='plain_transformer' else ['spin_scales'])
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
            if name!='plain_transformer':
                self.assertGreater(m.attn.write_gate.weight.grad.abs().sum().item(),0)
            outs.append(y.detach())
        self.assertFalse(torch.allclose(outs[0],outs[1]))

if __name__ == '__main__': unittest.main(verbosity=2)
