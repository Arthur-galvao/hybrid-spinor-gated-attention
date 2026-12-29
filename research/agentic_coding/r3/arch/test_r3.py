import unittest
import torch
from torch.nn import functional as F
from .models_r3 import *

class TestR3(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_strict_history_oracle_and_grad(self):
        for T in (1,2,7,33):
            torch.manual_seed(7)
            a0=torch.randn(2,T,8,requires_grad=True)
            a=a0.sigmoid()
            v=torch.randn(2,T,8,requires_grad=True)
            for mode in ("history","shift"):
                h=torch.zeros_like(v[:,0])
                ys=[]
                for t in range(T):
                    ys.append(h)
                    h=a[:,t]*h+(1-a[:,t])*v[:,t] if mode=="history" else (1-a[:,t])*v[:,t]
                ref=torch.stack(ys,1)
                actual=strict_history(a,v,mode)
                self.assertTrue(torch.allclose(ref,actual,atol=1e-6,rtol=1e-5))
                self.assertEqual(actual.dtype,torch.float32)
                if T>1:
                    grad=lambda y:torch.autograd.grad((y*y).sum(),(a0,v),retain_graph=True)
                    for x,z in zip(grad(actual),grad(ref)):
                        self.assertTrue(torch.allclose(x,z,atol=1e-6,rtol=1e-5))
                out2=strict_history(a,v+(torch.arange(T)[None,:,None]>=T-1),mode)
                self.assertTrue(torch.equal(actual,out2))
                self.assertEqual(actual[:,0].count_nonzero().item(),0)

    def test_history_memory_vs_single_shift_known(self):
        a=torch.full((1,4,1),.5)
        v=torch.tensor([[[2.],[0.],[0.],[0.]]])
        self.assertEqual(strict_history(a,v,"history").flatten().tolist(),[0.,1.,.5,.25])
        self.assertEqual(strict_history(a,v,"shift").flatten().tolist(),[0.,1.,0.,0.])

    def test_params_and_seed_pair(self):
        for target in (250_000,500_000,1_000_000):
            for pair in (VARIANTS[:2],VARIANTS[2:]):
                mods=[]
                for name in pair:
                    torch.manual_seed(101)
                    m=build_model(name,260,target)
                    self.assertLess(abs(m.config['parameters']/target-1),.003)
                    mods.append(m)
                self.assertEqual(mods[0].config['parameters'],mods[1].config['parameters'])
                self.assertEqual(mods[0].state_dict().keys(),mods[1].state_dict().keys())
                for k in mods[0].state_dict():
                    self.assertTrue(torch.equal(mods[0].state_dict()[k],mods[1].state_dict()[k]),k)
                if pair==VARIANTS[2:]:
                    self.assertFalse(any("spin" in k or "cell" in k for k in mods[0].state_dict()))

    def test_model_causal_gradient_and_difference(self):
        torch.manual_seed(33)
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
            self.assertEqual(missing,['base.spin_scales'] if name.startswith("dual_") else [])
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
            if name.startswith("dual_"):
                for p in (m.proposal_weight,m.retention_weight,m.retention_bias,m.read_weight,m.read_bias):
                    self.assertGreater(p.grad.abs().sum().item(),0)
            outs.append(y.detach())
        self.assertTrue(torch.allclose(outs[0][:,:2],outs[1][:,:2],atol=1e-6,rtol=1e-5))
        self.assertFalse(torch.allclose(outs[0],outs[1]))
        self.assertFalse(torch.allclose(outs[2],outs[3]))

    def test_one_depth_loop_identity_when_inactive(self):
        torch.manual_seed(101)
        a=build_model("dual_history",260)
        torch.manual_seed(101)
        b=build_model("dual_shift",260)
        a.base.n_loops=b.base.n_loops=1
        x=torch.randint(260,(2,20))
        self.assertTrue(torch.equal(a(x),b(x)))

if __name__ == '__main__': unittest.main(verbosity=2)
