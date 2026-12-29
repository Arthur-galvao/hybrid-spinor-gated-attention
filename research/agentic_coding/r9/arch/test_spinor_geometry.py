import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from spinor_geometry import *

class TestSpinorGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_exact_budget_seed_and_rng(self):
        torch.manual_seed(701);base=r1.build_model("spinor",260,250000,256)
        baseline_rng=torch.get_rng_state().clone()
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name)
            self.assertEqual(r1.count_parameters(m),249692)
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),249692)
            self.assertTrue(torch.equal(torch.get_rng_state(),baseline_rng))
            self.assertEqual(m.state_dict().keys(),base.state_dict().keys())
            for key,value in base.state_dict().items():self.assertTrue(torch.equal(value,m.state_dict()[key]),key)

    def test_scan_independent_oracle_and_grad(self):
        for T in (1,5,37,194):
            torch.manual_seed(3)
            q,k,v=[torch.randn(2,T,2,4,requires_grad=True) for _ in range(3)]
            a=k.sigmoid();m=torch.zeros_like(v[:,0]);z=m.clone();ys=[]
            for t in range(T):
                w=1-a[:,t]
                m=a[:,t]*m+w*v[:,t];z=a[:,t]*z+w
                ys.append(2*q[:,t].sigmoid()*m/z.clamp_min(1e-6))
            ref=torch.stack(ys,1);got=normalized_gated_ema(q,k,v)
            self.assertTrue(torch.allclose(got,ref,atol=2e-6,rtol=1e-5))
            w=torch.randn_like(got)
            grad=lambda out:torch.autograd.grad((out*w).sum(),(q,k,v),retain_graph=True)
            for a,b in zip(grad(got),grad(ref)):
                self.assertTrue(torch.allclose(a,b,atol=5e-6,rtol=2e-5))
        q=torch.zeros(1,8,1,3); k=torch.full_like(q,100.0);v=torch.ones_like(q)
        self.assertTrue(torch.isfinite(normalized_gated_ema(q,k,v)).all())

    def test_tangent_magnitude_equal_norm_and_zero(self):
        torch.manual_seed(4)
        for radius in (0.25,1.,2.):
            s=radius*F.normalize(torch.randn(2,5,8,3,dtype=torch.float64),dim=-1)
            H=torch.randn_like(s);a=torch.rand(2,5,8,1,dtype=s.dtype)*.3
            c1=torch.cross(s,H,dim=-1);c2=torch.cross(s,c1,dim=-1)
            old=-.5*c1-.75*a*c2
            new=direct_tangent_step(s,H,a)
            self.assertTrue(torch.allclose(old.norm(dim=-1),new.norm(dim=-1),atol=1e-11,rtol=1e-11))
            self.assertTrue(torch.allclose((new*s).sum(-1),torch.zeros_like(s[...,0]),atol=1e-11))
            # Same angle from original s after normalization, different direction.
            self.assertTrue(torch.allclose((F.normalize(s+old,dim=-1)*s).sum(-1),
                                           (F.normalize(s+new,dim=-1)*s).sum(-1),atol=1e-11))
        s=torch.zeros(2,5,8,3,requires_grad=True);H=torch.randn_like(s);a=torch.rand(2,5,8,1)*.3
        y=direct_tangent_step(s,H,a);self.assertEqual(y.count_nonzero().item(),0)
        y.sum().backward();self.assertTrue(torch.isfinite(s.grad).all())

    def test_no_pairwise_attention_execution(self):
        m=build_model("spinor_no_global")
        with patch("torch.nn.functional.scaled_dot_product_attention",side_effect=RuntimeError("pairwise attention invoked")):
            y=m(torch.randint(260,(2,35)))
        self.assertEqual(y.shape,(2,35,260))

    def test_full_model_causal_reset_and_live_grad(self):
        torch.manual_seed(701);x=torch.randint(260,(2,194))
        changed=x.clone();changed[:,57:]=torch.randint(260,(2,137))
        padded=torch.cat((x[:,:57],torch.full((2,137),256,dtype=torch.long)),1)
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name)
            y=m(x)
            self.assertEqual(y.shape,(2,194,260))
            # Arbitrary future and right-padding variations cannot change prefix.
            self.assertTrue(torch.allclose(y[:,:57],m(changed)[:,:57],atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(y[:,:57],m(padded)[:,:57],atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(y[:,:57],m(x[:,:57]),atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.equal(y,m(x)))  # state reset after unrelated forwards
            F.cross_entropy(y.reshape(-1,260),torch.randint(260,(388,))).backward()
            bad=[n for n,p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
            self.assertEqual(bad,[])
            if name=="spinor_no_global":
                for layer in (m.pre,m.post,m.attn):
                    self.assertTrue(layer.wq.weight.grad.abs().sum()>0)
                    self.assertTrue(layer.wo.weight.grad.abs().sum()>0)
            else:
                self.assertTrue(m.spin1.to_damp.weight.grad.abs().sum()>0)

if __name__=="__main__":unittest.main(verbosity=2)
