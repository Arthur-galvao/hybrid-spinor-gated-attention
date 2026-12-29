"""Independent correctness checks, CPU; no benchmark quality claims."""
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from .models import *

class TestArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_baseline_exact(self):
        for name,variant in [("transformer","loop_gated"),("spinor","base_v2"),
                             ("spinor_gated","spin_gated4")]:
            torch.manual_seed(101)
            model = build_model(name,260)
            torch.manual_seed(101)
            ref = ModelV3(variant,"lm",260,model.config["d_exp"])
            self.assertEqual(model.state_dict().keys(),ref.state_dict().keys())
            for k in ref.state_dict():
                self.assertTrue(torch.equal(model.state_dict()[k],ref.state_dict()[k]),k)
            x=torch.randint(260,(2,33))
            self.assertTrue(torch.equal(model(x),ref(x)))

    def test_real_parameter_budget(self):
        for target in (250_000,500_000,1_000_000):
            for name in VARIANTS:
                m=build_model(name,260,target)
                n=count_parameters(m)
                self.assertEqual(n,m.config["parameters"])
                self.assertLess(abs(n/target-1),0.003)

    def test_causal_determinism_trainability(self):
        for name in VARIANTS:
            torch.manual_seed(101)
            m=build_model(name,260)
            x=torch.randint(260,(2,64))
            x2=x.clone(); x2[:,35:]=torch.randint(260,(2,29))
            y=m(x)
            self.assertEqual(y.shape,(2,64,260))
            self.assertTrue(torch.equal(y,m(x)))
            self.assertTrue(torch.allclose(y[:,:35],m(x2)[:,:35],atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(y[:,:35],m(x[:,:35]),atol=2e-6,rtol=1e-5))
            F.cross_entropy(y.reshape(-1,260),x.flatten()).backward()
            missing=[n for n,p in m.named_parameters() if p.grad is None]
            allowed=[] if name in ("transformer","spinor") else (
                ["base.spin_scales"] if name=="spinor_loopfilm" else ["spin_scales"])
            self.assertEqual(missing,allowed)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
            if name=="spinor_selective":
                self.assertTrue(all(getattr(m,f"spin{i}").select_gate.weight.grad.abs().sum()>0 for i in (1,2,3)))
            if name=="spinor_loopfilm":
                self.assertTrue(m.loop_scale.grad.abs().sum()>0)
                self.assertTrue(m.loop_shift.grad.abs().sum()>0)

    def test_selective_scan_forward_grad(self):
        torch.manual_seed(42)
        for T in (1,2,3,17,64,129):
            for scale in (0.1,1.,10.):
                pre=torch.randn((2,T,4,1),dtype=torch.float64,requires_grad=True)
                v=torch.randn((2,T,4,3),dtype=torch.float64,requires_grad=True)
                a=(pre*scale).sigmoid()
                x=(1-a)*v
                out=selective_scan(a,x)
                h=torch.zeros_like(v[:,0]); ys=[]
                for t in range(T):
                    h=a[:,t]*h+x[:,t]; ys.append(h)
                ref=torch.stack(ys,dim=1)
                self.assertTrue(torch.allclose(out,ref,atol=1e-12,rtol=1e-12))
                w=torch.randn_like(out)
                got=torch.autograd.grad((out*w).sum(),(pre,v),retain_graph=True)
                expected=torch.autograd.grad((ref*w).sum(),(pre,v))
                for p,q in zip(got,expected):
                    self.assertTrue(torch.allclose(p,q,atol=1e-11,rtol=1e-11))

    def test_selective_fixed_gate_parity(self):
        orig=b.CausalSpinorS2Layer(80,n_spinors=16)
        cand=SelectiveSpinorLayer(80,16)
        cand.load_state_dict(orig.state_dict(),strict=False)
        for T in (1,17,64,129):
            x=torch.randn(2,T,16,3)
            self.assertTrue(torch.allclose(orig._causal_ema(x),cand._causal_ema(x),rtol=1e-5,atol=1e-6))

    def test_window_equivalent_short_and_bounded(self):
        full=b.StandardGQA(80)
        local=WindowGQA(80,32)
        local.load_state_dict(full.state_dict())
        x=torch.randn(2,64,80)
        self.assertTrue(torch.equal(local(x[:,:32]),full(x[:,:32])))
        x2=x.clone(); x2[:,:32]=torch.randn_like(x2[:,:32])
        self.assertTrue(torch.allclose(local(x)[:,-1],local(x2)[:,-1],atol=1e-6,rtol=1e-5))
        self.assertFalse(torch.allclose(full(x)[:,-1],full(x2)[:,-1]))
        torch.manual_seed(101)
        base=build_model("spinor_gated",260)
        torch.manual_seed(101)
        new=build_model("spinor_local",260)
        for key in base.state_dict():
            self.assertTrue(torch.equal(base.state_dict()[key],new.state_dict()[key]),key)
        ids=torch.randint(260,(2,32))
        self.assertTrue(torch.equal(base(ids),new(ids)))

if __name__ == "__main__":
    unittest.main(verbosity=2)
