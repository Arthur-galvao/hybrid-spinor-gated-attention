"""Pure LFM×Spinor model checks, synthetic only; no fitting/task data."""
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from lfm_spinor import *

class TestLFMSpinor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_real_budget_and_ratio_exact_init(self):
        ratio_models=[]
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name)
            p=base.count_parameters(m)
            self.assertEqual(p,m.config["parameters"])
            self.assertEqual(p,sum(p.numel() for p in m.parameters() if p.requires_grad))
            self.assertLess(abs(p/250000-1),.01)
            self.assertEqual(m.config["lfm_parameters"],parameter_count(D,m.config["lfm_hidden_dim"],"conv"))
            print(name,p,m.config["lfm_hidden_dim"],m.config["executed_spinor_stages"],flush=True)
            if name!="lfm3_conv_only":ratio_models.append((m,torch.get_rng_state().clone()))
            else:
                self.assertIsNone(m.unit.spin)
                self.assertFalse(any("spin" in k for k in m.state_dict()))
        first,rng=ratio_models[0]
        for m,r in ratio_models[1:]:
            self.assertEqual(first.config["parameters"],m.config["parameters"])
            self.assertEqual(first.config["lfm_hidden_dim"],m.config["lfm_hidden_dim"])
            self.assertEqual(first.state_dict().keys(),m.state_dict().keys())
            self.assertTrue(torch.equal(r,rng))
            self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in first.state_dict().items()))

    def test_exact_execution_ratio_no_pairwise_attention(self):
        for name in VARIANTS:
            m=build_model(name);calls=dict(spin=0,lfm=0)
            def hook(key):
                def incr(_m,_a,_o):calls[key]+=1
                return incr
            handles=[m.unit.lfm.register_forward_hook(hook("lfm"))]
            if m.unit.spin is not None:handles.append(m.unit.spin.register_forward_hook(hook("spin")))
            try:
                with patch("torch.nn.functional.scaled_dot_product_attention",side_effect=RuntimeError("attention invoked")):
                    y=m(torch.randint(260,(2,23)))
            finally:
                for h in handles:h.remove()
            self.assertEqual(y.shape,(2,23,260))
            self.assertEqual(calls,dict(spin=m.config["executed_spinor_stages"],lfm=1))

    def test_reusable_cell_interface_and_independent_weights(self):
        for d in (32,40):
            torch.manual_seed(401);a=SpinorLFMUnit(d,3,48,kind="conv")
            torch.manual_seed(401);b2=SpinorLFMUnit(d,9,48,kind="conv")
            self.assertEqual(base.count_parameters(a),base.count_parameters(b2))
            self.assertTrue(all(torch.equal(v,b2.state_dict()[k]) for k,v in a.state_dict().items()))
            self.assertNotEqual(a.spin.to_spin.weight.data_ptr(),b2.spin.to_spin.weight.data_ptr())
            x=torch.randn(2,13,d)
            self.assertEqual(a(x).shape,x.shape)
            self.assertEqual(b2(x).shape,x.shape)
            self.assertFalse(torch.allclose(a(x),b2(x)))

    def test_full_model_causal_pad_reset_live_grad(self):
        torch.manual_seed(710);x=torch.randint(260,(2,194));change=x.clone()
        change[:,57:]=torch.randint(260,(2,137))
        padded=torch.cat((x[:,:57],torch.full((2,137),256,dtype=torch.long)),1)
        outs=[]
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name)
            y=m(x)
            self.assertEqual(y.shape,(2,194,260))
            self.assertTrue(torch.isfinite(y).all())
            for v in (change,padded,x[:,:57]):
                z=m(v);maxerr=(z[:,:57]-y[:,:57]).abs().max().item()
                self.assertTrue(torch.allclose(z[:,:57],y[:,:57],atol=6e-6,rtol=1e-5),(name,maxerr))
            self.assertTrue(torch.equal(y,m(x)),name)
            F.cross_entropy(y.reshape(-1,260),torch.randint(260,(388,))).backward()
            bad=[k for k,v in m.named_parameters() if v.grad is None or not torch.isfinite(v.grad).all() or not v.grad.abs().sum()>0]
            self.assertEqual(bad,[],name)
            outs.append(y.detach())
        self.assertFalse(torch.allclose(outs[0],outs[1]))
        self.assertFalse(torch.allclose(outs[1],outs[2]))

if __name__=="__main__":unittest.main(verbosity=2)
