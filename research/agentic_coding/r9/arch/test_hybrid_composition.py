"""Model-only composition tests; synthetic tokens, no actual training."""
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from hybrid_composition import *

class TestComposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_actual_counts_and_identical_integrated_init(self):
        pair=[]
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name)
            p=base.count_parameters(m)
            self.assertEqual(p,m.config["parameters"])
            self.assertEqual(p,sum(m.config["component_counts"].values())+m.config["direct_scalar_parameters"])
            self.assertLess(abs(p/250000-1),.01)
            self.assertEqual(p,sum(p.numel() for p in m.parameters() if p.requires_grad))
            print(name,p,m.config["d_exp"],m.config["component_counts"],flush=True)
            if name!="spinor_pure":pair.append(m)
        a,b=pair
        self.assertEqual(a.state_dict().keys(),b.state_dict().keys())
        for k,t in a.state_dict().items():self.assertTrue(torch.equal(t,b.state_dict()[k]),k)
        self.assertEqual(a.config["parameters"],b.config["parameters"])
        self.assertEqual(a.delta.mode,"tied");self.assertEqual(b.delta.mode,"additive")
        self.assertEqual(a.spin.memory.mode,b.spin.memory.mode)
        self.assertFalse(any("log_decay" in k for k in a.state_dict()))

    def test_pure_native_no_attention(self):
        m=build_model("spinor_pure")
        self.assertIsNone(m.attn);self.assertIsNone(m.base_latent_proj)
        self.assertFalse(any("attn" in k or "pre." in k or "post." in k or "memory." in k for k in m.state_dict()))
        self.assertTrue(all(isinstance(getattr(m,f"spin{i}"),b.CausalSpinorS2Layer) for i in (1,2,3)))
        with patch("torch.nn.functional.scaled_dot_product_attention",side_effect=RuntimeError("pairwise attention invoked")):
            z=m(torch.randint(260,(2,35)))
        self.assertEqual(z.shape,(2,35,260))

    def test_integrated_shared_component_invocations(self):
        m=build_model("loop_spinor_ssm_delta")
        calls={k:0 for k in ("spin","attn","delta","ffn","pre","post")}
        handles=[]
        def hook(name):
            def count(_m,_a,_o):calls[name]+=1
            return count
        for k in calls:handles.append(getattr(m,k).register_forward_hook(hook(k)))
        try:z=m(torch.randint(260,(2,33)))
        finally:
            for h in handles:h.remove()
        self.assertEqual(z.shape,(2,33,260))
        self.assertEqual(calls,dict(spin=2,attn=2,delta=2,ffn=2,pre=1,post=1))

    def test_matched_delta_gate_erase_only(self):
        torch.manual_seed(7)
        a=build_model("loop_spinor_ssm_delta").delta
        torch.manual_seed(7)
        b2=build_model("loop_spinor_ssm_additive").delta
        x=torch.randn(2,9,80)
        # The first write has zero prior memory, hence tied correction and
        # additive produce exact equal first output and distinct later states.
        ya,sa=a.forward_with_state(x);yb,sb=b2.forward_with_state(x)
        self.assertTrue(torch.equal(ya[:,:1],yb[:,:1]))
        self.assertFalse(torch.allclose(ya,yb))
        self.assertFalse(torch.allclose(sa,sb))
        self.assertEqual(sa.shape,(2,4,20,8))
        self.assertEqual(sa.dtype,torch.float32)

    def test_full_model_causal_pad_reset_and_live_grad(self):
        torch.manual_seed(701);x=torch.randint(260,(2,194));changed=x.clone()
        changed[:,57:]=torch.randint(260,(2,137))
        padded=torch.cat((x[:,:57],torch.full((2,137),256,dtype=torch.long)),1)
        outputs=[]
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name)
            y=m(x)
            self.assertEqual(y.shape,(2,194,260))
            for other in (changed,padded,x[:,:57]):
                z=m(other)
                self.assertTrue(torch.allclose(y[:,:57],z[:,:57],atol=3e-6,rtol=1e-5),name)
            self.assertTrue(torch.equal(y,m(x)),name)
            F.cross_entropy(y.reshape(-1,260),torch.randint(260,(388,))).backward()
            bad=[n for n,p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
            self.assertEqual(bad,[],name)
            if name!="spinor_pure":
                for q in (m.delta.erase.weight,m.delta.write.weight,m.delta.alpha.weight,
                          m.spin.memory.content.weight,m.spin.memory.log_rate,m.attn.wq.weight,m.spin_scale):
                    self.assertGreater(q.grad.abs().sum().item(),0)
            outputs.append(y.detach())
        self.assertFalse(torch.allclose(outputs[1],outputs[2]))
if __name__=="__main__":unittest.main(verbosity=2)
