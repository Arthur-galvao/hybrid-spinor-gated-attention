"""Spinor-pointer dispatch/pin/parity checks, no dataset read or training."""
import unittest
import torch
import torch.nn.functional as F
from train_spinor_pointer_workflow import (
    build_model, source_hashes, confirm_pins, PINNED_DATA, PINNED_CODE,
    parser, validate_args, PINNED_R5_TRAINER,
)

class TestSpinorPointer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_frozen_pins(self):
        h=source_hashes();confirm_pins(PINNED_DATA,PINNED_CODE,h)
        for key in ("r1/arch/models.py","r5/arch/pointer_copy.py","r5/train_pointer_workflow.py","r3/workflow_eval.py"):
            with self.assertRaises(ValueError):confirm_pins(PINNED_DATA,PINNED_CODE,dict(h,**{key:"x"}))
        for key in PINNED_DATA:
            with self.assertRaises(ValueError):confirm_pins(dict(PINNED_DATA,**{key:"x"}),PINNED_CODE,h)
        self.assertEqual(h["r5/train_pointer_workflow.py"],PINNED_R5_TRAINER)

    def test_exact_pair_and_base_variant(self):
        torch.manual_seed(401);a=build_model("spinor_pointer_copy",260,250000,128)
        torch.manual_seed(401);b=build_model("spinor_pointer_scrambled",260,250000,128)
        na,nb=(sum(p.numel() for p in m.parameters()) for m in (a,b))
        self.assertEqual(na,nb)
        self.assertLess(abs(na/250000-1),.01)
        for m in (a,b):
            self.assertEqual(m.base.v3_variant,"base_v2")
            self.assertIsNone(m.base.cells_v3)
            self.assertEqual(m.config["pointer_rank"],8)
            self.assertEqual(m.config["parameters"],sum(p.numel() for p in m.parameters()))
        self.assertEqual(a.state_dict().keys(),b.state_dict().keys())
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        x=torch.tensor([[257,65,66,65,67,0,256]])
        la,lb=a(x),b(x)
        self.assertEqual(la.shape,lb.shape)
        self.assertEqual(la.shape,(1,7,260))
        self.assertTrue(torch.isfinite(la).all() and torch.isfinite(lb).all())
        self.assertFalse(torch.equal(la,lb))
        self.assertTrue(torch.allclose(la.exp().sum(-1),torch.ones(1,7),atol=1e-6))
        self.assertTrue(torch.allclose(lb.exp().sum(-1),torch.ones(1,7),atol=1e-6))
        print("paired counts/config:",na,a.config,flush=True)

    def test_causal_padding_gradients(self):
        for mode in ("spinor_pointer_copy","spinor_pointer_scrambled"):
            torch.manual_seed(401)
            m=build_model(mode,260,250000,128)
            x=torch.randint(256,(2,35));x[:,0]=257
            x2=x.clone();x2[:,13:]=torch.randint(256,(2,22))
            z=m(x)
            self.assertTrue(torch.equal(z,m(x)))
            self.assertTrue(torch.allclose(z[:,:13],m(x2)[:,:13],atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(z[:,:13],m(x[:,:13]),atol=2e-6,rtol=1e-5))
            padded=torch.cat((x[:,:13],torch.full((2,22),256,dtype=torch.long)),1)
            self.assertTrue(torch.allclose(z[:,:13],m(padded)[:,:13],atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(z.exp().sum(-1),torch.ones_like(z[...,0]),atol=1e-6))
            F.cross_entropy(z.reshape(-1,260),torch.randint(260,(70,))).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            self.assertTrue(all(p.grad.abs().sum()>0 for p in m.pointer.parameters()))
            self.assertEqual(len(m.base.lm_head._forward_pre_hooks),0)

    def test_protocol_validation(self):
        a=parser().parse_args(["--name","spinor_pointer_copy","--source","workflow_r3","--seed","401",
                               "--schedule","code1_workflow1","--objective","completion_action"])
        validate_args(a)
        a.steps=300
        with self.assertRaises(ValueError):validate_args(a)
        a.steps=600;a.seed=402
        with self.assertRaises(ValueError):validate_args(a)
        a.seed=401;a.source="final"
        with self.assertRaises(ValueError):validate_args(a)
if __name__=="__main__":unittest.main(verbosity=2)
