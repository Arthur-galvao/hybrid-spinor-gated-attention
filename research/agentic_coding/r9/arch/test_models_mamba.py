"""Synthetic CPU tests only; no data, model fitting or final access."""
import json
import unittest
import torch
from torch.nn import functional as F
import models_mamba as M


def sequential(a,b,initial=None):
    h=torch.zeros_like(b[:,0]) if initial is None else initial
    out=[]
    for i in range(b.shape[1]):
        h=a[:,i]*h+b[:,i]
        out.append(h)
    return torch.stack(out,1)


class TestSelectiveSpinor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_scan_forward_gradient_and_reset(self):
        for t in (1,2,3,5,17,33):
            torch.manual_seed(t)
            a=torch.rand(2,t,3,4,1,dtype=torch.float64)
            if t>2:a[0,t//2]=0.
            a.requires_grad_()
            b=torch.randn(2,t,3,4,3,dtype=torch.float64,requires_grad=True)
            init=torch.randn(2,3,4,3,dtype=torch.float64,requires_grad=True)
            y=M.associative_scan(a,b,init)
            yr=sequential(a,b,init)
            torch.testing.assert_close(y,yr,atol=1e-11,rtol=1e-11)
            g=torch.autograd.grad(y.square().sum(),(a,b,init))
            gr=torch.autograd.grad(yr.square().sum(),(a,b,init))
            for x,z in zip(g,gr):torch.testing.assert_close(x,z,atol=1e-10,rtol=1e-10)

    def test_memory_chunk_reset_causal(self):
        for mode in ("selective","read_control"):
            torch.manual_seed(10)
            m=M.SpinorDiagonalSSM(4,mode=mode).double()
            x=F.normalize(torch.randn(2,25,4,3,dtype=torch.float64),dim=-1)
            first,first_state=m(x[:,:11],return_state=True)
            rest,state=m(x[:,11:],initial=first_state,return_state=True)
            full,full_state=m(x,return_state=True)
            self.assertEqual(state.shape,(2,4,M.N_STATE,3))
            torch.testing.assert_close(torch.cat((first,rest),dim=1),full,atol=1e-10,rtol=1e-10)
            torch.testing.assert_close(state,full_state,atol=1e-10,rtol=1e-10)
            reset=torch.zeros((2,25),dtype=torch.bool);reset[:,11]=True
            y=m(x,reset=reset)
            torch.testing.assert_close(y[:,11:],m(x[:,11:]),atol=1e-10,rtol=1e-10)
            pert=x.clone();pert[:,11:]=F.normalize(torch.randn_like(pert[:,11:]),dim=-1)
            torch.testing.assert_close(m(pert)[:,:11],full[:,:11],atol=1e-10,rtol=1e-10)
            # Mode-independent exact zero initialization across independent calls.
            _=m(pert)
            self.assertTrue(torch.equal(m(x),full))

    def test_coefficients_stable(self):
        for mode in ("selective","read_control"):
            m=M.SpinorDiagonalSSM(3,mode=mode)
            x=torch.randn(2,7,3,3)*100
            with torch.no_grad():m.log_rate.fill_(100.)
            a,b,c,g=m.coefficients(x)
            self.assertTrue((a>=0).all() and (a<=1).all())
            self.assertTrue(all(torch.isfinite(y).all() for y in (a,b,c,g,m(x))))
            wrong=torch.ones((2,7),dtype=torch.float32)
            with self.assertRaises(ValueError):m(x,reset=wrong)
            with self.assertRaises(ValueError):m(x,initial=torch.zeros((2,3,3,3)))

    def test_exact_builder_count_init_and_layout(self):
        states=[]
        for n in M.VARIANTS:
            torch.manual_seed(701);m=M.build_model(n)
            self.assertEqual(m.config["parameters"],249992)
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),249992)
            self.assertFalse(m.config["tied_embeddings"])
            self.assertEqual(m.config["d_exp"],109)
            self.assertIsNot(m.lm_head.weight,m.emb.weight)
            json.dumps(m.config)
            for layer in (m.spin1,m.spin2,m.spin3):
                self.assertFalse(hasattr(layer,"log_decay"))
            states.append(m.state_dict())
        self.assertEqual(states[0].keys(),states[1].keys())
        self.assertTrue(all(torch.equal(v,states[1][k]) for k,v in states[0].items()))
        with self.assertRaises(ValueError):M.build_model("bad")
        with self.assertRaises(ValueError):M.build_model(M.VARIANTS[0],target_params=1000000)

    def test_model_causality_pad_and_independent_calls(self):
        for n in M.VARIANTS:
            torch.manual_seed(701);m=M.build_model(n).eval()
            x=torch.randint(0,260,(2,37))
            p=x.clone();p[:,21:]=torch.randint(0,260,(2,16))
            pad=x.clone();pad[:,21:]=256
            with torch.inference_mode():
                y=m(x); yp=m(p); yd=m(pad);short=m(x[:,:21])
                self.assertEqual(y.shape,(2,37,260))
                torch.testing.assert_close(y[:,:21],yp[:,:21],atol=1e-5,rtol=1e-4)
                torch.testing.assert_close(y[:,:21],yd[:,:21],atol=1e-5,rtol=1e-4)
                torch.testing.assert_close(y[:,:21],short,atol=1e-5,rtol=1e-4)
                _=m(torch.randint(0,260,(2,11)))
                self.assertTrue(torch.equal(y,m(x)))

    def test_synthetic_full_vocab_restricted_action_gradients(self):
        outputs=[]
        for n in M.VARIANTS:
            torch.manual_seed(401);m=M.build_model(n).train()
            x=torch.randint(0,256,(2,23));y=torch.randint(0,260,(2,23))
            logits=m(x);self.assertTrue(torch.isfinite(logits).all())
            choices=[ord(c) for c in "RWTSO"]
            loss=F.cross_entropy(logits.reshape(-1,260),y.reshape(-1))
            loss=loss+F.cross_entropy(logits[:,-1,choices],torch.tensor([0,1]))
            loss.backward()
            for name,param in m.named_parameters():
                if "memory." in name:
                    self.assertIsNotNone(param.grad,name)
                    self.assertTrue(torch.isfinite(param.grad).all(),name)
                    self.assertGreater(float(param.grad.abs().sum()),0.,name)
                elif param.grad is not None:self.assertTrue(torch.isfinite(param.grad).all(),name)
            outputs.append(logits.detach())
        self.assertFalse(torch.equal(outputs[0],outputs[1]))


if __name__=="__main__":unittest.main()
