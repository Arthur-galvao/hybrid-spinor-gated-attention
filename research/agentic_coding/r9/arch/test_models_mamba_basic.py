"""Synthetic only; no dataset, optimizer step or final reader."""
import json
import unittest
import torch
from torch.nn import functional as F
import models_mamba_basic as S

def serial(a,b,initial):
    out=[];h=initial
    for j in range(b.shape[1]):
        h=a[:,j]*h+b[:,j];out.append(h)
    return torch.stack(out,1)

class TestBasic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)

    def test_scalar_scan_serial_and_reviewed_equivalence(self):
        for t in (1,2,3,7,19,33):
            torch.manual_seed(t)
            a=torch.rand(2,t,3,4,dtype=torch.float64)
            if t>2:a[0,t//2]=0.
            a.requires_grad_()
            b=torch.randn(2,t,3,4,dtype=torch.float64,requires_grad=True)
            init=torch.randn(2,3,4,dtype=torch.float64,requires_grad=True)
            y=S.diagonal_scan(a,b,init);r=serial(a,b,init)
            torch.testing.assert_close(y,r,atol=1e-11,rtol=1e-11)
            for x,z in zip(torch.autograd.grad(y.square().sum(),(a,b,init)),
                           torch.autograd.grad(r.square().sum(),(a,b,init))):
                torch.testing.assert_close(x,z,atol=1e-10,rtol=1e-10)
            # Same recurrence as reviewed vector scan with 3 identical axes.
            v=S.M.associative_scan(a.unsqueeze(-1),b.unsqueeze(-1).expand(-1,-1,-1,-1,3),
                                   init.unsqueeze(-1).expand(-1,-1,-1,3))
            torch.testing.assert_close(y,v[...,0],atol=1e-11,rtol=1e-11)

    def test_mixer_chunk_carry_fresh_reset_and_future(self):
        torch.manual_seed(3);m=S.DiagonalSelectiveMixer(12,15).double()
        x=torch.randn(2,27,12,dtype=torch.float64)
        full,state=m(x,return_state=True)
        y1,st1=m(x[:,:9],return_state=True)
        y2,st2=m(x[:,9:20],st1,return_state=True)
        y3,st3=m(x[:,20:],st2,return_state=True)
        torch.testing.assert_close(torch.cat((y1,y2,y3),1),full,atol=1e-10,rtol=1e-10)
        for a,b in zip(state,st3):torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
        self.assertEqual(state[0].shape,(2,15,3));self.assertEqual(state[1].shape,(2,15,4))
        p=x.clone();p[:,13:]=torch.randn_like(p[:,13:])
        torch.testing.assert_close(full[:,:13],m(p)[:,:13],atol=1e-10,rtol=1e-10)
        _=m(p)
        self.assertTrue(torch.equal(m(x),full))
        self.assertTrue(torch.equal(m(x[:,9:]),m(x[:,9:],state=None)))
        with self.assertRaises(ValueError):m(x,(torch.zeros(2,15,2),state[1]))

    def test_recurrence_explicit_reset(self):
        torch.manual_seed(4);m=S.DiagonalSelectiveMixer(8,11).double()
        u=torch.randn(2,19,11,dtype=torch.float64)
        dt=torch.randn(2,19,5,dtype=torch.float64)
        b=torch.randn(2,19,4,dtype=torch.float64);c=torch.randn_like(b)
        reset=torch.zeros(2,19,dtype=torch.bool);reset[:,7]=True
        y,h=m.recurrence(u,dt,b,c,reset=reset)
        r,hr=m.recurrence(u[:,7:],dt[:,7:],b[:,7:],c[:,7:])
        torch.testing.assert_close(y[:,7:],r,atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(h,hr,atol=1e-10,rtol=1e-10)
        with self.assertRaises(ValueError):m.recurrence(u,dt,b,c,reset=reset.float())

    def test_exact_budget_seed_and_layout(self):
        torch.manual_seed(701);m=S.build_model(S.VARIANTS[0])
        torch.manual_seed(701);n=S.build_model(S.VARIANTS[0])
        count=sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertEqual(count,249668)
        self.assertEqual(count,m.config["parameters"])
        self.assertEqual(m.config["d_inner"],193)
        self.assertEqual(len(m.blocks),4)
        self.assertIsNot(m.emb.weight,m.lm_head.weight)
        self.assertEqual(m.config["n_experts"],0);self.assertEqual(m.config["n_spinors"],0)
        self.assertTrue(all(torch.equal(p,n.state_dict()[k]) for k,p in m.state_dict().items()))
        self.assertTrue(all(not any(w in type(layer).__name__.lower() for w in ("spinor","attention","tala","delta","expert")) for layer in m.modules()))
        json.dumps(m.config)
        with self.assertRaises(ValueError):S.build_model(S.VARIANTS[0],target_params=500000)

    def test_whole_model_causal_and_no_state_leak(self):
        torch.manual_seed(11);m=S.build_model(S.VARIANTS[0]).eval()
        x=torch.randint(0,260,(2,39));p=x.clone();p[:,17:]=torch.randint(0,260,(2,22))
        pad=x.clone();pad[:,17:]=256
        with torch.inference_mode():
            y=m(x)
            self.assertEqual(y.shape,(2,39,260))
            self.assertTrue(torch.isfinite(y).all())
            for z in (m(p)[:,:17],m(pad)[:,:17],m(x[:,:17])):
                torch.testing.assert_close(y[:,:17],z,atol=1e-5,rtol=1e-4)
            _=m(torch.randint(0,260,(3,23)))
            self.assertTrue(torch.equal(y,m(x)))

    def test_synthetic_full_and_packed_action_gradients(self):
        torch.manual_seed(401);m=S.build_model(S.VARIANTS[0]).train()
        x=torch.randint(0,256,(2,21));y=torch.randint(0,260,(2,21))
        z=m(x);choices=[ord(c) for c in "RWTSO"]
        loss=F.cross_entropy(z.reshape(-1,260),y.reshape(-1))+F.cross_entropy(z[:,-1,choices],torch.tensor([1,3]))
        loss.backward()
        for k,v in m.named_parameters():
            self.assertIsNotNone(v.grad,k)
            self.assertTrue(torch.isfinite(v.grad).all(),k)
            self.assertGreater(float(v.grad.abs().sum()),0.,k)
        m.zero_grad(set_to_none=True)
        x=torch.randint(0,256,(8,194));lengths=torch.tensor([194,180,160,145,120,100,80,64])
        x[:,0]=257
        for j,l in enumerate(lengths):x[j,l:]=256
        z=m(x);self.assertEqual(z.shape,(8,194,260))
        loss=F.cross_entropy(z[torch.arange(8),lengths-1][:,choices],torch.arange(8)%5)
        loss.backward()
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None))

if __name__=="__main__":unittest.main()
