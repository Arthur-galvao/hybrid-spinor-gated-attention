import unittest
import torch
from lfm3_reference import LFM3Block, parameter_count, OFFICIAL_LAYER_TYPES

class TestReference(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(33)
    def test_count_and_causality(self):
        for kind in ("conv","full_attention","sliding_attention"):
            m=LFM3Block(64,96,kind=kind,window=5)
            self.assertEqual(sum(p.numel() for p in m.parameters()),parameter_count(64,96,kind))
            x=torch.randn(2,16,64)
            torch.testing.assert_close(m(x)[:,:5],m(x[:,:5]),atol=1e-5,rtol=1e-5)
            future=x.clone(); future[:,5:]=torch.randn_like(future[:,5:])
            torch.testing.assert_close(m(x)[:,:5],m(future)[:,:5],atol=1e-5,rtol=1e-5)
    def test_segment_reset_and_gradient(self):
        for kind in ("conv","full_attention","sliding_attention"):
            m=LFM3Block(64,96,kind=kind,window=5)
            x=torch.randn(2,16,64,requires_grad=True)
            seg=torch.tensor([[0]*5+[1]*6+[0]*5]*2)
            y=m(x,segment_ids=seg)
            for a,b in ((0,5),(5,11),(11,16)):
                torch.testing.assert_close(y[:,a:b],m(x[:,a:b]),atol=2e-5,rtol=2e-5)
            y[:,11:].square().mean().backward()
            self.assertEqual(x.grad[:,:11].abs().max().item(),0)
            for p in m.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(),0)
    def test_conv_streaming(self):
        m=LFM3Block(64,96)
        x=torch.randn(2,21,64)
        y1,state=m(x[:,:4],return_state=True)
        y2,state=m(x[:,4:13],state=state,return_state=True)
        y3,state=m(x[:,13:],state=state,return_state=True)
        torch.testing.assert_close(torch.cat((y1,y2,y3),1),m(x),atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(m(x[:,13:]),m(x[:,13:],state=None))
    def test_zero_tail_rotary(self):
        m=LFM3Block(64,96,kind='full_attention').operator
        x=torch.randn(2,4,7,16)
        y=m._rope(x,torch.arange(7)[None].expand(2,-1))
        self.assertTrue(torch.equal(y[...,4:8],x[...,4:8]))
        self.assertTrue(torch.equal(y[...,12:16],x[...,12:16]))
        torch.testing.assert_close(y.square().sum(-1),x.square().sum(-1),atol=1e-5,rtol=1e-5)
    def test_sliding_bound(self):
        m=LFM3Block(64,96,kind='sliding_attention',window=5)
        x=torch.randn(2,15,64)
        y=m(x)
        z=x.clone();z[:,:10]+=100
        torch.testing.assert_close(y[:,14],m(z)[:,14])
    def test_official_schedule(self):
        self.assertEqual(len(OFFICIAL_LAYER_TYPES),24)
        self.assertEqual(OFFICIAL_LAYER_TYPES.count('conv'),13)
        self.assertEqual(OFFICIAL_LAYER_TYPES.count('full_attention'),6)
        self.assertEqual(OFFICIAL_LAYER_TYPES.count('sliding_attention'),5)

if __name__=="__main__":
    unittest.main()
