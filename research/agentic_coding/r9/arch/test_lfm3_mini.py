import unittest
import torch
from lfm3_mini import build_model,VARIANTS,SCHEDULE,count

class TestMini(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
    def test_budget_and_tied(self):
        for v in (260,512,1024):
            models=[build_model(name,vocab_size=v) for name in VARIANTS]
            self.assertEqual(models[0].config["d_model"],models[1].config["d_model"])
            for m in models:
                self.assertLessEqual(abs(count(m)/250000-1),.01)
                self.assertIsNone(m.head)
                self.assertEqual([l.kind for l in m.layers],list(SCHEDULE))
                self.assertEqual(len({id(l) for l in m.layers}),4)
            self.assertIsNone(models[0].spinor)
            self.assertIsNotNone(models[1].spinor)
    def test_causal_suffix_padding_and_finite_grads(self):
        for name in VARIANTS:
            m=build_model(name)
            x=torch.randint(0,260,(2,64)); y=m(x)
            self.assertEqual(y.shape,(2,64,260))
            torch.testing.assert_close(y[:,:19],m(x[:,:19]),atol=3e-5,rtol=3e-5)
            z=x.clone(); z[:,19:]=0
            torch.testing.assert_close(y[:,:19],m(z)[:,:19],atol=3e-5,rtol=3e-5)
            y.square().mean().backward()
            for p in m.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(),0)
    def test_long_lag_influence(self):
        for name in VARIANTS:
            m=build_model(name)
            x=torch.randint(0,260,(2,64)); z=x.clone();z[:,0]=(z[:,0]+1)%260
            # Final query's logit changes when only position 0 changes.
            self.assertGreater((m(x)[:,-1]-m(z)[:,-1]).abs().max().item(),1e-5)
    def test_deterministic_init(self):
        for name in VARIANTS:
            torch.manual_seed(3);a=build_model(name)
            torch.manual_seed(3);b=build_model(name)
            self.assertEqual(a.config,b.config)
            for p,q in zip(a.parameters(),b.parameters()):
                self.assertTrue(torch.equal(p,q))
    def test_common_initialization(self):
        torch.manual_seed(17);a=build_model(VARIANTS[0])
        torch.manual_seed(17);b=build_model(VARIANTS[1])
        bp=dict(b.named_parameters())
        for name,p in a.named_parameters():
            if name in bp and bp[name].shape==p.shape:
                self.assertTrue(torch.equal(p,bp[name]),name)
        for m in (a,b):
            self.assertLess(abs(m.emb.weight.std().item()-.02),.002)
            x=torch.randint(0,260,(2,64))
            target=torch.randint(0,260,(2,64))
            ce=torch.nn.functional.cross_entropy(m(x).reshape(-1,260),target.reshape(-1))
            self.assertLess(abs(ce.item()-torch.tensor(260.).log().item()),.2)
    def test_untied_comparison_mode(self):
        m=build_model(VARIANTS[0],tied=False)
        self.assertIsNotNone(m.head)
        self.assertLessEqual(abs(count(m)/250000-1),.01)
        self.assertEqual(m(torch.randint(0,260,(2,16))).shape,(2,16,260))
    def test_capacity_scaling(self):
        for name in VARIANTS:
            m=build_model(name,target_params=500000,max_seq_len=64)
            self.assertLessEqual(abs(count(m)/500000-1),.01)

if __name__=='__main__':unittest.main()
