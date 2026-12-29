import copy
import unittest
import torch
from torch.nn import functional as F
from .models_tokenizer import *

class TestTiedTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_meta_count_unique_and_reconciliation(self):
        with torch.device('meta'):
            for V in (260,512,1024):
                for target in (250000,500000,1000000):
                    for name in VARIANTS:
                        m=build_model(name,V,target)
                        params=list(m.parameters())
                        self.assertEqual(len(params),len(set(map(id,params))))
                        self.assertEqual(sum(p.numel() for p in params),m.config['parameters'])
                        self.assertLess(abs(m.config['parameters']/target-1),.006)
                        tied=name=='transformer_tied'
                        self.assertEqual(m.emb.weight is m.lm_head.weight,tied)
                        self.assertEqual(m.config['unique_vocab_weights'],V*m.config['d_model']*(1 if tied else 2))

    def test_real_untied_alias_baseline(self):
        torch.manual_seed(19)
        a=build_model('transformer_untied',260)
        torch.manual_seed(19)
        b=r1.build_model('transformer',260)
        self.assertEqual(a.state_dict().keys(),b.state_dict().keys())
        for k in a.state_dict():
            self.assertTrue(torch.equal(a.state_dict()[k],b.state_dict()[k]))

    def test_tied_gradient_both_embedding_and_head_paths(self):
        for V in (260,512,1024):
            torch.manual_seed(101)
            m=build_model('transformer_tied',V)
            ref=copy.deepcopy(m)
            ref.lm_head.weight=nn.Parameter(ref.emb.weight.detach().clone())
            x=torch.randint(V,(2,17)); target=torch.randint(V,(2,17))
            y=m(x); y_ref=ref(x)
            self.assertTrue(torch.equal(y,y_ref))
            loss=lambda z:F.cross_entropy(z.reshape(-1,V),target.flatten())
            got=torch.autograd.grad(loss(y),m.emb.weight)[0]
            e,h=torch.autograd.grad(loss(y_ref),(ref.emb.weight,ref.lm_head.weight))
            self.assertGreater(e.abs().sum().item(),0.)
            self.assertGreater(h.abs().sum().item(),0.)
            self.assertTrue(torch.allclose(got,e+h,atol=2e-6,rtol=1e-5))
            self.assertTrue(torch.isfinite(got).all())
            self.assertEqual(m.emb.weight.data_ptr(),m.lm_head.weight.data_ptr())

    def test_causal_determinism_and_real_counts(self):
        for V in (260,512,1024):
            for name in VARIANTS:
                torch.manual_seed(5)
                m=build_model(name,V)
                x=torch.randint(V,(2,35))
                x2=x.clone();x2[:,13:]=torch.randint(V,(2,22))
                y=m(x)
                self.assertEqual(y.shape,(2,35,V))
                self.assertTrue(torch.equal(y,m(x)))
                self.assertTrue(torch.allclose(y[:,:13],m(x2)[:,:13],atol=2e-6,rtol=1e-5))
                self.assertTrue(torch.allclose(y[:,:13],m(x[:,:13]),atol=2e-6,rtol=1e-5))
                F.cross_entropy(y.reshape(-1,V),x.flatten()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
                self.assertEqual(m.config['parameters'],r1.count_parameters(m))

if __name__ == '__main__': unittest.main(verbosity=2)
