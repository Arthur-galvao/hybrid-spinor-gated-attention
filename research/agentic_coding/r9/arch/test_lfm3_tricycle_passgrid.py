import unittest,torch
from torch.nn import functional as F
from lfm3_tricycle_passgrid import VARIANTS,build_model,budget_probe

class Tests(unittest.TestCase):
 def test_exact_params_init_storage(self):
  a=[]
  for name in VARIANTS:
   torch.manual_seed(701);m=build_model(name);a.append({k:v.detach().clone() for k,v in m.state_dict().items()});self.assertEqual(sum(p.numel() for p in m.parameters()),250056);self.assertEqual(m.config['hidden_dim'],25);self.assertEqual(m.config['d_model'],32);self.assertTrue(m.config['tied_embeddings']);self.assertEqual(len(m.cells),8)
   ps=[p for c in m.cells for p in c.parameters()];self.assertEqual(len(ps),len({p.data_ptr() for p in ps}));self.assertTrue(all(len(c.representation.transforms)==3 and len(c.layers)==4 for c in m.cells))
   self.assertTrue(all(not torch.equal(m.cells[0].layers[0].ff1.weight,c.layers[0].ff1.weight) for c in m.cells[1:]))
   self.assertTrue(all(not torch.equal(c.representation.transforms[0].to_spin.weight,c.representation.transforms[1].to_spin.weight) for c in m.cells))
  self.assertEqual(list(a[0]),list(a[1]))
  for k,v in a[0].items():torch.testing.assert_close(v,a[1][k],rtol=0,atol=0)
 def test_actual_executed_operators_grad(self):
  torch.set_num_threads(1)
  for name in VARIANTS:
   torch.manual_seed(401);m=build_model(name);calls={'h':0,'conv':0,'sliding_attention':0,'full_attention':0,'spinor':0};hooks=[]
   def hook(k):
    def f(*_):calls[k]+=1
    return f
   for c in m.cells:
    hooks.append(c.register_forward_hook(hook('h')))
    for l in c.layers:hooks.append(l.register_forward_hook(hook(l.kind)))
    for s in c.representation.transforms:hooks.append(s.register_forward_hook(hook('spinor')))
   x=torch.randint(0,260,(2,19));z=m(x);z.square().mean().backward()
   for h in hooks:h.remove()
   self.assertEqual(z.shape,(2,19,260));self.assertTrue(z.isfinite().all());self.assertEqual(calls,{'h':16,'conv':32,'sliding_attention':16,'full_attention':16,'spinor':48});self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in m.parameters()))
 def test_causal_batch_and_reset_beyond_local_window(self):
  for name in VARIANTS:
   torch.manual_seed(401);m=build_model(name);x=torch.randint(0,260,(2,23));y=x.clone();y[0,18:]=(y[0,18:]+17)%260;y[1]=(y[1]+21)%260
   with torch.no_grad():
    z=m(x);q=m(y);torch.testing.assert_close(z[0,:18],q[0,:18],rtol=2e-5,atol=2e-5);torch.testing.assert_close(z[:,:18],m(x[:,:18]),rtol=2e-5,atol=2e-5);torch.testing.assert_close(z,m(x),rtol=0,atol=0)
 def test_graph_and_tied_mean_readout(self):
  torch.manual_seed(701);a=build_model(VARIANTS[0]);torch.manual_seed(701);b=build_model(VARIANTS[1]);x=torch.randint(0,260,(1,5));e=a.emb(x);zero=tuple(torch.zeros_like(e) for _ in range(8))
  with torch.no_grad():
   p=a.grid_pass(e,zero);q=b.grid_pass(e,zero)
   for u,v in zip(p,q):torch.testing.assert_close(u,v,rtol=0,atol=0)
   p2=a.grid_pass(e,p);q2=b.grid_pass(e,q);self.assertTrue(any(not torch.equal(u,v) for u,v in zip(p2,q2)));torch.testing.assert_close(a(x),F.linear(torch.stack(p2[-4:]).mean(0),a.emb.weight),rtol=0,atol=0);torch.testing.assert_close(b(x),F.linear(torch.stack(q2[-4:]).mean(0),b.emb.weight),rtol=0,atol=0)
 def test_budget_count_only(self):
  b=budget_probe();self.assertEqual(b['32']['params'],250056);self.assertEqual(b['32']['hidden_dim'],25);self.assertGreater(b['48']['minimum_params_ffn1'],250000);self.assertTrue(b['16']['fits_fixed_overhead']);self.assertEqual(b['16']['hidden_dim'],129)
if __name__=='__main__':unittest.main()
