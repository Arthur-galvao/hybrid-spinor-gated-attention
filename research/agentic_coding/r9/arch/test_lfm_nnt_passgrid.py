import unittest,torch
from torch import nn
from lfm_nnt_passgrid import VARIANTS,TOPOLOGIES,RATIOS,build_model,unit_rms

class Tests(unittest.TestCase):
 def test_counts_independent_exact_init(self):
  states=[];counts=[]
  for name in VARIANTS:
   torch.manual_seed(701);m=build_model(name);states.append({k:v.detach().clone() for k,v in m.state_dict().items()});counts.append(sum(p.numel() for p in m.parameters()))
   ps=[p for c in m.cells for p in c.parameters()];self.assertEqual(len(m.cells),8);self.assertEqual(len(ps),len({p.data_ptr() for p in ps}));self.assertEqual(counts[-1],m.config['parameters']);self.assertLess(abs(counts[-1]/250000-1),.01)
  self.assertEqual(len(set(counts)),1)
  for a in states[1:]:
   self.assertEqual(list(a),list(states[0]))
   for k,v in a.items():torch.testing.assert_close(v,states[0][k],rtol=0,atol=0)
 def test_causal_reset_grad(self):
  torch.set_num_threads(1)
  for name in VARIANTS:
   torch.manual_seed(401);m=build_model(name);x=torch.randint(0,260,(1,11));z=m(x);y=x.clone();y[:,6:]=(y[:,6:]+17)%260
   self.assertEqual(z.shape,(1,11,260));self.assertTrue(z.isfinite().all());torch.testing.assert_close(z[:,:6],m(y)[:,:6],rtol=2e-5,atol=2e-5);torch.testing.assert_close(z[:,:6],m(x[:,:6]),rtol=2e-5,atol=2e-5)
   m(y);torch.testing.assert_close(z,m(x),atol=0,rtol=0)
   z.square().mean().backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in m.parameters()))
 def test_execution_hooks(self):
  for name in VARIANTS:
   m=build_model(name);calls={'macro':0,'spinor':0,'lfm':0};hooks=[]
   def hook(k):
    def f(*_):calls[k]+=1
    return f
   for c in m.cells:hooks.extend([c.register_forward_hook(hook('macro')),c.spin.register_forward_hook(hook('spinor')),c.lfm.register_forward_hook(hook('lfm'))])
   with torch.no_grad():m(torch.randint(0,260,(1,3)))
   for h in hooks:h.remove()
   self.assertEqual(calls,{'macro':16,'spinor':16*m.ratio,'lfm':16});self.assertEqual(m.config['total_spinor_executions'],calls['spinor']);self.assertEqual(m.config['total_lfm_executions'],calls['lfm'])
 def test_graph_and_pass_equations(self):
  # Use identity H only to test exact graph recurrence independently from macro internals.
  torch.manual_seed(123);base=torch.randn(2,3,40);prev=tuple(torch.randn_like(base) for _ in range(8));zero=tuple(torch.zeros_like(base) for _ in range(8))
  for top in TOPOLOGIES:
   m=build_model(f'nnt_passgrid_{top}_3to1');m.cells=nn.ModuleList([nn.Identity() for _ in range(8)])
   z=m.grid_pass(base,prev)
   if top=='single':
    msg0=prev[1];msg1=(prev[0]+prev[2])/2;msg4=prev[5];msg6=(prev[5]+prev[7])/2
   else:
    peer_right=(prev[6]+prev[7])/2;peer_left=(prev[4]+prev[5])/2
    msg0=(prev[1]+peer_right)/2;msg1=(prev[0]+peer_right)/2;msg4=(prev[5]+peer_right)/2;msg6=(prev[7]+peer_left)/2
   expect0=unit_rms(base+prev[0]+msg0);expect1=unit_rms(base+prev[1]+msg1)
   torch.testing.assert_close(z[0],expect0);torch.testing.assert_close(z[1],expect1);torch.testing.assert_close(z[4],unit_rms(base+z[0]+prev[4]+msg4));torch.testing.assert_close(z[6],unit_rms(base+z[2]+prev[6]+msg6))
   # Actual zero initialization first pass: input alone bottom; x and current below top.
   first=m.grid_pass(base,zero);torch.testing.assert_close(first[0],unit_rms(base));torch.testing.assert_close(first[4],unit_rms(base+first[0]));self.assertTrue(all(torch.allclose(v.square().mean(-1),torch.ones_like(v[...,0]),atol=1e-5,rtol=1e-5) for v in first))
 def test_topology_only_after_first_pass(self):
  torch.manual_seed(701);a=build_model('nnt_passgrid_single_3to1');torch.manual_seed(701);b=build_model('nnt_passgrid_multi_3to1');x=torch.randint(0,260,(1,7));e=a.emb(x);zero=tuple(torch.zeros_like(e) for _ in range(8))
  with torch.no_grad():
   first=a.grid_pass(e,zero);other=b.grid_pass(e,zero)
   for p,q in zip(first,other):torch.testing.assert_close(p,q,rtol=0,atol=0)
   second=a.grid_pass(e,first);different=b.grid_pass(e,other)
   self.assertTrue(any(not torch.equal(p,q) for p,q in zip(second,different)))
   torch.testing.assert_close(a(x),a.lm_head(torch.stack(second[-4:]).mean(0)),rtol=0,atol=0)
   torch.testing.assert_close(b(x),b.lm_head(torch.stack(different[-4:]).mean(0)),rtol=0,atol=0)
if __name__=='__main__':unittest.main()
