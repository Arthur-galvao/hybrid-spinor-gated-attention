import unittest,torch
from lfm3_mini_spinor_ratios import VARIANTS,build_model,count,SpinorRepresentationUnit,rotate_pairs,agreement_fusion,PHASES
from lfm3_mini import build_model as mini

class Tests(unittest.TestCase):
 def test_counts_init_independence(self):
  ref=None;rng=None
  for n in VARIANTS:
   torch.manual_seed(901);m=build_model(n);self.assertLessEqual(abs(count(m)-250000),2500);self.assertEqual(m.config['layer_types'],['conv','sliding_attention','conv','full_attention']);self.assertEqual(m.config['unique_spinor_transforms'],3);self.assertIsNone(m.head);self.assertEqual(len({x.to_spin.weight.data_ptr() for x in m.representation.transforms}),3)
   if ref is None:ref={k:x.clone() for k,x in m.state_dict().items()};rng=torch.random.get_rng_state().clone()
   else:
    self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));self.assertEqual(ref.keys(),m.state_dict().keys());self.assertTrue(all(torch.equal(x,ref[k]) for k,x in m.state_dict().items()))
  base=mini('lfm3_mini_trihybrid');self.assertEqual(base.config['d_model'],m.config['d_model']);self.assertEqual(base.config['layer_types'],m.config['layer_types'])
 def test_calls(self):
  for n in VARIANTS:
   torch.manual_seed(901);m=build_model(n);counts=[0,0,0];sh=[];hs=[]
   for j,t in enumerate(m.representation.transforms):
    def hook(_,args,q,j=j):counts[j]+=1;sh.append(args[0].shape[0])
    hs.append(t.register_forward_hook(hook))
   m(torch.randint(0,126,(2,24)))
   for h in hs:h.remove()
   branches=m.config['branches'];cycles=m.config['spinor_cycles_per_branch'];self.assertEqual(counts,[cycles]*3);self.assertEqual(sh,[2*branches]*(cycles*3));self.assertEqual(sum(counts)*branches,m.config['executed_spinor_stages_per_sample'])
 def test_parallel_oracle(self):
  torch.manual_seed(71);u=SpinorRepresentationUnit(64,1,'consensus');h=torch.randn(2,40,64);d=u.branch_deltas(h);manual=torch.stack([rotate_pairs(u.cycle(rotate_pairs(h,p))-rotate_pairs(h,p),-p) for p in PHASES],2);torch.testing.assert_close(d,manual,atol=2e-6,rtol=2e-5)
  mix,w,_=agreement_fusion(d,'consensus');torch.testing.assert_close(u(h),h+mix);torch.testing.assert_close(w.sum(-1),torch.ones_like(w[...,0]));perm=[2,0,1];torch.testing.assert_close(mix,agreement_fusion(d[:,:,perm],'consensus')[0],atol=2e-6,rtol=2e-5)
  self.assertGreater(float((d[:,:,0]-d[:,:,1]).abs().max()),1e-3)
  for mode in ['mean','consensus']:
   u.fusion=mode;torch.testing.assert_close(u(rotate_pairs(h,1)),rotate_pairs(u(h),1),atol=3e-6,rtol=2e-5)
 def test_full_model_causal_and_live(self):
  for n in VARIANTS:
   torch.manual_seed(901);m=build_model(n,max_seq_len=160);g=torch.Generator().manual_seed(321);x=torch.randint(0,126,(1,160),generator=g).repeat(4,1)
   for i,lag in enumerate([32,64,128],1):x[i,-1-lag]=(x[i,-1-lag]+61)%126
   with torch.no_grad():
    z=m(x);self.assertTrue(torch.isfinite(z).all());self.assertTrue(((z[1:,-1]-z[:1,-1]).abs().amax(-1)>1e-4).all());y=x.clone();y[:,49:]=(y[:,49:]+7)%126;torch.testing.assert_close(z[:,:49],m(y)[:,:49],atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[:,:49],m(x[:,:49]),atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[0],m(x[:1])[0],atol=5e-5,rtol=3e-5)
   m(x[:2,:32]).square().mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in m.parameters()),n)
if __name__=='__main__':
 torch.set_num_threads(1);unittest.main()
