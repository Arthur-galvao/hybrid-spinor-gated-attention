import unittest,torch,math,io
from mp2s_variable import *
from mp2s_reduced import MP2S as FrozenMP
from paper_sphere_loop import build_model,NAMES
class Tests(unittest.TestCase):
 def test_roots_fp64_oracle(self):
  torch.manual_seed(4)
  for d in (32,60,128,136,156):
   for rank in (0,1,min(d,40)):
    x=torch.randn(rank,d);ema=x.T@x
    a=normalized_cov(ema,1);p=inverse_root(a)
    vals,u=torch.linalg.eigh(a.double());ref=(u*vals.rsqrt())@u.T
    self.assertGreaterEqual(float(vals.min()),.0999);self.assertLess(float(torch.linalg.matrix_norm(p.double()-ref)/torch.linalg.matrix_norm(ref)),1e-4)
 def test_muon_transpose_and_zero(self):
  torch.manual_seed(11);x=torch.randn(7,11);x=x/(x.norm()+EPS)
  torch.testing.assert_close(muon5(x),muon5(x.T).T,rtol=1e-5,atol=1e-6)
  z=torch.zeros(7,11);self.assertTrue(torch.equal(preconditioned_update(z,torch.eye(7),torch.eye(11)),z))
  self.assertTrue(torch.isfinite(preconditioned_update(z+1e-40,torch.eye(7),torch.eye(11))).all())
 def test_capture_tied_clipping_and_grad_parity(self):
  for name in NAMES[2:]:
   a=build_model(name,913);b=build_model(name,913);opt=MP2S(a);x=torch.arange(64).reshape(1,64)%128;y=torch.roll(x,-1,1)
   b.zero_grad();loss=torch.nn.functional.cross_entropy(b(x,3).flatten(0,1),y.flatten());loss.backward()
   opt.zero_grad();opt.begin();loss2=torch.nn.functional.cross_entropy(a(x,3).flatten(0,1),y.flatten());loss2.backward()
   torch.testing.assert_close(loss,loss2,atol=0,rtol=0)
   for (n,p),(k,q) in zip(a.named_parameters(),b.named_parameters()):self.assertEqual(n,k);torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)
   r1=torch.nn.utils.clip_grad_norm_(a.parameters(),1.);r2=torch.nn.utils.clip_grad_norm_(b.parameters(),1.);torch.testing.assert_close(r1,r2,atol=0,rtol=0)
   for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)
   scale=float((1/(r1+1e-6)).clamp(max=1));rec=opt.capture.records;raw={n:(q['c'].clone()/q['forward_sites'],q['l'].clone()/q['backward_sites']) for n,q in rec.items()}
   adam=torch.optim.AdamW(b.parameters(),lr=.003,betas=(.9,.95),weight_decay=.01);adam.step();opt.step(16,64,scale,.003)
   for n,q in b.named_parameters():
    if n in opt.excluded:torch.testing.assert_close(opt.excluded[n],q,atol=0,rtol=0)
   for n,(c,l) in raw.items():
    torch.testing.assert_close(opt.state[n]['C'],.08*c,atol=1e-7,rtol=1e-6)
    torch.testing.assert_close(opt.state[n]['L'],.08*64**2*scale**2*l,atol=1e-7,rtol=1e-6)
   for n,q in opt.total_counts.items():self.assertEqual(q['forward_sites'],48 if n.startswith('core.') else 16);self.assertEqual(q['forward_sites'],q['backward_sites'])
   before=dict(opt.total_counts)
   with torch.no_grad():a.eval();a(x,3)
   self.assertEqual(before,opt.total_counts);self.assertEqual(opt.step_count,1)
 def test_capture_per_call_manual_covariance(self):
  class Tiny(nn.Module):
   def __init__(self):super().__init__();self.patch=nn.Linear(2,3,bias=False);self.core=nn.ModuleList([nn.Linear(3,3,bias=False)]);self.unpatch=nn.Linear(3,1,bias=False)
   def forward(self,x):
    z=self.patch(x)
    for _ in range(3):z=self.core[0](z)
    return self.unpatch(z)
  torch.manual_seed(4);m=Tiny();c=CovCapture(m);x=torch.randn(4,2);c.begin();m(x).sum().backward();q=c.finish(4,3)
  torch.testing.assert_close(q['patch']['c'],x.T@x);torch.testing.assert_close(q['unpatch']['l'],torch.tensor([[4.]]))
  self.assertEqual(q['core.0']['forward_visits'],3);self.assertEqual(q['core.0']['backward_sites'],12)
 def test_resume_5_plus_5_exact(self):
  # Synthetic only, equal input sequence, 5 steps serialized then 5 resumed.
  for name in NAMES[2:]:
   a=build_model(name,913);b=build_model(name,913);oa=MP2S(a);ob=MP2S(b)
   gen=torch.Generator().manual_seed(98);batches=[torch.randint(0,128,(1,8),generator=gen) for _ in range(10)]
   def run(m,o,xs,offset=0):
    for i,x in enumerate(xs,offset):
     d=(2,3,4)[i%3]
     m.train();o.zero_grad();o.begin();y=torch.roll(x,-1,1);loss=torch.nn.functional.cross_entropy(m(x,d).flatten(0,1),y.flatten());loss.backward()
     norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);s=float((1/(norm+1e-6)).clamp(max=1));o.step(2,8,s,.003,depth=d)
   run(a,oa,batches);run(b,ob,batches[:5]);buf=io.BytesIO()
   torch.save(dict(model=b.state_dict(),opt=ob.state_dict()),buf);buf.seek(0);saved=torch.load(buf,weights_only=True)
   c=build_model(name,913);oc=MP2S(c);c.load_state_dict(saved['model']);oc.load_state_dict(saved['opt']);run(c,oc,batches[5:],5)
   def equal(x,y):
    if isinstance(x,torch.Tensor):torch.testing.assert_close(x,y,atol=0,rtol=0)
    elif isinstance(x,dict):self.assertEqual(set(x),set(y));[equal(x[k],y[k]) for k in x]
    elif isinstance(x,list):self.assertEqual(len(x),len(y));[equal(p,q) for p,q in zip(x,y)]
    else:self.assertEqual(x,y)
   equal(a.state_dict(),c.state_dict());equal(oa.state_dict(),oc.state_dict());self.assertEqual(oa.step_count,10)
 def test_variable_covariance_and_legacy_exact(self):
  for d in (2,3,4):
   m=build_model(NAMES[2],913);o=MP2S(m);x=torch.arange(8).reshape(1,8);y=x.roll(-1,1)
   o.begin();torch.nn.functional.cross_entropy(m(x,d).flatten(0,1),y.flatten()).backward()
   norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);clip=float((1/(norm+1e-6)).clamp(max=1))
   raws={n:(q['c'].clone(),q['l'].clone()) for n,q in o.capture.records.items()}
   for n,q in o.capture.records.items():self.assertEqual(q['forward_sites'],2*(d if n.startswith('core.') else 1))
   o.step(2,8,clip,.003,depth=d)
   for n,(c,l) in raws.items():
    sites=2*(d if n.startswith('core.') else 1)
    torch.testing.assert_close(o.state[n]['C'],.08*c/sites)
    torch.testing.assert_close(o.state[n]['L'],.08*l/sites*64*clip**2)
  a=build_model(NAMES[1],913);b=build_model(NAMES[1],913);oa=FrozenMP(a);ob=MP2S(b)
  for i in range(6):
   for m,o in ((a,oa),(b,ob)):
    o.zero_grad();o.begin();torch.nn.functional.cross_entropy(m(x,3).flatten(0,1),y.flatten()).backward()
    n=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step(2,8,float((1/(n+1e-6)).clamp(max=1)),.003)
   for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
   for k in oa.state:
    for n in oa.state[k]:torch.testing.assert_close(oa.state[k][n],ob.state[k][n],atol=0,rtol=0)
   self.assertEqual(oa.total_counts,ob.total_counts)
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
