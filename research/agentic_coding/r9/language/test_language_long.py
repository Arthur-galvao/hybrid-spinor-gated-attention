import unittest,torch
import train_language_long as s
import train_language_sanity as short

def row(i=1,task='a'):
 return dict(prompt_tokens=[257,i,4],target_tokens=[9],choices=[8,9],correct_index=1,task=task,tier='easy',template_regime='familiar')
class Tests(unittest.TestCase):
 def test_padding_target(self):
  x,y,v,t=s.make_batch([row()], [0]);self.assertEqual(x[0,:4].tolist(),[257,1,4,9]);self.assertEqual(y[0,:4].tolist(),[1,4,9,258]);self.assertEqual(int(v.sum()),4);self.assertEqual(t.nonzero().tolist(),[[0,2]]);self.assertTrue((x[0,4:]==256).all())
 def test_validation(self):
  s.validate_record(row());r=row();r['target_tokens']=[256];self.assertRaises(ValueError,s.validate_record,r)
 def test_balanced(self):
  names=list('abcd');r=[row(i,t) for t in names for i in range(2,6)];a=s.train_draws(r,names);self.assertEqual(a.shape,(1200,8));self.assertEqual({t:sum(r[i]['task']==t for i in a[0]) for t in names},{t:2 for t in names});self.assertTrue((a==s.train_draws(r,names)).all());self.assertTrue((a[:300]==short.train_draws(r,names)).all());self.assertEqual(s.dry(r,a)['1200']['processed_positions'],614400);self.assertEqual(s.dry(r,a)['300'],short.dry(r,a[:300])['300'])
 def test_unrestricted_vs_forced(self):
  class M(torch.nn.Module):
   def forward(self,x):
    z=torch.zeros(*x.shape,260);z[:,:,7]=3.;z[:,:,9]=2.;return z
  names=list('abcd');rows=[row(i,t) for t in names for i in range(1,9)];v=s.evaluate(M(),rows,names,{t:{9:3,8:1} for t in names})['all'];self.assertEqual(v['next_correct'],0);self.assertEqual(v['forced_correct'],32);self.assertEqual(v['free_exact'],0);self.assertEqual(v['majority_correct'],32);self.assertEqual(v['forced_frequency_correct'],32)
 def test_noncausal_rejected(self):
  class Bad(torch.nn.Module):
   def forward(self,x):
    z=torch.zeros(*x.shape,260);z[:,:,0]=(x==9).sum(1)[:,None].float();return z
  names=list('abcd');rows=[row(i,t) for t in names for i in range(1,9)];self.assertRaisesRegex(ValueError,'noncausal',s.evaluate,Bad(),rows,names,{t:{9:3} for t in names})
if __name__=='__main__':unittest.main()
