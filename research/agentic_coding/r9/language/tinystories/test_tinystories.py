import unittest,numpy as np,torch
import train_tinystories as s
class Tests(unittest.TestCase):
 def test_story_boundary(self):
  a=np.asarray(list(range(70))+[97]*80,dtype=np.uint16);o=np.array([0,70,150]);x,y=s.batch(a,o,np.array([[0,5],[1,15]]));self.assertEqual(x.shape,(2,64));self.assertEqual(int(x[0,0]),5);self.assertEqual(int(y[0,-1]),69);self.assertEqual(int(y[1,-1]),97);self.assertRaises(ValueError,s.batch,a,o,np.array([[0,6]]))
 def test_fixed_draws(self):
  o=np.array([0,65,200,400]);x=s.windows(o,100,12,3);self.assertTrue((x==s.windows(o,100,12,3)).all());self.assertTrue(all(int(j)+65<=o[i+1]-o[i] for i,j in x))
 def test_word_choice(self):
  b=b' hello world again '*200;a=np.frombuffer(b,dtype=np.uint8).astype(np.uint16);o=np.array([0,len(a)]);w=s.word_tasks(a,o);self.assertEqual(len(w),128);self.assertEqual(len(set(w)),128);self.assertTrue(all(j>=64 and b[j-1]==32 and b[j:k].isalpha() for _,j,k in w))
 def test_bpc_full_vocab(self):
  class M(torch.nn.Module):
   def forward(self,x):return torch.zeros(*x.shape,260)
  a=np.array([97]*65,dtype=np.uint16);o=np.array([0,65]);d=s.evaluate(M(),a,o,np.array([[0,0]]),[],97,b'a',free=False);self.assertAlmostEqual(d['bpc'],np.log2(260),places=5);self.assertEqual(d['majority_byte_accuracy'],1.)
 def test_normalized(self):
  self.assertEqual(s.norm(b'Hello, WORLD!'),s.norm(b' hello world '))
 def test_noncausal_prefix(self):
  class M(torch.nn.Module):
   def forward(self,x):
    z=torch.zeros(*x.shape,260);z[:,:,0]=(x==256).sum(1)[:,None].float();return z
  a=np.array([97]*65,dtype=np.uint16);o=np.array([0,65]);self.assertRaisesRegex(ValueError,'noncausal',s.evaluate,M(),a,o,np.array([[0,0]]),[],97,b'a',False)
if __name__=='__main__':unittest.main()
