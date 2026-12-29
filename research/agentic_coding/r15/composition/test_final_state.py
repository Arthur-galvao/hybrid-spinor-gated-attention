import unittest,torch,numpy as np
import train_final_state as t
class Tests(unittest.TestCase):
 def test_batch_no_gold(self):
    r=dict(prompt_tokens=[257,13,0,14,8,15,16],target_id=3)
    a,p,y=t.batch([r],[0]);r['target_id']=7;b,q,z=t.batch([r],[0])
    self.assertTrue(torch.equal(a,b) and torch.equal(p,q));self.assertNotEqual(y.item(),z.item())
 def test_sampler(self):
    rows=[dict(chain_len=d,target_id=s,prompt_tokens=[257,13,s,14,8,15,16]) for d in (1,2,3) for s in t.STATES]
    a=t.draws(rows);self.assertTrue(np.array_equal(a,t.draws(rows)));self.assertEqual(a.shape,(600,12))
    for i in range(0,600,2):self.assertEqual(len(set(a[i:i+2].flatten())),24)
 def test_noncausal(self):
    class Bad(torch.nn.Module):
        def forward(self,x):return x.sum(1)[:,None,None].float().expand(-1,t.T,t.V)
    x,p,_=t.batch([dict(prompt_tokens=[257,13,0,14,8,15,16],target_id=3)],[0])
    with self.assertRaises(ValueError):t.causal(Bad(),x,p,t.answer(Bad(),x,p))
 def test_scores(self):
    rows=[dict(chain_len=2,tier='depth_2_heldout',template_regime='standard',group_id='a',ops=['alpha','beta'],start_id=i,target_id=i) for i in range(8)]
    z=torch.zeros(8,260);z[torch.arange(8),torch.arange(8)]=2;z[:,20]=3
    a=t.score(rows,z)['all'];self.assertEqual(a['unrestricted_correct'],0);self.assertEqual(a['forced_correct'],8);self.assertEqual(a['complete_groups']['complete_forced'],1)
if __name__=='__main__':unittest.main()
