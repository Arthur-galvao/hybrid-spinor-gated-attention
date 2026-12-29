import unittest
import torch
from r2_records import records,agent_batch,agent_loss
class R2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rows=records()
    def test_masks(self):
        x,y,v,c,a=agent_batch(self.rows,8,128,12,1)
        self.assertEqual(int(a.sum()),8)
        self.assertTrue(bool((a<=c).all() and (c<=v).all()))
        self.assertTrue(set(y[a].tolist()).issubset(set(map(ord,"RWTS"))))
        self.assertEqual(int((y==258).sum()),8)
        self.assertTrue(bool((y[~v]==256).all()))
        self.assertTrue(all(torch.equal(u,w) for u,w in zip((x,y,v,c,a),agent_batch(self.rows,8,128,12,1))))
        with self.assertRaises(ValueError): agent_batch(self.rows,8,16,12,1)
    def test_targeted_gradient(self):
        x,y,v,c,a=agent_batch(self.rows,4,128,4,1)
        z=torch.randn(4,128,260,requires_grad=True)
        agent_loss(z,y,v,c,a,"completion_action").backward()
        self.assertTrue(bool((z.grad[~c]==0).all()))
        self.assertTrue(bool((z.grad[a].abs().sum(-1)>0).all()))
        z=torch.randn(4,128,260,requires_grad=True)
        agent_loss(z,y,v,c,a,"record_lm").backward()
        self.assertTrue(bool((z.grad[~v]==0).all()))
        self.assertTrue(bool((z.grad[v].abs().sum(-1)>0).all()))
if __name__=="__main__": unittest.main()
