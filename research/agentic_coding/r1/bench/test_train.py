import unittest
from types import SimpleNamespace
import numpy as np
import torch
from train import batch,eval_agent,lr_schedule,prompt_ids,validate_completion

class Fake(torch.nn.Module):
    def forward(self,x):
        z=torch.full((*x.shape,260),-4.)
        z[:,:,ord("R")]=5.
        z[:,:,ord("x")]=8.
        return z

class ProtocolTests(unittest.TestCase):
    def test_sampling(self):
        a=np.arange(200,dtype=np.uint16)
        x,y=batch(a,4,16,17,4,1)
        x2,y2=batch(a,4,16,17,4,1)
        self.assertTrue(torch.equal(x,y-1))
        self.assertTrue(torch.equal(x,x2))
        self.assertFalse(torch.equal(x,batch(a,4,16,17,5,1)[0]))
        self.assertFalse(torch.equal(x,batch(a,4,16,17,4,2)[0]))
        self.assertTrue(torch.equal(y,y2))
    def test_choice_vs_unrestricted(self):
        rows=[{"prompt":"read x","completion":"R:x.py\n","action":"R","choices":["R","W","T","S"]}]
        scores=eval_agent(Fake(),rows,SimpleNamespace(context=24,batch=2,decode_limit=2,decode_cases=1))
        self.assertEqual(scores["constrained_action_correct"],1)
        self.assertEqual(scores["unrestricted_first_byte_correct"],0)
        self.assertEqual(scores["structured_valid"],0)
        self.assertEqual(scores["completion_exact"],0)
    def test_validation(self):
        for s in ["W:h00001/foo.py\n","R:a.py\n","T:pytest\n","S:done\n"]:
            self.assertTrue(validate_completion(s,"RWTS"))
        for s in ["W:","T:bad\n","R:foo.py\nextra","S:done","x:foo.py\n","R:../x.py"]:
            self.assertFalse(validate_completion(s,"RWTS"))
    def test_context(self):
        self.assertEqual(prompt_ids("abc",3),([97,98,99],True))
        self.assertEqual(prompt_ids("abc",4),([257,97,98,99],False))
    def test_schedule(self):
        self.assertEqual(lr_schedule(9,100,.003),.003)
        self.assertLess(lr_schedule(99,100,.003),.0004)
if __name__=="__main__":unittest.main()
