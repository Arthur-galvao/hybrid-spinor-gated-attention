import unittest
import torch
from semantic_score import *
class Fake(torch.nn.Module):
    def forward(self,x):
        z=torch.full((*x.shape,V),-3.);z[:,:,ord("x")]=7.
        z[:,:,EOS]=5.
        # Once x is predicted, terminate at next byte.
        z[:,:,EOS]+=(x==ord("x"))*5
        return z
class Tests(unittest.TestCase):
    def test_candidate_mask(self):
        m=Fake();v=conditional_mean_nll(m,"p:",["y","x","z"],context=16)
        self.assertEqual(min(range(3),key=lambda i:v[i]),1)
        with self.assertRaises(ValueError):conditional_mean_nll(m,"too long",["x"],context=2)
    def test_expression_aggregate(self):
        row=dict(tier="easy",prompt="P:",candidates=["x","y","z","u","v"],correct_index=0)
        def safe(row,text):return dict(valid=text in row["candidates"],passed=2 if text=="x" else 0,total=2)
        d=expression_dev(Fake(),[row],safe,context=16,decode_limit=4)
        self.assertEqual(d["forced_selection"]["easy"]["exact"],1);self.assertEqual(d["free_generation"]["easy"]["exact"],1)
        self.assertEqual(d["forced_selection"]["easy"]["saturation"],"ceiling_all_pass")
        self.assertNotIn("prompt",str(d));self.assertEqual(d["uniform_chance_exact"],.2)
    def test_span_aggregate(self):
        row=dict(tier="short",prompt="P:",candidates=["x","y","z","u","v"],correct_index=0)
        d=code_span_dev(Fake(),[row],context=16,decode_limit=4)
        self.assertEqual(d["forced_selection"]["short"]["exact"],1);self.assertEqual(d["free_generation"]["short"]["exact"],1)
if __name__=="__main__":unittest.main()
