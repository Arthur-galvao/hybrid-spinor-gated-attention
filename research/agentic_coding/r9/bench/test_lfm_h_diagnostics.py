import unittest,torch
import lfm_h_diagnostics as d
class Tests(unittest.TestCase):
 def test_weighted_aggregation(self):
  x=d.combine([dict(positions=1,zero_energy_positions=0,v=2.,branch_rms_energy=[3.,4.],mean_weights=[.1,.9]),dict(positions=3,zero_energy_positions=2,v=6.,branch_rms_energy=[4.,3.],mean_weights=[.5,.5])]);self.assertEqual(x['positions'],4);self.assertEqual(x['zero_energy_positions'],2);self.assertEqual(x['v'],5);self.assertAlmostEqual(x['branch_rms_energy'][0]**2,14.25);self.assertAlmostEqual(x['mean_weights'][0],.4)
 def test_nonfinite(self):
  with self.assertRaises(ValueError):d.combine([dict(positions=1,v=float('nan'))])
  with self.assertRaises(ValueError):d.combine([dict(positions=1,v=[float('inf')])])
 def test_prompt_only_mutation(self):
  from types import SimpleNamespace
  real=[SimpleNamespace(tokens=(257,i),label=i%5,completion='gold') for i in range(40)];a=d.task_rows({'dev':real},'real_packed')
  mutated=[SimpleNamespace(tokens=r.tokens,label=99,completion='mutated') for r in real];self.assertEqual(a,d.task_rows({'dev':mutated},'real_packed'))
  work=[dict(prompt=f'P{i};N=',completion='gold',action='R') for i in range(40)];a=d.task_rows({'dev':work},'workflow_code');mutated=[dict(r,completion='long mutated completion'*100,action='W') for r in work];self.assertEqual(a,d.task_rows({'dev':mutated},'workflow_code'))
 def test_mask_and_batch(self):
  class M(torch.nn.Module):
   def __init__(self):super().__init__();self.emb=torch.nn.Embedding(260,2);self.pre_norm=torch.nn.Identity();self.unit=self
   def eval(self):return self
   def diagnostic(self,h,mask):return dict(positions=int(mask.sum()),v=float(mask.sum()))
  m=M();rows=[[257,1],[257,1,2]];res=d.diagnostics(m,rows);self.assertEqual(res['positions'],5);self.assertEqual(res['padding_excluded'],1)
if __name__=='__main__':unittest.main()
