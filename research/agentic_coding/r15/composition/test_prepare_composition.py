import os,json,unittest
from pathlib import Path
from collections import Counter,defaultdict
from prepare_composition import *

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.train,cls.dev,cls.removed=generate()
 def test_permutations(self):
  self.assertEqual(len(PERMS),5);self.assertEqual(len(set(PERMS.values())),5)
  for op,p in PERMS.items():self.assertEqual(set(p),set(STATE_IDS));self.assertTrue(all(p[i]!=i for i in STATE_IDS))
  for a,b in itertools.combinations(OP_NAMES,2):self.assertNotEqual(compose(PERMS,(a,b)),compose(PERMS,(b,a)))
 def test_deterministic_and_records(self):
  self.assertEqual(generate(),(self.train,self.dev,self.removed));self.assertEqual((len(self.train),len(self.dev)),(984,488));self.assertEqual(len(VOCAB),260)
  self.assertEqualityContract(self.train+self.dev)
  self.assertEqual(len({tuple(r['prompt_tokens']) for r in self.train+self.dev}),len(self.train)+len(self.dev))
 def assertEqualityContract(self,rows):
  for r in rows:
   s=r['start_id'];o=r['ops'];p=r['prompt_tokens'];t=r['target_id'];self.assertEqual(p[0],BOS);self.assertLess(len(p),32);self.assertEqual(r['choices'],STATE_IDS);self.assertEqual(r['chain_len'],len(o));self.assertEqual(t,compose(PERMS,o)[s]);ids=[OP_IDS[a] for a in o]
   expected=[BOS,MOVES,*ids,START,s,END,ANSWER] if r['template_regime']=='easy_alt' else [BOS,START,s,MOVES,*ids,END,ANSWER]
   self.assertEqual(p,expected);self.assertEqual(sum(z in STATE_IDS for z in p),1);self.assertFalse('target_tokens' in r or 'all_tokens' in r)
 def test_chain_and_function_split(self):
  t={tuple(r['ops']) for r in self.train};f={compose(PERMS,x) for x in t};g={r['group_id'] for r in self.train};self.assertFalse(g&{r['group_id'] for r in self.dev});dev2plus=set()
  for tier in sorted({r['tier'] for r in self.dev}):
   z=[r for r in self.dev if r['tier']==tier];c={tuple(r['ops']) for r in z};s={compose(PERMS,x) for x in c};self.assertEqual(len(c),len(s))
   if tier=='depth_1_easy':self.assertTrue(c<=t and s<=f);self.assertTrue(all(r['template_regime']=='easy_alt' for r in z))
   else:self.assertFalse(c&t or s&f or s&dev2plus);dev2plus.update(s);self.assertTrue(all(r['template_regime']=='standard' for r in z))
  self.assertTrue(all(r['chain_len'] in (1,2,3) for r in self.train));self.assertEqual({r['chain_len'] for r in self.dev},{1,2,3,4})
 def test_group_balance_and_train_learned_oracle(self):
  for rows in (self.train,self.dev):
   g=defaultdict(list)
   for r in rows:g[r['group_id']].append(r)
   for a in g.values():self.assertEqual(len(a),8);self.assertEqual(set(r['start_id'] for r in a),set(STATE_IDS));self.assertEqual(set(r['target_id'] for r in a),set(STATE_IDS));self.assertEqual(len({tuple(r['ops']) for r in a}),1)
  table=train_mapping(self.train)
  for r in self.dev:self.assertEqual(apply_learned(table,r['ops'],r['start_id']),r['target_id'])
  a=stats(self.train,self.dev,self.removed);self.assertFalse(a['final_generated']);self.assertEqual(a['train_groups_by_depth'],{'1':5,'2':17,'3':101})
  for k,n in [('depth_2_heldout',27),('depth_3_heldout',83),('depth_4_unseen',80)]:
   p=a['order_pairs'][k];self.assertEqual(p['different_target_order_pairs'],n);self.assertEqual(p['canonical_sorted_ops_both_correct'],0);self.assertEqual(p['bag_lookup_with_majority_fallback_both_correct'],0);self.assertEqual(p['iterative_onehop_oracle_both_correct'],n)
 def test_actual_local_pins(self):
  d=Path(os.environ['COMPOSITION_DATA']);s=json.loads((d/'stats.json').read_text());self.assertFalse(s['final_generated']);self.assertEqual(s['train_record_digest'],sha(stable(self.train).encode()));self.assertEqual(s['dev_record_digest'],sha(stable(self.dev).encode()))
  for f,h in s['file_sha256'].items():self.assertEqual(sha((d/f).read_bytes()),h)
  self.assertEqual([json.loads(x) for x in (d/'train.jsonl').read_text().splitlines()],self.train);self.assertEqual([json.loads(x) for x in (d/'dev.jsonl').read_text().splitlines()],self.dev)
  self.assertEqual(json.loads((d/'vocab.json').read_text())['state_ids'],STATE_IDS)
  self.assertEqual(s['dev_by_tier'],json.loads(stable(stats(self.train,self.dev,self.removed)['dev_by_tier'])))
if __name__=='__main__':unittest.main()
