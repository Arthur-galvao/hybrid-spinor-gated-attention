import unittest, ast
from expression_tasks import *
class Tests(unittest.TestCase):
 def test_interpreter(self):
  self.assertEqual(interpret(parse('max(x,y*2) if x<y else x-y'),-2,3),6)
  self.assertEqual(interpret(parse('x//y'),-3,2),-2)
  self.assertEqual(interpret(parse('x%y'),-3,2),1)
  for x in ['__import__("os")','x.__class__','x[0]','lambda:x','open("foo")','[x for x in y]','x**y','True','2.5','x and y','min(x,y,z)','x; y','(x := y)','1000001','f"{x}"']:
   with self.assertRaises(InvalidExpression):parse(x)
  for x in ['x//0','x%0','1000000*1000000']:
   with self.assertRaises(InvalidExpression):interpret(parse(x),1,2)
 def test_rows(self):
  rows=generate_dev();self.assertEqual(rows,generate_dev());self.assertEqual(len(rows),90)
  self.assertEqual(Counter(z['tier'] for z in rows),dict.fromkeys(TIERS,30))
  targets=set()
  for r in rows:
   self.assertEqual(len(r['candidates']),5);self.assertEqual(len(set(r['candidates'])),5)
   self.assertLessEqual(len(r['prompt'].encode())+max(len(x.encode()) for x in r['candidates'])+2,128)
   self.assertEqual(len(r['visible_cases']),3);self.assertEqual(len(r['hidden_cases']),12)
   self.assertFalse(set((x,y) for x,y,_ in r['visible_cases'])&set((x,y) for x,y,_ in r['hidden_cases']))
   good=[];visible_good=[]
   for j,c in enumerate(r['candidates']):
    a=evaluate_candidate(r,c);self.assertTrue(a['valid']);self.assertEqual(a['total'],12)
    if a['passed']==12:good.append(j)
    if all(interpret(parse(c),x,y)==v for x,y,v in r['visible_cases']):visible_good.append(j)
   self.assertEqual(good,[r['correct_index']]);self.assertEqual(visible_good,[r['correct_index']])
   key=ast.dump(parse(r['candidates'][r['correct_index']]),include_attributes=False);self.assertNotIn(key,targets);targets.add(key)
  print(stats(rows))
 def test_partial_invalid(self):
  row=generate_dev()[0];self.assertEqual(evaluate_candidate(row,'__import__("os")'),{'passed':0,'total':12,'valid':False})
  self.assertEqual(evaluate_candidate(row,row['candidates'][row['correct_index']]),{'passed':12,'total':12,'valid':True})
if __name__=='__main__':unittest.main()
