import unittest,inspect,os
from pathlib import Path
from pack_visible_context import *

class Test(unittest.TestCase):
    def test_latest_roles_chronological_link(self):
        p="U:"+"issue-"*80+"\nA[old]:old cmd\nO[old]:old result\nA[new]:NEW COMMAND "+"c"*100+"\nO[new]:"+"q"*100+" NEW RESULT\nA:"
        s=pack(p,206);u,h=parse_visible(s)
        self.assertEqual([x[1] for x in h],["A","O"])
        self.assertEqual([x[2] for x in h],["0","0"])
        self.assertTrue(h[0][3].startswith("NEW COMMAND"))
        self.assertTrue(h[1][3].endswith("NEW RESULT"))
        self.assertNotIn("old cmd",s);self.assertNotIn("old result",s)
        self.assertLessEqual(len(s.encode()),206)
    def test_out_of_order_latest(self):
        p="U:issue\nO[first]:previous result\nA[last]:next visible command\nA:"
        s=pack(p,120);_,h=parse_visible(s)
        self.assertEqual([x[1] for x in h],["O","A"])
        self.assertEqual([x[2] for x in h],["0","1"])
    def test_utf8_caps_and_no_redistribution(self):
        p="U:"+"é界"*100+"\nA[a]:"+"é界"*100+"\nO[a]:"+"é界"*100+"\nA:"
        for cap in (32,77,90,128,185,206,240):
            s=pack(p,cap);self.assertLessEqual(len(s.encode()),min(cap,206));s.encode().decode()
        p2="U:"+"a"*200+"\nO[a]:"+"x"*200+"\nA:"
        s=pack(p2,206);u,h=parse_visible(s)
        self.assertEqual([x[1] for x in h],["O"])
        self.assertLessEqual(len(h[0][3].encode()),72) # 78−prefix5−newline1
        self.assertLessEqual(len(s.encode()),128) # no A budget redistribution
        self.assertEqual(len(u.encode()),45)
    def test_no_future_or_current_target_interface(self):
        self.assertEqual(tuple(inspect.signature(pack).parameters),("prefix512","native256_visible_len"))
        p="U:issue\nA[old]:read file\nO[old]:ok\nA:"
        self.assertEqual(pack(p,100),pack(p,100))
        with self.assertRaises(ValueError):pack(p+"future target command",100)
        with self.assertRaises(ValueError):pack("U:issue\nraw role text\nA:",100)
    def test_approved_fixed_target_reserve_pin(self):
        data=Path(os.environ["R2_DATA"]);diag=Path(os.environ["DIAG_DATA"])
        payload=audit_inputs(data,diag)
        self.assertEqual(payload["original_approval_sha256"],APPROVAL_SHA)
        self.assertEqual(len(payload["source_data_hashes"]),4)
if __name__=="__main__":unittest.main()
