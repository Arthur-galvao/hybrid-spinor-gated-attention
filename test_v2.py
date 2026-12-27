"""Independent CPU checks for data, pairing and evaluation conditions."""

import unittest
from itertools import pairwise

import torch

from nns import build
from v2_challenge import CALIBRATION, TEST, make_split
from v2_data import COUNTS, datasets, memory
from v2_hallucination import paired
from v2_run import PACKS
from v2_stress import difficult


class StudyTests(unittest.TestCase):
    def test_absent(self):
        for dist in (16, 64):
            x, missing, answers = paired(256, dist, 77122)
            self.assertTrue(torch.equal(x[:, :-1], missing[:, :-1]))
            for row, other, y in zip(
                x.tolist(), missing.tolist(), answers.tolist(), strict=True
            ):
                table = dict(zip(row[:16:2], row[1:16:2], strict=True))
                self.assertNotIn(other[-1], table)
                self.assertEqual(table[row[-1]] - 16, y)

    def test_challenge(self):
        calibration, _ = make_split(512, CALIBRATION, 16, 7)
        test, y = make_split(4096, TEST, 16, 7)
        self.assertEqual(len(torch.cat([calibration, test]).unique(dim=0)), 4608)
        for row, gold in zip(test.tolist(), y.tolist(), strict=True):
            self.assertEqual(
                sum(a < 16 and b >= 33 for a, b in pairwise(row[:-8])),
                7,
            )
            clean = [i for i in row[:-8] if i < 32]
            table = dict(zip(clean[::2], clean[1::2], strict=True))
            self.assertEqual([table[q] - 16 for q in row[-7::2]], gold)

    def test_memory(self):
        for n, (x, y) in [
            (8, memory(400, 120)),
            *((k, difficult(k, n=400)) for k in (8, 12, 16)),
        ]:
            for first in [0, 1]:
                sorted_ids = x[:, first : 2 * n : 2].sort(1).values
                self.assertTrue((sorted_ids.diff(dim=1) > 0).all())
            self.assertTrue((y != -100).sum(1).eq(4).all())
            for row, gold in zip(x.tolist(), y.tolist(), strict=True):
                table = dict(zip(row[: 2 * n : 2], row[1 : 2 * n : 2], strict=True))
                self.assertEqual([table[q] - 16 for q in row[-7::2]], gold[-7::2])

    def test_paired_orders(self):
        for task in ("lm", "mqar", "maze"):
            vocab, train, val, tests = datasets(task, 101)
            _, train2, val2, tests2 = datasets(task, 102)
            self.assertEqual(
                tuple(len(t[0]) for t in (train, val, tests[0])), COUNTS[task]
            )
            self.assertFalse(torch.equal(train[0], train2[0]))
            for a, b in zip((val, *tests), (val2, *tests2), strict=True):
                self.assertTrue(
                    all(torch.equal(u, v) for u, v in zip(a, b, strict=True))
                )
            if task == "lm":
                self.assertTrue(torch.equal(train[0][:, 1:], train[1][:, :-1]))
                self.assertLess(train[0].max(), vocab)
            elif task == "mqar":
                a, b = tests
                self.assertTrue(torch.equal(a[0][:, :32], b[0][:, :32]))
                self.assertTrue(torch.equal(a[0][:, -8:], b[0][:, -8:]))
                self.assertTrue(torch.equal(a[1][:, -8:], b[1][:, -8:]))
            else:
                grids = torch.cat([s[0][:, :, 0] for s in (train, val, *tests)])
                self.assertEqual(len(grids), len(grids.unique(dim=0)))

    def test_paired_models(self):
        for task, vocab in [("lm", 96), ("mqar", 37), ("maze", 4)]:
            models = {}
            for pack in PACKS:
                for variant in pack:
                    torch.manual_seed(101)
                    m = build(variant, task, vocab)
                    self.assertLess(abs(m.count_params() - 250000), 1000)
                    models[variant] = m.state_dict()
            for size in (4, 9):
                common = models[f"isolated{size}"]
                dynamic = models[f"mars{size}"]
                for k, v in common.items():
                    self.assertTrue(torch.equal(v, dynamic[k]), (task, size, k))


if __name__ == "__main__":
    unittest.main()
