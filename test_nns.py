#!/usr/bin/env python3
"""Tests for nns.build() across variants and tasks.

Uses unittest, CPU torch. No GPU, no install beyond standard deps.
"""

import unittest
import torch
import numpy as np

from nns import build



class TestNnsBuild(unittest.TestCase):
    """Tests for nns.build() across variants and tasks."""

    # --- Variants ---
    VARIANTS = ["loop", "base", "isolated4", "linear4", "mars4", "mars9", "macro9"]


    # --- Per-task config ---
    TASK_CONFIGS = {
        "lm": dict(
            task="lm",
            vocab=96,
            batch_size=2,
            seq_len=16,
            out_dim=96,
            input_fn=lambda B: torch.randint(0, 96, (B, 16), dtype=torch.long),
            output_expected=(2, 16, 96),
        ),
        "mqar": dict(
            task="mqar",
            vocab=37,
            batch_size=2,
            seq_len=40,
            out_dim=16,
            input_fn=lambda B: torch.randint(0, 37, (B, 40), dtype=torch.long),
            output_expected=(2, 40, 16),
        ),
        "maze": dict(
            task="maze",
            vocab=4,
            batch_size=2,
            # maze: input B,81,4 floats
            input_fn=lambda B: torch.randn(B, 81, 4),
            output_expected=(2, 81),
        ),
    }

    # --- Test: build produces model with expected params ---
    def test_build_model_has_parameters(self):
        """Each variant+task combination produces a model with trainable params."""
        for variant in self.VARIANTS:
            for task_key, cfg in self.TASK_CONFIGS.items():
                with self.subTest(variant=variant, task=task_key):
                    model = build(variant, task_key, cfg["vocab"])
                    self.assertLessEqual(abs(model.count_params()-250000),2500)

    # --- Test: output dimensions ---
    def test_output_dimensions(self):
        """Output shape matches expected for each variant+task."""
        for variant in self.VARIANTS:
            for task_key, cfg in self.TASK_CONFIGS.items():
                with self.subTest(variant=variant, task=task_key):
                    model = build(variant, task_key, cfg["vocab"])
                    x = cfg["input_fn"](cfg["batch_size"])
                    expected = cfg["output_expected"]
                    # Special handling for maze input shape
                    if task_key == "maze":
                        x = torch.randn(cfg["batch_size"], 81, 4)
                    out = model(x)
                    self.assertEqual(
                        out.shape, expected,
                        f"[{variant}/{task_key}] output {out.shape} != expected {expected}"
                    )

    # --- Test: finite backward pass ---
    def test_finite_backward(self):
        """Backward pass completes without inf/nan gradients."""
        for variant in self.VARIANTS:
            for task_key in ["lm", "mqar"]:
                with self.subTest(variant=variant, task=task_key):
                    model = build(variant, task_key, self.TASK_CONFIGS[task_key]["vocab"])
                    x = self.TASK_CONFIGS[task_key]["input_fn"](self.TASK_CONFIGS[task_key]["batch_size"])
                    out = model(x)
                    loss = out.sum()
                    loss.backward()
                    # Check no inf/nan gradients
                    for p in model.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())

    # --- Test: causal prefix invariance for LM ---
    def test_lm_prefix_invariance(self):
        """Causal prefix invariance: LM logits stable when conditioning on shorter prefixes."""
        for variant in self.VARIANTS:
            with self.subTest(variant=variant):
                model = build(variant, "lm", 96)
                model.eval()
                # Build a longer sequence then test prefix invariance
                B, L = 2, 32
                x_full = torch.randint(0, 96, (B, L), dtype=torch.long)
                with torch.no_grad():
                    logits_full = model(x_full)
                # Test 3 progressively shorter prefixes
                all_ok = True
                for prefix_len in [4, 8, 16]:
                    x_prefix = x_full[:, :prefix_len]
                    with torch.no_grad():
                        logits_prefix = model(x_prefix)
                    overlap = min(logits_full.shape[1], logits_prefix.shape[1])
                    diff = (logits_full[:, :overlap] - logits_prefix[:, :overlap]).abs().max().item()
                    if diff > 1e-4:
                        all_ok = False
                        break
                self.assertTrue(
                    all_ok,
                    f"[{variant}/lm] prefix invariance failed: max diff={diff}"
                )

    # --- Test: maze input/output finite ---
    def test_maze_forward_backward(self):
        """Maze: forward + backward pass with float input B,81,4."""
        for variant in self.VARIANTS:
            with self.subTest(variant=variant):
                model = build(variant, "maze", 4)
                model.eval()
                x = torch.randn(2, 81, 4)
                with torch.no_grad():
                    out = model(x)
                self.assertEqual(out.shape, (2, 81))
                # Backward
                x_req = x.clone().detach().requires_grad_(True)
                out_sum = model(x_req).sum()
                out_sum.backward()
                self.assertIsNotNone(x_req.grad)
                self.assertFalse(torch.isinf(x_req.grad).any())
                self.assertFalse(torch.isnan(x_req.grad).any())


    def test_routes(self):
        from hybrid_attention_benchmark import generate_maze_dataset
        for lo,hi in [(6,14),(18,34)]:
            x,y,s,g,lengths = generate_maze_dataset(100,lo,hi,42)
            self.assertTrue(((lengths>=lo)&(lengths<=hi)).all())
            np.testing.assert_array_equal(y.sum(1).numpy(),lengths+1)
            self.assertTrue((y<=x[:,:,0]).all())
            for i in range(len(x)):
                self.assertEqual(y[i,s[i]],1)
                self.assertEqual(y[i,g[i]],1)

# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main()
