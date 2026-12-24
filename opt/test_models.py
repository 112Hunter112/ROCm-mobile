"""Small CPU checks, no model downloads or GPU kernels."""
import random
import unittest
from unittest.mock import patch

import torch
from torch import nn

import llm_opt
import lora


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def test_zero_row_and_per_channel_rounding(self):
        layer = nn.Linear(48, 8)
        with torch.no_grad():
            layer.weight[0].zero_()
        packed = llm_opt.Int8Linear(layer)
        self.assertEqual(packed.w.dtype, torch.int8)
        self.assertEqual(tuple(packed.scale.shape), (8, 1))
        self.assertTrue(torch.isfinite(packed.scale).all())
        error = (layer.weight - packed.w.float() * packed.scale).abs()
        self.assertTrue((error <= packed.scale / 2 + 1e-7).all())
        for shape in [(48,), (1, 48), (2, 4, 48)]:
            x = torch.randn(shape)
            torch.testing.assert_close(packed(x), nn.functional.linear(
                x, packed.w.float() * packed.scale, layer.bias))
            torch.testing.assert_close(packed(x)[..., 0], layer.bias[0].expand(shape[:-1]))

    def test_nonvector_and_cpu_inputs_use_fallback(self):
        with patch.object(llm_opt.hipk, "launch", side_effect=AssertionError):
            for cols in (15, 16):
                packed = llm_opt.Int8Linear(nn.Linear(cols, 5, bias=False).half(), fused=object())
                y = packed(torch.randn(1, 1, cols, dtype=torch.float16))
                self.assertEqual(y.shape, (1, 1, 5))
                if cols == 15:
                    self.assertIsNone(packed.fused)

    def test_quantization_skips_output_head(self):
        model = nn.Module()
        model.block = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
        model.lm_head = nn.Linear(8, 55)
        self.assertEqual(llm_opt.quantize_int8(model), 2)
        self.assertIsInstance(model.lm_head, nn.Linear)
        self.assertEqual(llm_opt.quantize_int8(model), 0)

    def test_lora_starts_at_base_and_keeps_it_frozen(self):
        layer = nn.Linear(8, 4)
        x = torch.randn(10, 8)
        base = layer(x).detach().clone()
        adapter = lora.LoRALinear(layer, r=2, alpha=4)
        torch.testing.assert_close(adapter(x), base)
        opt = torch.optim.AdamW(adapter.parameters(), lr=0.01)
        for _ in range(4):
            opt.zero_grad()
            adapter(x).square().mean().backward()
            opt.step()
        self.assertIsNone(layer.weight.grad)
        self.assertIsNone(layer.bias.grad)
        torch.testing.assert_close(layer(x), base)
        self.assertGreater((adapter(x) - base).abs().max().item(), 0.001)

    def test_seeded_train_and_eval_are_disjoint_and_balanced(self):
        train, ev = lora.make_data(random.Random(lora.SEED))
        self.assertEqual((train, ev), lora.make_data(random.Random(lora.SEED)))
        self.assertEqual(len({s for s, _ in train} | {s for s, _, _ in ev}), 300)
        self.assertEqual(sum(y for _, y in train), 120)
        for kind in ("held", "seen"):
            for label in (True, False):
                self.assertEqual(sum(y == label and k == kind for _, y, k in ev), 15)

    def test_only_answer_tokens_contribute_to_loss(self):
        class Tokenizer:
            pad_token_id = 0

            def __call__(self, text, **kw):
                return {"input_ids": [ord(x) for x in text]}

        ids, mask, labels = lora.collate(Tokenizer(), [("abc", True), ("abcdef", False)], "cpu")
        self.assertTrue((labels[mask == 0] == -100).all())
        for i, expected in enumerate([True, False]):
            active = labels[i] != -100
            torch.testing.assert_close(ids[i, active], labels[i, active])
            self.assertEqual("".join(chr(x) for x in labels[i, active].tolist()),
                             lora.label(expected) + "<|im_end|>")


if __name__ == "__main__":
    unittest.main()
