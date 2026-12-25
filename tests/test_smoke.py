"""Testes rápidos do núcleo próprio GHET 2.5."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer, FORMAT, UNK, EOS
from core.versao import MODEL_NAME, MODEL_VERSION, ARCHITECTURE, DEFAULT_CONFIG


class GHETSmokeTests(unittest.TestCase):
    def test_version_is_ghet_2_5(self):
        self.assertEqual(MODEL_NAME, "GHET 2.5")
        self.assertEqual(MODEL_VERSION, "2.5.0")
        self.assertEqual(ARCHITECTURE, "ghet-causal-transformer-v2.5-15m")
        self.assertEqual(DEFAULT_CONFIG["emb_size"] % DEFAULT_CONFIG["heads"], 0)
        self.assertEqual(DEFAULT_CONFIG["layers"], 16)
        self.assertEqual(DEFAULT_CONFIG["heads"], 24)
        self.assertEqual(DEFAULT_CONFIG["emb_size"], 192)
        self.assertEqual(DEFAULT_CONFIG["ffn_size"], 608)
        self.assertEqual(DEFAULT_CONFIG["vocab_target"], 23000)
        self.assertEqual(DEFAULT_CONFIG["context"], 128)

    def test_bpe_round_trip_portuguese(self):
        text = "Olá, GHET! ção — ação. 🦗"
        tokenizer = GHETTokenizer(text + " Olá, mundo! ação.", vocab_size=128)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_bpe_learns_common_subwords(self):
        tokenizer = GHETTokenizer("conversar conversando conversa conversar", vocab_size=64)
        self.assertGreater(tokenizer.vocab_size, 10)
        self.assertLess(len(tokenizer.encode("conversar")), len("conversar"))

    def test_tokenizer_save_and_load(self):
        text = "Olá, mundo! ação. português."
        tokenizer = GHETTokenizer(text * 3, vocab_size=96)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocab.json"
            tokenizer.save(path)
            restored = GHETTokenizer.load(path)
            self.assertEqual(restored.decode(restored.encode(text)), text)
            self.assertEqual(restored.merges, tokenizer.merges)

    def test_tokenizer_rejects_invalid_vocabularies(self):
        invalid_vocabularies = [
            {"format": FORMAT, "tokens": [UNK, EOS, "a", "a"], "merges": []},
            {"format": FORMAT, "tokens": [EOS, UNK, "a"], "merges": []},
            {"format": FORMAT, "tokens": [UNK, EOS, "a"], "merges": [["a", "b"]]},
            {"format": "old-format", "tokens": [UNK, EOS, "a"], "merges": []},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocab.json"
            for payload in invalid_vocabularies:
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(payload=payload):
                    with self.assertRaises(ValueError):
                        GHETTokenizer.load(path)

    def test_decode_rejects_out_of_range_ids(self):
        tokenizer = GHETTokenizer("abc abc", vocab_size=32)
        with self.assertRaises(ValueError):
            tokenizer.decode([tokenizer.vocab_size])

    def test_transformer_forward_and_parameter_scale(self):
        torch.set_num_threads(2)
        tokenizer = GHETTokenizer("Olá GHET português " * 8, vocab_size=128)
        model = GHETBrain(
            vocab_size=DEFAULT_CONFIG["vocab_target"],
            emb_size=DEFAULT_CONFIG["emb_size"],
            heads=DEFAULT_CONFIG["heads"],
            layers=DEFAULT_CONFIG["layers"],
            ffn_size=DEFAULT_CONFIG["ffn_size"],
            context=DEFAULT_CONFIG["context"],
            dropout=0.0,
        )
        tokens = torch.randint(0, DEFAULT_CONFIG["vocab_target"], (2, 24))
        output = model(tokens)
        self.assertEqual(tuple(output.shape), (2, 24, DEFAULT_CONFIG["vocab_target"]))
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(parameter_count, 15_000_000)
        self.assertLess(parameter_count, 15_100_000)

    def test_transformer_is_causal(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        model = GHETBrain(vocab_size=16, emb_size=32, heads=4, layers=2, context=16, dropout=0.0)
        model.eval()
        first = torch.tensor([[1, 2, 3, 4]])
        changed_future = torch.tensor([[1, 2, 9, 8]])
        with torch.inference_mode():
            logits_a = model(first)
            logits_b = model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :2], logits_b[:, :2], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
