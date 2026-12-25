"""Testes rápidos que não dependem de um corpus completo."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer, FORMAT, UNK, EOS
from core.versao import MODEL_NAME, MODEL_VERSION, ARCHITECTURE, DEFAULT_CONFIG


class GHETSmokeTests(unittest.TestCase):
    def test_version_is_nox_3(self):
        self.assertEqual(MODEL_NAME, "GHET 3.0 NOX")
        self.assertEqual(MODEL_VERSION, "3.0.0")
        self.assertEqual(ARCHITECTURE, "ghet-causal-transformer-v3")

    def test_tokenizer_round_trip_portuguese(self):
        tokenizer = GHETTokenizer("Olá, GHET! ção — ação.")
        text = "Olá, GHET! ção — ação."
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_tokenizer_save_and_load(self):
        tokenizer = GHETTokenizer("Olá, mundo! ação.")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocab.json"
            tokenizer.save(path)
            restored = GHETTokenizer.load(path)
            text = "Olá, mundo! ação."
            self.assertEqual(restored.decode(restored.encode(text)), text)

    def test_tokenizer_rejects_invalid_vocabularies(self):
        invalid_vocabularies = [
            {"format": FORMAT, "tokens": [UNK, EOS, "a", "a"]},
            {"format": FORMAT, "tokens": [EOS, UNK, "a"]},
            {"format": FORMAT, "tokens": [UNK, EOS, "ab"]},
            {"format": "old-format", "tokens": [UNK, EOS, "a"]},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocab.json"
            for payload in invalid_vocabularies:
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(payload=payload):
                    with self.assertRaises(ValueError):
                        GHETTokenizer.load(path)

    def test_decode_rejects_out_of_range_ids(self):
        tokenizer = GHETTokenizer("abc")
        with self.assertRaises(ValueError):
            tokenizer.decode([tokenizer.vocab_size])

    def test_transformer_forward_and_parameter_scale(self):
        torch.set_num_threads(2)
        tokenizer = GHETTokenizer("Olá GHET português")
        model = GHETBrain(
            vocab_size=tokenizer.vocab_size,
            emb_size=DEFAULT_CONFIG["emb_size"],
            heads=DEFAULT_CONFIG["heads"],
            layers=DEFAULT_CONFIG["layers"],
            context=32,
            dropout=0.0,
        )
        tokens = torch.randint(0, tokenizer.vocab_size, (2, 24))
        output = model(tokens)
        self.assertEqual(tuple(output.shape), (2, 24, tokenizer.vocab_size))
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(parameter_count, 1_000_000)

    def test_transformer_is_causal(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        model = GHETBrain(vocab_size=16, emb_size=32, heads=4,
                          layers=2, context=16, dropout=0.0)
        model.eval()
        first = torch.tensor([[1, 2, 3, 4]])
        changed_future = torch.tensor([[1, 2, 9, 8]])
        with torch.inference_mode():
            logits_a = model(first)
            logits_b = model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :2], logits_b[:, :2], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
