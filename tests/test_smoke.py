"""Testes rápidos que não dependem de um corpus completo."""
import tempfile
import unittest
from pathlib import Path

import torch

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer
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


if __name__ == "__main__":
    unittest.main()
