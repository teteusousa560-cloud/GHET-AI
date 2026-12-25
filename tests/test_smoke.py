"""Testes rápidos que não dependem de um corpus completo."""
import unittest
import torch

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer


class GHETSmokeTests(unittest.TestCase):
    def test_tokenizer_round_trip_portuguese(self):
        tokenizer = GHETTokenizer("Olá, GHET! ção — ação.")
        text = "Olá, GHET! ção — ação."
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_transformer_forward_and_parameter_scale(self):
        torch.set_num_threads(2)
        tokenizer = GHETTokenizer("Olá GHET português")
        model = GHETBrain(
            vocab_size=tokenizer.vocab_size,
            emb_size=128,
            heads=4,
            layers=6,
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
