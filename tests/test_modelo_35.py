import unittest
import torch

from core.config_35 import DEFAULT_CONFIG, TARGET_PARAMETERS, ARCHITECTURE
from core.modelo_35 import GHET35, count_parameters


class GHET35Tests(unittest.TestCase):
    def test_version_and_target_config(self):
        self.assertEqual(ARCHITECTURE, "ghet-decoder-only-swiglu-1b")
        self.assertEqual(DEFAULT_CONFIG["emb_size"], 2048)
        self.assertEqual(DEFAULT_CONFIG["heads"], 16)
        self.assertEqual(DEFAULT_CONFIG["layers"], 22)
        self.assertEqual(DEFAULT_CONFIG["vocab_size"], 32000)
        self.assertEqual(DEFAULT_CONFIG["context"], 2048)
        self.assertEqual(TARGET_PARAMETERS, 1_010_374_144)

    def test_small_model_forward_shape(self):
        cfg = {
            "vocab_size": 64, "emb_size": 32, "heads": 4, "layers": 2,
            "ffn_size": 64, "context": 16, "dropout": 0.0,
            "tie_embeddings": True, "norm_eps": 1e-5,
        }
        model = GHET35(cfg).eval()
        tokens = torch.randint(0, 64, (2, 8))
        with torch.no_grad():
            logits = model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, 64))
        self.assertGreater(count_parameters(model), 0)

    def test_rejects_invalid_head_division(self):
        with self.assertRaises(ValueError):
            GHET35({"emb_size": 30, "heads": 4})


if __name__ == "__main__":
    unittest.main()
