"""Identidade e configuração versionada do GHET 3.1 NOX."""

MODEL_NAME = "GHET 3.1 NOX"
MODEL_VERSION = "3.1.0"
ARCHITECTURE = "ghet-causal-transformer-v3.1"
TOKENIZER_FORMAT = "ghet-bpe-v1"

DEFAULT_CONFIG = {
    "emb_size": 128,
    "heads": 4,
    "layers": 6,
    "context": 256,
    "dropout": 0.1,
}
