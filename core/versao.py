"""Identidade e configuração versionada do GHET 2.5."""

MODEL_NAME = "GHET 2.5"
MODEL_VERSION = "2.5.0"
ARCHITECTURE = "ghet-causal-transformer-v2.5-15m"
TOKENIZER_FORMAT = "ghet-bpe-v1"

# Aproxima 15M de parâmetros quando o BPE aprende 23 mil tokens.
# Com menos dados, o vocabulário e a contagem real serão menores.
DEFAULT_CONFIG = {
    "emb_size": 192,
    "heads": 24,
    "layers": 16,
    "ffn_size": 608,
    "context": 128,
    "dropout": 0.1,
    "vocab_target": 23000,
}
