"""Identidade e configuração versionada do GHET 2.5."""

MODEL_NAME = "GHET 2.5"
MODEL_VERSION = "2.5.0"
ARCHITECTURE = "ghet-causal-transformer-v2.5"
TOKENIZER_FORMAT = "ghet-bpe-v1"

# Configuração inicial na faixa de 5 milhões de parâmetros.
# O total exato depende do tamanho do vocabulário BPE.
DEFAULT_CONFIG = {
    "emb_size": 256,
    "heads": 8,
    "layers": 6,
    "context": 128,
    "dropout": 0.1,
}
