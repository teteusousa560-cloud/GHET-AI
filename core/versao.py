"""Identidade e configuração versionada do GHET 4.5 NOX."""

MODEL_NAME = "GHET 4.5 NOX"
MODEL_VERSION = "4.5.0"
ARCHITECTURE = "ghet-causal-transformer-v4.5"
TOKENIZER_FORMAT = "ghet-bpe-v1"

# Configuração experimental moderada para treino remoto em CPU.
# Não representa bilhões de parâmetros nem garante capacidade conversacional.
DEFAULT_CONFIG = {
    "emb_size": 192,
    "heads": 6,
    "layers": 8,
    "context": 512,
    "dropout": 0.1,
}
