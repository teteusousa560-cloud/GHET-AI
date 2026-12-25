"""Configuração do GHET 3.5 NOX: alvo de aproximadamente 1,01 bilhão de parâmetros.
Esta configuração é para treinamento em infraestrutura remota com GPU.
Não instancie o modelo grande no celular.
"""
MODEL_NAME = "GHET 3.5 NOX"
MODEL_VERSION = "3.5.0"
ARCHITECTURE = "ghet-decoder-only-swiglu-1b"
DEFAULT_CONFIG = {
    "vocab_size": 32000, "emb_size": 2048, "heads": 16, "layers": 22,
    "ffn_size": 4224, "context": 2048, "dropout": 0.0,
    "tie_embeddings": True, "norm_eps": 1e-5,
}
TARGET_PARAMETERS = 1_010_374_144
