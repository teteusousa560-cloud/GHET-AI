"""Tokenizador UTF-8 por bytes: qualquer texto pode ser representado."""
import json
from pathlib import Path

VOCAB_SIZE = 256
FORMAT = "ghet-utf8-bytes-v1"


class GHETTokenizer:
    """Codifica texto em bytes UTF-8, com IDs fixos de 0 a 255."""

    vocab_size = VOCAB_SIZE

    def __init__(self, text: str = ""):
        # O argumento text é mantido por compatibilidade com versões anteriores.
        self.stoi = {f"<byte_{index:02x}>": index for index in range(VOCAB_SIZE)}
        self.itos = {index: bytes([index]) for index in range(VOCAB_SIZE)}

    @staticmethod
    def encode_text(text: str, stoi=None) -> list[int]:
        return list(text.encode("utf-8"))

    def encode(self, text: str) -> list[int]:
        return self.encode_text(text)

    @staticmethod
    def decode_ids(tokens) -> str:
        raw = bytes(int(token) for token in tokens)
        return raw.decode("utf-8", errors="replace")

    def decode(self, tokens) -> str:
        return self.decode_ids(tokens)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                {"format": FORMAT, "vocab_size": VOCAB_SIZE},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
