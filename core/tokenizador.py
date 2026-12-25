"""Tokenizador simples por palavras e pontuação para o protótipo GHET."""
import json
import re
from pathlib import Path

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]|\s+", re.UNICODE)
UNK = "<unk>"


class GHETTokenizer:
    """Mantém palavras, pontuação e espaços como unidades separadas."""

    def __init__(self, text: str):
        tokens = TOKEN_PATTERN.findall(text)
        vocab = sorted(set(tokens) | {UNK})
        self.stoi = {token: index for index, token in enumerate(vocab)}
        self.itos = {index: token for token, index in self.stoi.items()}
        self.vocab_size = len(vocab)

    @staticmethod
    def encode_text(text: str, stoi: dict[str, int]) -> list[int]:
        # Compatibilidade com vocabularios antigos sem o token <unk>.
        # Nesse caso, usa o primeiro ID existente para evitar KeyError.
        unknown = stoi.get(UNK, min(stoi.values(), default=0))
        return [stoi.get(token, unknown) for token in TOKEN_PATTERN.findall(text)]

    def encode(self, text: str) -> list[int]:
        return self.encode_text(text, self.stoi)

    def decode(self, tokens) -> str:
        return "".join(self.itos[int(token)] for token in tokens)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.stoi, file, ensure_ascii=False, indent=2)
