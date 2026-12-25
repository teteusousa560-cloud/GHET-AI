import json
from pathlib import Path


class GHETTokenizer:
    """Tokenizador por caractere para a primeira prova de conceito."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi = {char: index for index, char in enumerate(chars)}
        self.itos = {index: char for char, index in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[char] for char in text if char in self.stoi]

    def decode(self, tokens) -> str:
        return "".join(self.itos[int(token)] for token in tokens)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.stoi, file, ensure_ascii=False, indent=2)
