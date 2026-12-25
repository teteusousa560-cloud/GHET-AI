"""Tokenizador de caracteres treinado exclusivamente no corpus do GHET."""
import json
from pathlib import Path

FORMAT = "ghet-char-v1"
UNK = "<unk>"
EOS = "<eos>"


class GHETTokenizer:
    def __init__(self, characters=None):
        chars = sorted(set(characters or []))
        self.tokens = [UNK, EOS] + [c for c in chars if c not in {UNK, EOS}]
        self.stoi = {token: index for index, token in enumerate(self.tokens)}
        self.itos = list(self.tokens)

    @property
    def vocab_size(self):
        return len(self.tokens)

    def encode(self, text, add_eos=False):
        ids = [self.stoi.get(char, 0) for char in text]
        if add_eos:
            ids.append(self.stoi[EOS])
        return ids

    def decode(self, ids):
        output = []
        for index in ids:
            index = int(index)
            if index < 0 or index >= self.vocab_size:
                raise ValueError(f"ID de token fora do vocabulário: {index}")
            token = self.itos[index]
            if token == EOS:
                output.append("\\n")
            elif token != UNK:
                output.append(token)
        return "".join(output)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "format": FORMAT,
            "tokens": self.tokens,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if (
            not isinstance(data, dict)
            or data.get("format") != FORMAT
            or not isinstance(tokens, list)
            or len(tokens) < 2
            or tokens[:2] != [UNK, EOS]
            or any(not isinstance(token, str) or len(token) != 1 for token in tokens[2:])
            or len(tokens) != len(set(tokens))
        ):
            raise ValueError("Arquivo de vocabulário inválido ou incompatível.")
        tokenizer = cls()
        tokenizer.tokens = tokens
        tokenizer.stoi = {token: i for i, token in enumerate(tokens)}
        tokenizer.itos = list(tokens)
        return tokenizer
