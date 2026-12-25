"""Tokenizador BPE próprio do GHET, aprendido apenas com o corpus de treino."""
import json
import re
from collections import Counter
from pathlib import Path

FORMAT = "ghet-bpe-v1"
UNK = "<unk>"
EOS = "<eos>"
PIECE_RE = re.compile(r"\w+|[^\w\s]+|\s+", re.UNICODE)


class GHETTokenizer:
    def __init__(self, text=None, vocab_size=1024, min_frequency=2):
        self.tokens = [UNK, EOS]
        self.merges = []
        if text:
            self._train(text, vocab_size=vocab_size, min_frequency=min_frequency)
        self._rebuild()

    def _rebuild(self):
        self.stoi = {token: index for index, token in enumerate(self.tokens)}
        self.itos = list(self.tokens)

    @property
    def vocab_size(self):
        return len(self.tokens)

    def _train(self, text, vocab_size=1024, min_frequency=2):
        pieces = Counter(PIECE_RE.findall(text))
        sequences = [(list(piece), count) for piece, count in pieces.items()]
        alphabet = sorted({char for piece in pieces for char in piece})
        self.tokens = [UNK, EOS] + alphabet
        known = set(self.tokens)
        self.merges = []

        target = max(len(self.tokens), int(vocab_size))
        while len(self.tokens) < target:
            pair_counts = Counter()
            for sequence, frequency in sequences:
                for pair in zip(sequence, sequence[1:]):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break
            pair, frequency = max(pair_counts.items(), key=lambda item: (item[1], item[0]))
            if frequency < min_frequency:
                break

            left, right = pair
            merged = left + right
            self.merges.append([left, right])
            if merged not in known:
                self.tokens.append(merged)
                known.add(merged)

            updated = []
            for sequence, count in sequences:
                result = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                        result.append(merged)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                updated.append((result, count))
            sequences = updated

        self._rebuild()

    def encode(self, text, add_eos=False):
        ids = []
        for piece in PIECE_RE.findall(text):
            sequence = list(piece)
            for left, right in self.merges:
                merged = left + right
                result = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                        result.append(merged)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                sequence = result
            ids.extend(self.stoi.get(token, 0) for token in sequence)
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
                output.append("\n")
            elif token != UNK:
                output.append(token)
        return "".join(output)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "format": FORMAT,
            "tokens": self.tokens,
            "merges": self.merges,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tokens = data.get("tokens") if isinstance(data, dict) else None
        merges = data.get("merges") if isinstance(data, dict) else None
        valid_merges = (
            isinstance(merges, list)
            and all(
                isinstance(pair, list) and len(pair) == 2
                and all(isinstance(part, str) and part for part in pair)
                and pair[0] + pair[1] in tokens
                for pair in merges
            )
        ) if isinstance(tokens, list) else False
        if (
            not isinstance(data, dict)
            or data.get("format") != FORMAT
            or not isinstance(tokens, list)
            or len(tokens) < 3
            or tokens[:2] != [UNK, EOS]
            or any(not isinstance(token, str) or not token for token in tokens)
            or len(tokens) != len(set(tokens))
            or not valid_merges
        ):
            raise ValueError("Arquivo de vocabulário BPE inválido ou incompatível.")
        tokenizer = cls()
        tokenizer.tokens = tokens
        tokenizer.merges = merges
        tokenizer._rebuild()
        return tokenizer
