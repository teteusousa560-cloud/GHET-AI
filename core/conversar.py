"""Geração de texto do GHET — primeira prova de conceito por caracteres.

Uso:
  python -m core.conversar
  python -m core.conversar --prompt "Olá, GHET" --max-new-tokens 120

Este modelo é experimental: com poucos dados, pode gerar texto incoerente.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ghet.pt"
VOCAB_PATH = ROOT / "models" / "vocab.json"


def load_model():
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise FileNotFoundError(
            "Modelo não encontrado. Execute primeiro: python -m training.treinar"
        )

    with VOCAB_PATH.open("r", encoding="utf-8") as file:
        stoi = json.load(file)
    itos = {int(index): char for char, index in stoi.items()}

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    config = checkpoint["config"]
    model = GHETBrain(
        vocab_size=checkpoint["vocab_size"],
        emb_size=config["emb_size"],
        heads=config["heads"],
        layers=config["layers"],
        context=checkpoint["context"],
        dropout=0.0,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, stoi, itos


@torch.inference_mode()
def generate(model, stoi, itos, prompt, max_new_tokens, temperature, top_k):
    encoded = [stoi[ch] for ch in prompt if ch in stoi]
    if not encoded:
        encoded = [next(iter(itos))]

    tokens = torch.tensor([encoded], dtype=torch.long)
    for _ in range(max_new_tokens):
        context_tokens = tokens[:, -model.context:]
        logits = model(context_tokens)[:, -1, :]
        logits = logits / max(temperature, 0.05)

        if top_k > 0 and top_k < logits.size(-1):
            values, _ = torch.topk(logits, top_k)
            cutoff = values[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < cutoff, float("-inf"))

        probabilities = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        tokens = torch.cat((tokens, next_token), dim=1)

    return "".join(itos[int(token)] for token in tokens[0].tolist())


def main():
    parser = argparse.ArgumentParser(description="Converse com o modelo experimental GHET.")
    parser.add_argument("--prompt", default="Olá, GHET!\n", help="Texto inicial")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    model, stoi, itos = load_model()
    print("GHET (protótipo experimental) — digite Ctrl+C para sair.")
    print(generate(
        model, stoi, itos, args.prompt,
        max(1, min(args.max_new_tokens, 1000)),
        args.temperature, args.top_k,
    ))


if __name__ == "__main__":
    main()
