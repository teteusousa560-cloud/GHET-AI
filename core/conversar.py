"""Geração de texto do GHET 1.7 (tokenização por palavras)."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer, UNK

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ghet.pt"
VOCAB_PATH = ROOT / "models" / "vocab.json"


def load_model():
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise FileNotFoundError(
            "Modelo não encontrado. Baixe o artefato ghet-modelo-treinado "
            "da execução mais recente do GitHub Actions."
        )

    with VOCAB_PATH.open("r", encoding="utf-8") as file:
        stoi = json.load(file)

    if UNK not in stoi:
        raise RuntimeError(
            "Vocabulário antigo/incompatível: falta o token <unk>. "
            "Baixe e extraia juntos ghet.pt e vocab.json do artefato "
            "da execução mais recente do GitHub Actions para a pasta models/."
        )

    itos = {int(index): token for token, index in stoi.items()}
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if len(stoi) != checkpoint.get("vocab_size"):
        raise RuntimeError(
            "O modelo e vocab.json não correspondem. Substitua os dois "
            "arquivos juntos pelo mesmo artefato do GitHub Actions."
        )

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
def generate(model, stoi, itos, prompt, max_new_tokens=80,
             temperature=0.7, top_k=8):
    encoded = GHETTokenizer.encode_text(prompt, stoi)
    if not encoded:
        encoded = [stoi[UNK]]

    tokens = torch.tensor([encoded[-model.context:]], dtype=torch.long)
    generated = []
    for _ in range(max(1, min(max_new_tokens, 200))):
        logits = model(tokens[:, -model.context:])[:, -1, :]
        logits = logits / max(float(temperature), 0.1)
        if 0 < top_k < logits.size(-1):
            values, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(
                logits < values[:, -1].unsqueeze(-1), float("-inf")
            )
        probabilities = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        token_id = int(next_token.item())
        generated.append(token_id)
        tokens = torch.cat((tokens, next_token), dim=1)
    return "".join(itos[token_id] for token_id in generated)


def main():
    parser = argparse.ArgumentParser(description="Converse com o GHET 1.7.")
    parser.add_argument("--prompt", default="Usuário: Olá!\nGHET:")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    model, stoi, itos = load_model()
    print("GHET 1.7 — modelo experimental")
    print(args.prompt + generate(
        model, stoi, itos, args.prompt,
        args.max_new_tokens, args.temperature, args.top_k,
    ))


if __name__ == "__main__":
    main()
