"""Geração de texto do GHET treinado do zero."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer, VOCAB_SIZE, FORMAT

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ghet.pt"
VOCAB_PATH = ROOT / "models" / "vocab.json"


def load_model():
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise FileNotFoundError(
            "Modelo não encontrado. Baixe models/ghet.pt e models/vocab.json "
            "do mesmo artefato da execução do GitHub Actions."
        )

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if vocab.get("format") != FORMAT or vocab.get("vocab_size") != VOCAB_SIZE:
        raise RuntimeError("Formato do tokenizador incompatível.")
    if checkpoint.get("tokenizer_format") != FORMAT:
        raise RuntimeError("Os pesos não foram treinados com o tokenizador atual.")
    if checkpoint.get("vocab_size") != VOCAB_SIZE:
        raise RuntimeError("Tamanho do vocabulário incompatível.")

    config = checkpoint["config"]
    model = GHETBrain(
        vocab_size=VOCAB_SIZE,
        emb_size=config["emb_size"],
        heads=config["heads"],
        layers=config["layers"],
        context=checkpoint["context"],
        dropout=0.0,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, None, None


@torch.inference_mode()
def generate(model, stoi, itos, prompt, max_new_tokens=80,
             temperature=0.7, top_k=32):
    encoded = GHETTokenizer.encode_text(prompt)
    if not encoded:
        encoded = [ord(" ")]
    tokens = torch.tensor([encoded[-model.context:]], dtype=torch.long)
    generated = []

    for _ in range(max(1, min(int(max_new_tokens), 300))):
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

    return GHETTokenizer.decode_ids(generated)


def main():
    parser = argparse.ArgumentParser(description="Converse com o GHET.")
    parser.add_argument("--prompt", default="Usuário: Olá!\nGHET:")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model, stoi, itos = load_model()
    answer = generate(
        model, stoi, itos, args.prompt,
        args.max_new_tokens, args.temperature, args.top_k,
    )
    print("GHET — modelo experimental treinado do zero")
    print(args.prompt + answer)


if __name__ == "__main__":
    main()
