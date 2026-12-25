"""Carregamento e geração do modelo GHET 3.0 NOX."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer
from core.versao import MODEL_NAME, MODEL_VERSION, ARCHITECTURE

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ghet.pt"
VOCAB_PATH = ROOT / "models" / "vocab.json"


def load_model():
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise FileNotFoundError("Modelo ausente. Baixe ghet.pt e vocab.json do mesmo artefato GHET 3.0 NOX.")
    tokenizer = GHETTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if checkpoint.get("model_version") != MODEL_VERSION or checkpoint.get("architecture") != ARCHITECTURE:
        raise RuntimeError(
            "Checkpoint antigo ou incompatível. O GHET 3.0 NOX precisa de pesos "
            "treinados pela versão 3.0; o arquivo antigo não será carregado como se fosse novo."
        )
    if checkpoint.get("tokenizer_format") != "ghet-char-v1":
        raise RuntimeError("Pesos incompatíveis com o tokenizador atual.")
    if checkpoint.get("vocab_size") != tokenizer.vocab_size:
        raise RuntimeError("Vocabulário e pesos não correspondem.")
    config = checkpoint["config"]
    model = GHETBrain(
        vocab_size=tokenizer.vocab_size, emb_size=config["emb_size"],
        heads=config["heads"], layers=config["layers"],
        context=checkpoint["context"], dropout=0.0
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens=100, temperature=0.8, top_k=20):
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    tokens = torch.tensor([ids[-model.context:]], dtype=torch.long)
    generated = []
    for _ in range(max(1, min(int(max_new_tokens), 400))):
        logits = model(tokens[:, -model.context:])[:, -1, :]
        logits = logits / max(float(temperature), 0.1)
        if 0 < top_k < logits.size(-1):
            values, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < values[:, -1].unsqueeze(-1), float("-inf"))
        next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
        token_id = int(next_token.item())
        if token_id == tokenizer.stoi["<eos>"]:
            break
        generated.append(token_id)
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokenizer.decode(generated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Usuário: Olá!\nGHET:")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model, tokenizer = load_model()
    print(f"{MODEL_NAME} v{MODEL_VERSION} — protótipo experimental treinado do zero")
    print(args.prompt + generate(model, tokenizer, args.prompt,
                                 args.max_new_tokens, args.temperature, args.top_k))


if __name__ == "__main__":
    main()
