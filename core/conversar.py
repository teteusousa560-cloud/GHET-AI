"""Carregamento e geração do GHET 4.5 NOX."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer
from core.versao import MODEL_NAME, MODEL_VERSION, ARCHITECTURE, TOKENIZER_FORMAT

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ghet.pt"
VOCAB_PATH = ROOT / "models" / "vocab.json"


def load_model():
    if not MODEL_PATH.is_file() or not VOCAB_PATH.is_file():
        raise FileNotFoundError(
            f"Modelo {MODEL_NAME} v{MODEL_VERSION} ausente. "
            "Baixe ghet.pt e vocab.json juntos do mesmo artefato desta versão "
            "e coloque ambos em models/."
        )
    tokenizer = GHETTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint inválido: formato de arquivo inesperado.")
    if (checkpoint.get("model_version") != MODEL_VERSION
            or checkpoint.get("architecture") != ARCHITECTURE):
        found = checkpoint.get("model_version", "desconhecida")
        raise RuntimeError(
            f"Checkpoint incompatível (versão {found}). "
            f"Este código exige {MODEL_NAME} v{MODEL_VERSION}; "
            "execute novamente o treinamento pela versão atual."
        )
    if checkpoint.get("tokenizer_format") != TOKENIZER_FORMAT:
        raise RuntimeError("Tokenizador incompatível com este checkpoint.")
    if checkpoint.get("vocab_size") != tokenizer.vocab_size:
        raise RuntimeError("ghet.pt e vocab.json não pertencem ao mesmo treinamento.")
    required = {"emb_size", "heads", "layers"}
    config = checkpoint.get("config")
    if not isinstance(config, dict) or not required.issubset(config):
        raise RuntimeError("Configuração ausente ou inválida no checkpoint.")
    context = checkpoint.get("context")
    if not isinstance(context, int) or context < 2:
        raise RuntimeError("Tamanho de contexto inválido no checkpoint.")
    model = GHETBrain(
        vocab_size=tokenizer.vocab_size, emb_size=config["emb_size"],
        heads=config["heads"], layers=config["layers"],
        ffn_size=config["ffn_size"], context=context, dropout=0.0
    )
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (KeyError, RuntimeError) as error:
        raise RuntimeError(f"Pesos não correspondem à arquitetura: {error}") from error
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
