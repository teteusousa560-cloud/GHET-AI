import random
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "treino.txt"
MODEL_DIR = ROOT / "models"


def main():
    random.seed(42)
    torch.manual_seed(42)
    text = DATA_PATH.read_text(encoding="utf-8")
    tokenizer = GHETTokenizer(text)
    encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    context = min(64, max(8, len(encoded) // 5))
    if len(encoded) <= context + 1:
        raise ValueError("O arquivo de treino precisa ter mais texto.")

    split = max(context + 1, int(len(encoded) * 0.9))
    train_data = encoded[:split]
    if len(train_data) <= context:
        raise ValueError("Dados insuficientes para criar sequências.")

    model = GHETBrain(
        vocab_size=tokenizer.vocab_size,
        emb_size=64,
        heads=4,
        layers=2,
        context=context,
        dropout=0.1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    batch_size = 8
    steps = 200

    def get_batch():
        max_start = len(train_data) - context - 1
        starts = torch.randint(0, max_start + 1, (batch_size,))
        x = torch.stack([train_data[i:i + context] for i in starts])
        y = torch.stack([train_data[i + 1:i + context + 1] for i in starts])
        return x, y

    model.train()
    for step in range(1, steps + 1):
        x, y = get_batch()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 25 == 0:
            print(f"Passo {step}/{steps} | perda: {loss.item():.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "context": context,
            "config": {"emb_size": 64, "heads": 4, "layers": 2},
        },
        MODEL_DIR / "ghet.pt",
    )
    tokenizer.save(MODEL_DIR / "vocab.json")
    print("Treinamento concluído. Arquivos salvos em models/.")


if __name__ == "__main__":
    main()
