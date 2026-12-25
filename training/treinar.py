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

    context = min(128, max(32, len(encoded) // 20))
    if len(encoded) <= context + 2:
        raise ValueError("O arquivo de treino precisa ter mais texto.")

    split = max(context + 1, int(len(encoded) * 0.9))
    train_data = encoded[:split]
    val_data = encoded[split:]
    if len(train_data) <= context or len(val_data) <= 1:
        raise ValueError("Dados insuficientes para treino e validação.")

    model = GHETBrain(
        vocab_size=tokenizer.vocab_size,
        emb_size=64,
        heads=4,
        layers=2,
        context=context,
        dropout=0.1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    batch_size = 16
    steps = 2500

    def get_batch(source):
        max_start = len(source) - context - 1
        starts = torch.randint(0, max_start + 1, (batch_size,))
        x = torch.stack([source[i:i + context] for i in starts])
        y = torch.stack([source[i + 1:i + context + 1] for i in starts])
        return x, y

    @torch.no_grad()
    def evaluate():
        model.eval()
        x, y = get_batch(val_data)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, tokenizer.vocab_size), y.reshape(-1)
        )
        model.train()
        return loss.item()

    model.train()
    for step in range(1, steps + 1):
        x, y = get_batch(train_data)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, tokenizer.vocab_size), y.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 250 == 0:
            val_loss = evaluate()
            print(
                f"Passo {step}/{steps} | "
                f"treino: {loss.item():.4f} | validação: {val_loss:.4f}"
            )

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
