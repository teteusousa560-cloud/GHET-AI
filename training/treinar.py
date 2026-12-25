"""Treinamento do GHET do zero, usando apenas dados do próprio projeto."""
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer, VOCAB_SIZE

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "treino.txt"
MODEL_DIR = ROOT / "models"

SEED = 42
CONTEXT = 128
EMB_SIZE = 64
HEADS = 4
LAYERS = 2
BATCH_SIZE = 16
TRAIN_STEPS = 1500
LEARNING_RATE = 3e-4


def load_documents():
    raw = DATA_PATH.read_text(encoding="utf-8")
    # Cada linha é uma unidade para impedir que cópias da mesma linha
    # apareçam simultaneamente no treino e na validação.
    documents = list(dict.fromkeys(
        line.strip() for line in raw.splitlines() if line.strip()
    ))
    if len(documents) < 10:
        raise ValueError(
            f"Dados insuficientes: encontrados {len(documents)} exemplos; "
            "adicione pelo menos 10 documentos."
        )
    rng = random.Random(SEED)
    rng.shuffle(documents)
    val_count = max(2, int(len(documents) * 0.1))
    val_docs = documents[:val_count]
    train_docs = documents[val_count:]
    return train_docs, val_docs


def encode_documents(documents, tokenizer):
    text = "\n".join(documents) + "\n"
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def make_batch(source):
    if len(source) <= CONTEXT + 1:
        raise ValueError("Conjunto de dados menor que o contexto do modelo.")
    starts = torch.randint(0, len(source) - CONTEXT - 1, (BATCH_SIZE,))
    x = torch.stack([source[int(i):int(i) + CONTEXT] for i in starts])
    y = torch.stack([source[int(i) + 1:int(i) + CONTEXT + 1] for i in starts])
    return x, y


@torch.no_grad()
def evaluate(model, source):
    model.eval()
    losses = []
    # Avalia posições determinísticas, em vez de um único lote aleatório.
    for start in range(0, len(source) - CONTEXT - 1, CONTEXT):
        chunk = source[start:start + CONTEXT + 1]
        if len(chunk) != CONTEXT + 1:
            continue
        x = chunk[:-1].unsqueeze(0)
        y = chunk[1:].unsqueeze(0)
        logits = model(x)
        losses.append(F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), y.reshape(-1)
        ).item())
    model.train()
    if not losses:
        raise ValueError("Não há sequências suficientes para avaliar.")
    return sum(losses) / len(losses)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    train_docs, val_docs = load_documents()
    tokenizer = GHETTokenizer()
    train_data = encode_documents(train_docs, tokenizer)
    val_data = encode_documents(val_docs, tokenizer)

    model = GHETBrain(
        vocab_size=VOCAB_SIZE,
        emb_size=EMB_SIZE,
        heads=HEADS,
        layers=LAYERS,
        context=CONTEXT,
        dropout=0.1,
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"GHET do zero | parâmetros: {parameters:,} | "
        f"treino: {len(train_docs)} documentos | "
        f"validação: {len(val_docs)} documentos"
    )
    print(
        f"Bytes: treino={len(train_data):,} | "
        f"validação={len(val_data):,} | vocabulário={VOCAB_SIZE}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    model.train()
    for step in range(1, TRAIN_STEPS + 1):
        x, y = make_batch(train_data)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), y.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 150 == 0 or step == 1:
            val_loss = evaluate(model, val_data)
            print(
                f"Passo {step}/{TRAIN_STEPS} | "
                f"treino={loss.item():.4f} | validação={val_loss:.4f}"
            )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": VOCAB_SIZE,
            "context": CONTEXT,
            "config": {
                "emb_size": EMB_SIZE,
                "heads": HEADS,
                "layers": LAYERS,
            },
            "tokenizer_format": "ghet-utf8-bytes-v1",
            "training_documents": len(train_docs),
            "validation_documents": len(val_docs),
            "seed": SEED,
        },
        MODEL_DIR / "ghet.pt",
    )
    tokenizer.save(MODEL_DIR / "vocab.json")
    print("Treinamento concluído; pesos e tokenizador salvos juntos.")


if __name__ == "__main__":
    main()
