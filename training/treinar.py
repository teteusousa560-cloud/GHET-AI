"""Treinamento experimental do GHET com BPE e validação separada por documento."""
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from core.modelo import GHETBrain
from core.tokenizador import GHETTokenizer, EOS
from core.versao import MODEL_NAME, MODEL_VERSION, ARCHITECTURE, TOKENIZER_FORMAT, DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
MODEL_DIR = ROOT / "models"

SEED = 42
CONTEXT = DEFAULT_CONFIG["context"]
EMB_SIZE = DEFAULT_CONFIG["emb_size"]
HEADS = DEFAULT_CONFIG["heads"]
LAYERS = DEFAULT_CONFIG["layers"]
BATCH_SIZE = 4
TRAIN_STEPS = int(os.getenv("GHET_TRAIN_STEPS", "500"))
LEARNING_RATE = 2e-4
MIN_DOCUMENTS = 20
MIN_CHARACTERS = 2_000
TOKENIZER_VOCAB_SIZE = DEFAULT_CONFIG["vocab_target"]


def load_documents():
    paths = sorted(CORPUS_DIR.rglob("*.txt")) if CORPUS_DIR.exists() else []
    documents = []
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        documents.extend(part.strip() for part in raw.split("\n\n") if len(part.strip()) >= 80)
    documents = list(dict.fromkeys(documents))
    total_chars = sum(map(len, documents))
    print(f"Corpus encontrado: {len(documents):,} documentos, {total_chars:,} caracteres.")
    if len(documents) < MIN_DOCUMENTS or total_chars < MIN_CHARACTERS:
        raise RuntimeError(
            "Corpus insuficiente para o treino experimental. "
            f"Necessário: {MIN_DOCUMENTS} documentos e {MIN_CHARACTERS:,} caracteres; "
            f"encontrado: {len(documents)} documentos e {total_chars:,} caracteres."
        )
    rng = random.Random(SEED)
    rng.shuffle(documents)
    val_count = max(1, int(len(documents) * 0.05))
    val_count = min(val_count, len(documents) - 1)
    return documents[val_count:], documents[:val_count]


def encode_documents(documents, tokenizer):
    ids = []
    for document in documents:
        ids.extend(tokenizer.encode(document))
        ids.append(tokenizer.stoi[EOS])
    return torch.tensor(ids, dtype=torch.long)


def make_batch(source):
    if len(source) <= CONTEXT + 1:
        raise ValueError("Conjunto de treino menor que o contexto.")
    starts = torch.randint(0, len(source) - CONTEXT, (BATCH_SIZE,))
    x = torch.stack([source[int(i):int(i) + CONTEXT] for i in starts])
    y = torch.stack([source[int(i) + 1:int(i) + CONTEXT + 1] for i in starts])
    return x, y


@torch.no_grad()
def evaluate(model, source):
    model.eval()
    losses = []
    for start in range(0, len(source) - CONTEXT, CONTEXT):
        chunk = source[start:start + CONTEXT + 1]
        if len(chunk) == CONTEXT + 1:
            logits = model(chunk[:-1].unsqueeze(0))
            losses.append(F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), chunk[1:].reshape(-1)
            ).item())
    model.train()
    if not losses:
        raise RuntimeError(
            f"Validação curta demais: precisa de pelo menos {CONTEXT + 1} tokens."
        )
    return sum(losses) / len(losses)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_docs, val_docs = load_documents()

    tokenizer = GHETTokenizer(" ".join(train_docs), vocab_size=TOKENIZER_VOCAB_SIZE)
    train_data = encode_documents(train_docs, tokenizer)
    val_data = encode_documents(val_docs, tokenizer)

    # Documentos curtos podem produzir uma validação menor que um bloco.
    # Completa-se a validação retirando tokens do fim do treino, sem sobreposição.
    minimum_validation = CONTEXT + 1
    if len(val_data) < minimum_validation:
        needed = minimum_validation - len(val_data)
        if len(train_data) <= needed + CONTEXT + 1:
            raise RuntimeError(
                "Corpus tokenizado insuficiente para separar treino e validação "
                f"com pelo menos {minimum_validation} tokens de validação."
            )
        val_data = torch.cat((train_data[-needed:], val_data))
        train_data = train_data[:-needed]
        print(
            f"Validação complementada com {needed} tokens retirados do fim do treino; "
            f"agora tem {len(val_data):,} tokens."
        )

    model = GHETBrain(
        vocab_size=tokenizer.vocab_size, emb_size=EMB_SIZE, heads=HEADS,
        layers=LAYERS, ffn_size=DEFAULT_CONFIG["ffn_size"],
        context=CONTEXT, dropout=DEFAULT_CONFIG["dropout"]
    )
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_NAME} v{MODEL_VERSION} | parâmetros: {parameter_count:,} | vocabulário BPE: {tokenizer.vocab_size}")
    print(f"Treino: {len(train_docs)} docs / {len(train_data):,} tokens; "
          f"validação: {len(val_docs)} docs / {len(val_data):,} tokens.")
    print("AVISO: treino de protótipo em corpus pequeno; não equivale a um assistente geral.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    best_val = float("inf")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for step in range(1, TRAIN_STEPS + 1):
        x, y = make_batch(train_data)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == TRAIN_STEPS:
            val_loss = evaluate(model, val_data)
            print(f"Passo {step}/{TRAIN_STEPS} | treino={loss.item():.4f} | val={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                checkpoint = {
                    "model_name": MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "architecture": ARCHITECTURE,
                    "model_state_dict": model.state_dict(),
                    "vocab_size": tokenizer.vocab_size,
                    "context": CONTEXT,
                    "config": DEFAULT_CONFIG.copy(),
                    "tokenizer_format": TOKENIZER_FORMAT,
                    "training_documents": len(train_docs),
                    "validation_documents": len(val_docs),
                    "training_steps": step,
                    "validation_loss": best_val,
                    "seed": SEED,
                }
                temporary = MODEL_DIR / "ghet.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(MODEL_DIR / "ghet.pt")
                tokenizer.save(MODEL_DIR / "vocab.json")

    print(f"Treinamento experimental finalizado. Melhor perda de validação: {best_val:.4f}")


if __name__ == "__main__":
    main()
