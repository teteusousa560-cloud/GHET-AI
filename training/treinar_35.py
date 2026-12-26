"""Treinamento remoto do GHET 3.5 NOX. Nunca executar no Android/Termux."""
import os, sys, random
from pathlib import Path

if sys.platform != "linux" or os.getenv("TERMUX_VERSION") or "ANDROID_ROOT" in os.environ:
    raise SystemExit("BLOQUEADO: treino permitido somente em servidor Linux remoto.")

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from core.config_35 import DEFAULT_CONFIG, TARGET_PARAMETERS, MODEL_NAME, MODEL_VERSION
from core.modelo_35 import GHET35, count_parameters

ROOT = Path(__file__).resolve().parents[1]
CORPUS, OUT = ROOT / "data" / "corpus", ROOT / "models"
TOKENIZER_PATH = OUT / "tokenizer-ghet35.json"
MIN_DOCS, MIN_CHARS = 500, 100_000_000
STEPS = int(os.getenv("GHET35_STEPS", "100000"))
BATCH = int(os.getenv("GHET35_BATCH", "1"))
ACCUM = int(os.getenv("GHET35_GRAD_ACCUM", "32"))
LR = float(os.getenv("GHET35_LR", "2e-4"))
SEED = 42

def load_texts():
    docs, seen = [], set()
    for path in sorted(CORPUS.rglob("*.txt")):
        for raw in path.read_text(encoding="utf-8").split("\n\n"):
            doc = raw.strip()
            if len(doc) >= 80 and doc not in seen:
                seen.add(doc); docs.append(doc)
    chars = sum(map(len, docs))
    print(f"Corpus: {len(docs):,} documentos | {chars:,} caracteres", flush=True)
    if len(docs) < MIN_DOCS or chars < MIN_CHARS:
        raise SystemExit(f"BLOQUEADO: exige {MIN_DOCS} documentos e {MIN_CHARS:,} caracteres.")
    return docs

def build_tokenizer(docs):
    OUT.mkdir(parents=True, exist_ok=True)
    if TOKENIZER_PATH.exists():
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        if tok.get_vocab_size() != DEFAULT_CONFIG["vocab_size"]:
            raise SystemExit("Tokenizador salvo incompatível com vocabulário 32000.")
        return tok
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=DEFAULT_CONFIG["vocab_size"], min_frequency=2,
                                  special_tokens=["[UNK]", "[EOS]"], show_progress=True)
    # Treina diretamente do iterador para não duplicar o corpus em um arquivo gigante.
    tok.train_from_iterator(iter(docs), trainer=trainer, length=len(docs))
    if tok.get_vocab_size() != DEFAULT_CONFIG["vocab_size"]:
        raise SystemExit(f"Tokenizador produziu {tok.get_vocab_size()} tokens, esperado 32000.")
    tok.save(str(TOKENIZER_PATH))
    return tok

def encode_docs(docs, tok):
    eos, ids = tok.token_to_id("[EOS]"), []
    for doc in docs:
        ids.extend(tok.encode(doc).ids); ids.append(eos)
    return torch.tensor(ids, dtype=torch.long)

def get_batch(data, device):
    c = DEFAULT_CONFIG["context"]
    starts = torch.randint(0, len(data)-c-1, (BATCH,))
    x = torch.stack([data[int(i):int(i)+c] for i in starts]).to(device)
    y = torch.stack([data[int(i)+1:int(i)+c+1] for i in starts]).to(device)
    return x, y

def main():
    if not torch.cuda.is_available():
        raise SystemExit("BLOQUEADO: CUDA/NVIDIA não disponível.")
    prop = torch.cuda.get_device_properties(0)
    if prop.total_memory < 48 * 1024**3:
        raise SystemExit("BLOQUEADO: mínimo preliminar de 48 GiB VRAM; não garante ausência de OOM.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("BLOQUEADO: GPU precisa suportar BF16.")
    random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    docs = load_texts(); random.Random(SEED).shuffle(docs)
    nval = max(1, int(len(docs)*0.02))
    tok = build_tokenizer(docs[nval:])
    train, valid = encode_docs(docs[nval:], tok), encode_docs(docs[:nval], tok)
    c = DEFAULT_CONFIG["context"]
    if len(train) <= c+1 or len(valid) <= c+1:
        raise SystemExit("Corpus tokenizado insuficiente para treino e validação.")
    device = torch.device("cuda")
    # Pesos mestre e estados do AdamW ficam em FP32; BF16 é usado só no cálculo.
    model = GHET35().to(device=device)
    params = count_parameters(model)
    if params != TARGET_PARAMETERS: raise SystemExit(f"Parâmetros divergentes: {params:,}")
    for block in model.blocks: block.gradient_checkpointing = True
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1, fused=True)
    OUT.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    start_step = 1
    resume_path = OUT / "ghet35-last.pt"
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        start_step = int(saved.get("step", 0)) + 1
        best = float(saved.get("best_validation_loss", best))
        print(f"Retomando pesos do passo {start_step-1}; otimizador reiniciado.", flush=True)
    opt.zero_grad(set_to_none=True)
    print(f"{MODEL_NAME} {MODEL_VERSION} | {params:,} parâmetros | GPU={prop.name}", flush=True)
    for step in range(start_step, STEPS+1):
        model.train(); train_loss = 0.0
        for _ in range(ACCUM):
            x,y = get_batch(train, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1,tok.get_vocab_size()), y.reshape(-1))/ACCUM
            loss.backward(); train_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if step == 1 or step % 100 == 0:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x,y = get_batch(valid, device)
                val_loss = F.cross_entropy(model(x).float().reshape(-1,tok.get_vocab_size()),y.reshape(-1)).item()
            print(f"passo={step}/{STEPS} treino={train_loss:.4f} validação={val_loss:.4f}", flush=True)
            if val_loss < best:
                best = val_loss
                tmp = OUT/"ghet35.pt.tmp"
                torch.save({"model_name":MODEL_NAME,"model_version":MODEL_VERSION,
                    "architecture":"ghet-decoder-only-swiglu-1b","config":DEFAULT_CONFIG,
                    "model_state_dict":model.state_dict(),"parameters":params,"step":step,
                    "validation_loss":best,"seed":SEED,"tokenizer":TOKENIZER_PATH.name},tmp)
                tmp.replace(OUT/"ghet35.pt")
            # Checkpoint recuperável a cada 1.000 passos; salva pesos, não estados do AdamW.
            if step % 1000 == 0:
                tmp = OUT/"ghet35-last.pt.tmp"
                torch.save({"model_state_dict":model.state_dict(),"step":step,
                    "best_validation_loss":best,"parameters":params},tmp)
                tmp.replace(resume_path)
    print(f"Treino encerrado. Melhor loss: {best:.5f}", flush=True)

if __name__ == "__main__": main()
