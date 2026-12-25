"""Valida o corpus local em português; não depende de APIs externas."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
MIN_DOCS, MIN_CHARS = 20, 2_000


def main():
    paths = sorted(CORPUS_DIR.rglob("*.txt")) if CORPUS_DIR.exists() else []
    documents = []
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        documents.extend(
            part.strip() for part in raw.split("\n\n") if len(part.strip()) >= 80
        )
    documents = list(dict.fromkeys(documents))
    chars = sum(map(len, documents))
    print(f"Corpus local: {len(documents)} documentos / {chars:,} caracteres.")
    print("Fonte: exemplos de conversa incluídos no repositório.")
    if len(documents) < MIN_DOCS or chars < MIN_CHARS:
        raise SystemExit(
            f"Corpus insuficiente: mínimo {MIN_DOCS} documentos e "
            f"{MIN_CHARS:,} caracteres."
        )
    print("Corpus mínimo aprovado. Isso valida o pipeline, não comprova inteligência ampla.")


if __name__ == "__main__":
    main()
