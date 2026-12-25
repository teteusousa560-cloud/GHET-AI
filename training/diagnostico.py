"""Diagnóstico leve do corpus; não importa PyTorch nem inicia treinamento."""
import argparse
from pathlib import Path

from core.versao import MODEL_NAME, MODEL_VERSION

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
MIN_DOCUMENTS = 20
MIN_CHARACTERS = 2_000


def inspect_corpus():
    paths = sorted(CORPUS_DIR.rglob("*.txt")) if CORPUS_DIR.exists() else []
    documents = []
    file_count = 0
    for path in paths:
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"AVISO: arquivo ignorado (não é UTF-8): {path.relative_to(ROOT)}")
            continue
        file_count += 1
        documents.extend(
            part.strip() for part in raw.split("\n\n") if len(part.strip()) >= 80
        )

    unique_documents = list(dict.fromkeys(documents))
    total_chars = sum(len(doc) for doc in unique_documents)
    duplicates = len(documents) - len(unique_documents)
    print(f"=== {MODEL_NAME} v{MODEL_VERSION} | diagnóstico do corpus ===")
    print(f"Pasta: {CORPUS_DIR}")
    print(f"Arquivos .txt UTF-8: {file_count}")
    print(f"Documentos úteis: {len(unique_documents)}")
    print(f"Caracteres úteis: {total_chars:,}")
    print(f"Documentos repetidos removidos: {duplicates}")
    print(f"Mínimo do protótipo: {MIN_DOCUMENTS} documentos e {MIN_CHARACTERS:,} caracteres")
    ready = len(unique_documents) >= MIN_DOCUMENTS and total_chars >= MIN_CHARACTERS
    print("STATUS: PRONTO PARA TESTE DE TREINO" if ready else "STATUS: CORPUS INSUFICIENTE")
    if ready:
        print("AVISO: corpus pequeno de demonstração; não representa conhecimento geral.")
    return ready


def main():
    parser = argparse.ArgumentParser(description="Verifica os dados do GHET sem treinar.")
    parser.add_argument("--strict", action="store_true",
                        help="retorna código de erro se o corpus não atingir o mínimo")
    args = parser.parse_args()
    ready = inspect_corpus()
    if args.strict and not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
