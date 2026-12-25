"""Coleta artigos da Wikipédia em português e preserva a atribuição das fontes."""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
OUT = CORPUS_DIR / "wikipedia_pt.txt"
SOURCES = CORPUS_DIR / "FONTES.md"
API = "https://pt.wikipedia.org/w/api.php"
MIN_DOCS, MIN_CHARS, MAX_REQUESTS = 500, 100_000, 80
MAX_SECONDS = 300


def fetch_batch():
    params = {
        "action": "query", "generator": "random", "grnnamespace": "0",
        "grnlimit": "10", "prop": "extracts", "explaintext": "1",
        "exsectionformat": "plain", "format": "json", "formatversion": "2",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url, headers={"User-Agent": "GHET-AI educational corpus collector/1.3"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("query", {}).get("pages", [])


def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    documents, seen, sources = [], set(), {}
    chars = 0
    deadline = time.monotonic() + MAX_SECONDS
    for attempt in range(1, MAX_REQUESTS + 1):
        if time.monotonic() >= deadline:
            print(f"Limite de tempo atingido ({MAX_SECONDS}s); encerrando a coleta.")
            break
        try:
            pages = fetch_batch()
        except Exception as exc:
            print(f"Falha na consulta {attempt}: {exc}")
            time.sleep(0.5)
            continue
        for page in pages:
            title = page.get("title", "").strip()
            extract = page.get("extract", "").replace("\r", "").strip()
            normalized = "\n".join(
                line.strip() for line in extract.splitlines() if line.strip()
            )
            if len(normalized) < 100 or normalized in seen:
                continue
            seen.add(normalized)
            documents.append(normalized)
            chars += len(normalized)
            if title:
                sources[title] = (
                    "https://pt.wikipedia.org/wiki/"
                    + urllib.parse.quote(title.replace(" ", "_"))
                )
            if len(documents) >= MIN_DOCS and chars >= MIN_CHARS:
                break
        print(
            f"Consulta {attempt}/{MAX_REQUESTS}: "
            f"{len(documents)} artigos, {chars:,} caracteres."
        )
        if len(documents) >= MIN_DOCS and chars >= MIN_CHARS:
            break
        time.sleep(0.1)

    # O treinador separa documentos por duas quebras de linha.
    OUT.write_text("\n\n".join(documents) + "\n", encoding="utf-8")
    lines = [
        "# Fontes do corpus GHET", "",
        "Coleta automática da Wikipédia em português.",
        "Licença geral declarada: Creative Commons Atribuição-CompartilhaIgual (CC BY-SA).",
        "Os artigos podem ter avisos/licenças específicos; confira cada página antes de redistribuir.",
        "", "## Artigos incluídos", "",
    ]
    lines.extend(
        f"- [{title}]({url}) — Wikipédia, CC BY-SA."
        for title, url in sorted(sources.items())
    )
    SOURCES.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Corpus salvo: {OUT.relative_to(ROOT)}")
    print(f"Fontes registradas: {SOURCES.relative_to(ROOT)}")
    print(f"Resultado: {len(documents)} artigos / {chars:,} caracteres.")
    if len(documents) < MIN_DOCS or chars < MIN_CHARS:
        raise SystemExit("Coleta incompleta: corpus ainda abaixo do mínimo.")


if __name__ == "__main__":
    main()
