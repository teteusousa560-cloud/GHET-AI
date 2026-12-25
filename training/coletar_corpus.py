"""Coleta textos públicos da Wikipédia em português para o corpus experimental.

A Wikipédia é licenciada sob CC BY-SA; a atribuição e a licença ficam
registradas em data/corpus/FONTES.md. O coletor guarda apenas texto público.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus" / "wikipedia_pt.txt"
API = "https://pt.wikipedia.org/w/api.php"
MIN_DOCS = 500
MIN_CHARS = 100_000
MAX_REQUESTS = 180


def fetch_batch():
    params = {
        "action": "query",
        "generator": "random",
        "grnnamespace": "0",
        "grnlimit": "10",
        "prop": "extracts",
        "explaintext": "1",
        "exsectionformat": "plain",
        "format": "json",
        "formatversion": "2",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url, headers={"User-Agent": "GHET-AI educational corpus collector/1.0"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("query", {}).get("pages", [])


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    documents = []
    seen = set()
    chars = 0
    for attempt in range(1, MAX_REQUESTS + 1):
        try:
            pages = fetch_batch()
        except Exception as exc:
            print(f"Falha na consulta {attempt}: {exc}")
            time.sleep(min(attempt, 10))
            continue
        for page in pages:
            title = page.get("title", "").strip()
            extract = page.get("extract", "").replace("\r", "")
            for paragraph in extract.split("\n"):
                paragraph = " ".join(paragraph.split()).strip()
                if len(paragraph) < 100 or paragraph in seen:
                    continue
                seen.add(paragraph)
                documents.append(paragraph)
                chars += len(paragraph)
                if len(documents) >= MIN_DOCS and chars >= MIN_CHARS:
                    break
            if len(documents) >= MIN_DOCS and chars >= MIN_CHARS:
                break
        print(f"Consulta {attempt}/{MAX_REQUESTS}: {len(documents)} textos, {chars:,} caracteres.")
        if len(documents) >= MIN_DOCS and chars >= MIN_CHARS:
            break
        time.sleep(0.25)

    OUT.write_text("\n\n".join(documents) + "\n", encoding="utf-8")
    print(f"Corpus salvo em {OUT.relative_to(ROOT)}")
    print(f"Resultado: {len(documents)} textos / {chars:,} caracteres.")
    if len(documents) < MIN_DOCS or chars < MIN_CHARS:
        raise SystemExit("Coleta incompleta: corpus ainda abaixo do mínimo.")


if __name__ == "__main__":
    main()
