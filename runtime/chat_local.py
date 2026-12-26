"""Cliente HTTP do GHET para inferência em servidor remoto.

Não carrega pesos, não inicia servidor local e não usa 127.0.0.1.
Configure GHET_API_URL com o endpoint HTTPS remoto compatível com OpenAI Chat Completions.
"""
import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request

SYSTEM_PROMPT = (
    "Você é GHET, um assistente em português brasileiro. "
    "Responda diretamente, com clareza e contexto. "
    "Se não souber, diga que não sabe; não invente fatos, fontes ou testes. "
    "Ajude com programação explicando riscos e verificando suposições."
)


def validate_remote_url(base_url):
    parsed = urllib.parse.urlparse(str(base_url).strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("GHET exige um endpoint remoto HTTPS; localhost e HTTP não são permitidos.")
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost"):
        raise ValueError("Servidor local bloqueado: o modelo deve ficar fora do celular.")
    return str(base_url).rstrip("/")


def build_payload(messages, model="ghet-3.5-nox", temperature=0.7, max_tokens=384):
    return {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *messages],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }


def extract_answer(data):
    try:
        answer = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Resposta inválida do servidor remoto GHET.") from exc
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("O servidor remoto retornou uma resposta vazia.")
    return answer.strip()


def ask(base_url, messages, timeout=180, model="ghet-3.5-nox", api_key=None):
    base_url = validate_remote_url(base_url)
    url = base_url + "/v1/chat/completions"
    body = json.dumps(build_payload(messages, model=model), ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise ConnectionError(f"Não consegui acessar o endpoint remoto GHET: {reason}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("O servidor remoto não retornou JSON válido.") from exc
    return extract_answer(data)


def main():
    parser = argparse.ArgumentParser(description="Chat GHET por inferência HTTPS remota")
    parser.add_argument("--url", default=os.getenv("GHET_API_URL"),
                        help="endpoint HTTPS remoto (ou variável GHET_API_URL)")
    parser.add_argument("--model", default=os.getenv("GHET_MODEL", "ghet-3.5-nox"))
    parser.add_argument("--history", type=int, default=8)
    if not os.getenv("GHET_API_URL"):
        parser.error("Configure GHET_API_URL com o endpoint HTTPS remoto; nenhum modelo será carregado no celular.")
    args = parser.parse_args()
    if args.history < 0:
        parser.error("--history precisa ser zero ou maior")
    try:
        validate_remote_url(args.url)
    except ValueError as exc:
        parser.error(str(exc))

    print("GHET — inferência em servidor remoto. Pesos não são carregados no celular.")
    print("Digite /sair para encerrar.\n")
    history = []
    api_key = os.getenv("GHET_API_KEY")
    while True:
        try:
            user_text = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGHET: Até a próxima!")
            break
        if user_text.lower() in {"/sair", "/exit", "sair"}:
            print("GHET: Até a próxima!")
            break
        if not user_text:
            continue
        messages = history + [{"role": "user", "content": user_text}]
        try:
            answer = ask(args.url, messages, model=args.model, api_key=api_key)
        except (ConnectionError, ValueError, TimeoutError) as exc:
            print(f"GHET: {exc}\n")
            continue
        print(f"GHET: {answer}\n")
        history = (messages + [{"role": "assistant", "content": answer}])[-args.history:] if args.history else []


if __name__ == "__main__":
    main()
