"""Cliente de chat para um servidor local compatível com a API do llama.cpp.

Não treina nem finge que os pesos experimentais do GHET são um modelo geral.
Permite usar um modelo instrucional aberto executado localmente no aparelho.
"""
import argparse
import json
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "Você é GHET, um assistente em português brasileiro. "
    "Responda diretamente, com clareza e contexto. "
    "Se não souber, diga que não sabe; não invente fatos, fontes ou testes. "
    "Ajude com programação explicando riscos e verificando suposições."
)


def build_payload(messages, model="ghet-local", temperature=0.7, max_tokens=384):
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
        raise ValueError("Resposta inválida do servidor local.") from exc
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("O modelo local retornou uma resposta vazia.")
    return answer.strip()


def ask(base_url, messages, timeout=180, model="ghet-local"):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(build_payload(messages, model=model), ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise ConnectionError(
            "Não consegui acessar o servidor local. Inicie o llama-server em 127.0.0.1:8080. "
            f"Detalhe: {reason}"
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("O servidor local não retornou JSON válido.") from exc
    return extract_answer(data)


def main():
    parser = argparse.ArgumentParser(description="Chat GHET com modelo aberto executado localmente")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="URL base do llama-server")
    parser.add_argument("--model", default="ghet-local", help="Identificador aceito pelo servidor")
    parser.add_argument("--history", type=int, default=8, help="Quantidade máxima de mensagens anteriores")
    args = parser.parse_args()
    if args.history < 0:
        parser.error("--history precisa ser zero ou maior")

    print("GHET — modo local com modelo instrucional aberto")
    print("Digite /sair para encerrar. O modelo precisa estar carregado no llama-server.\n")
    history = []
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
            answer = ask(args.url, messages, model=args.model)
        except (ConnectionError, ValueError, TimeoutError) as exc:
            print(f"GHET: {exc}\n")
            continue
        print(f"GHET: {answer}\n")
        history = (messages + [{"role": "assistant", "content": answer}])[-args.history:] if args.history else []


if __name__ == "__main__":
    main()
