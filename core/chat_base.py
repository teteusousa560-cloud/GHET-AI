"""Chat do GHET usando um modelo-base local via llama.cpp.

Este caminho usa pesos pré-treinados (não treina um LLM do zero).
Inicie antes o llama-server com o modelo Qwen2.5-Instruct em 127.0.0.1:8080.
"""
import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SYSTEM_PROMPT = """Você é GHET, um assistente de IA em português brasileiro.
Converse de forma natural, clara, útil e respeitosa.
Responda também a perguntas aleatórias e explique seu raciocínio em etapas
quando isso ajudar. Em programação, explique o código e indique como testá-lo.
Não invente fatos, resultados de testes ou fontes; admita quando não souber.
Não ajude com golpes, roubo, malware, invasões ou outras atividades prejudiciais.
"""


def ask_server(base_url, messages, max_tokens, temperature):
    payload = {
        "model": "ghet-local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    request = Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
        return result["choices"][0]["message"]["content"].strip()
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"llama-server respondeu HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(
            "Não consegui conectar ao llama-server. Inicie o servidor local "
            "e confirme o endereço (padrão: http://127.0.0.1:8080)."
        ) from error
    except (KeyError, IndexError, ValueError) as error:
        raise RuntimeError("Resposta inesperada do llama-server.") from error


def main():
    parser = argparse.ArgumentParser(description="Chat GHET com modelo-base local.")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("\nGHET — modo modelo-base local")
    print("Digite /sair para encerrar.\n")
    while True:
        try:
            prompt = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGHET: Até mais!")
            break
        if prompt.lower() in {"/sair", "/exit", "sair"}:
            print("GHET: Até mais!")
            break
        if not prompt:
            continue

        messages.append({"role": "user", "content": prompt})
        try:
            answer = ask_server(
                args.url, messages, args.max_tokens, args.temperature
            )
        except RuntimeError as error:
            messages.pop()
            print(f"GHET: {error}\n")
            continue

        if not answer:
            answer = "Não consegui formular uma resposta desta vez."
        print(f"GHET: {answer}\n")
        messages.append({"role": "assistant", "content": answer})
        # Mantém as instruções e as últimas 6 trocas para limitar o contexto.
        messages = [messages[0]] + messages[1:][-12:]


if __name__ == "__main__":
    main()
