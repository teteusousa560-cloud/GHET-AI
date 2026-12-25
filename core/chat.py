"""Modo de conversa contínua do GHET (protótipo experimental).

Execute na raiz do repositório:
    python -m core.chat

Digite /sair para encerrar. O modelo é pequeno e pode responder sem coerência;
isso é esperado nesta primeira versão.
"""
from core.conversar import load_model, generate


def main():
    try:
        model, stoi, itos = load_model()
    except FileNotFoundError as error:
        print(f"ERRO: {error}")
        return

    print("\nGHET: Olá! Sou o protótipo GHET. Vamos conversar.")
    print("Digite /sair para encerrar.\n")

    history = ""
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

        prompt = (history + f"\nVocê: {user_text}\nGHET:")[-model.context:]
        prompt = "".join(char for char in prompt if char in stoi)
        if not prompt:
            prompt = next(iter(stoi))

        try:
            output = generate(
                model, stoi, itos, prompt,
                max_new_tokens=100,
                temperature=0.8,
                top_k=8,
            )
            answer = output[len(prompt):].strip()
            if not answer:
                answer = "(não consegui gerar uma resposta nesta tentativa)"
            print(f"GHET: {answer}\n")
            history = (prompt + answer)[-model.context:]
        except Exception as error:
            print(f"GHET: ocorreu um erro ao gerar texto: {error}\n")


if __name__ == "__main__":
    main()
