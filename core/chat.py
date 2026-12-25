"""Conversa contínua com o GHET 1.7."""
from core.conversar import load_model, generate


def main():
    try:
        model, stoi, itos = load_model()
    except FileNotFoundError as error:
        print(f"ERRO: {error}")
        return

    print("\nGHET 1.7: Olá! Sou um protótipo experimental.")
    print("Português brasileiro neutro. Digite /sair para encerrar.\n")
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

        prompt = "\n".join(history + [f"Usuário: {user_text}", "GHET:"])
        answer = generate(
            model, stoi, itos, prompt,
            max_new_tokens=48, temperature=0.65, top_k=5,
        ).strip()
        if not answer:
            answer = "Ainda não consegui formular uma resposta."
        print(f"GHET: {answer}\n")
        history = (history + [f"Usuário: {user_text}", f"GHET: {answer}"])[-4:]


if __name__ == "__main__":
    main()
