"""Chat contínuo com o GHET experimental."""
from core.conversar import load_model, generate


def main():
    try:
        model, tokenizer = load_model()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERRO: {error}")
        return
    print("\nGHET: protótipo experimental. Digite /sair para encerrar.\n")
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
        answer = generate(model, tokenizer, prompt, 100, 0.7, 20).strip()
        print(f"GHET: {answer or 'Ainda não consegui responder.'}\n")
        history = (history + [f"Usuário: {user_text}", f"GHET: {answer}"])[-6:]


if __name__ == "__main__":
    main()
