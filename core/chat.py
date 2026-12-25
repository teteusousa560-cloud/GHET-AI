"""Chat contínuo com o GHET 2.5 próprio."""
from core.conversar import load_model, generate
from core.versao import MODEL_NAME, MODEL_VERSION


def main():
    try:
        model, tokenizer = load_model()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERRO: {error}")
        return
    print(f"\n{MODEL_NAME} v{MODEL_VERSION} — modelo experimental treinado do zero. Digite /sair para encerrar.\n")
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
        answer = generate(model, tokenizer, prompt, 120, 0.7, 24).strip()
        print(f"GHET: {answer or 'Ainda não consegui responder.'}\n")
        history = (history + [f"Usuário: {user_text}", f"GHET: {answer}"])[-8:]


if __name__ == "__main__":
    main()
