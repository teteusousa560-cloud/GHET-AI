# GHET-AI

Modelo de linguagem experimental desenvolvido do zero neste repositório, usando uma arquitetura Transformer em PyTorch. Não utiliza pesos de outro modelo.

## Estado real do projeto

- Arquitetura experimental atual: Transformer causal com 6 blocos, dimensão 128 e contexto de 256 caracteres.
- Tokenizador atual: vocabulário de caracteres aprendido apenas a partir do conjunto de treino.
- Treinamento: divisão treino/validação por documento, métricas de perda, sementes reproduzíveis e salvamento do melhor checkpoint.
- O modelo ainda **não** é comparável a Claude, ChatGPT ou outros modelos grandes. Milhões de parâmetros não garantem conhecimento ou raciocínio.

## Dados

Leia [data/corpus/README.md](data/corpus/README.md). O treinamento exige pelo menos 500 documentos e 100.000 caracteres em `data/corpus/`. O arquivo de exemplos em `data/treino.txt` não é suficiente e não é usado como corpus principal.

## Treinar

No GitHub: Actions → Treinar GHET-AI → Run workflow. Também há uma execução semanal agendada. O trabalho para com uma mensagem clara se o corpus mínimo não estiver presente.

Para um teste curto, defina `GHET_TRAIN_STEPS=10` no ambiente. O padrão é 3.000 passos.

## Executar no Termux

Depois de baixar `ghet.pt` e `vocab.json` do mesmo artefato, coloque ambos em `models/` e execute:

```bash
python -m core.chat
```

O celular apenas executa a inferência; o treinamento acontece no runner do GitHub Actions.

## Limitações

O executor padrão `ubuntu-latest` tem recursos limitados e não oferece GPU dedicada. Este projeto não tenta treinar bilhões de parâmetros nesse ambiente. Primeiro precisamos de dados licenciados, testes e evidências de melhoria.
