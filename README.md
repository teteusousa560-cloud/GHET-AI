# GHET 2.5

Modelo de linguagem experimental criado do zero neste repositório. Esta linha de desenvolvimento usa um Transformer causal próprio em PyTorch e um tokenizador BPE treinado no corpus do projeto. **Não usa pesos de Qwen, Llama, Gemma, Claude ou qualquer outro modelo pré-treinado.**

## Configuração 2.5

- Arquitetura: Transformer causal com 6 blocos.
- Dimensão interna: 256.
- Cabeças de atenção: 8.
- Contexto: 128 tokens.
- Feed-forward: 1.024 unidades por bloco (4 × dimensão).
- Tokenizador: BPE próprio.
- Pesos: inicializados aleatoriamente e aprendidos durante o treino.
- Escala esperada: aproximadamente 5 milhões de parâmetros, dependendo do vocabulário final. O treinador imprime a contagem exata.

Aumentar parâmetros não cria conhecimento automaticamente. O modelo só aprende padrões presentes nos dados e pode continuar produzindo texto ruim se o corpus for pequeno, repetitivo ou se o treino for insuficiente. Esta configuração é uma base experimental, não uma alegação de capacidade equivalente a assistentes comerciais.

## Componentes

- `core/modelo.py`: Transformer causal.
- `core/tokenizador.py`: tokenizador BPE.
- `core/conversar.py`: carregamento e geração.
- `training/`: preparação, diagnóstico e treinamento.
- `data/corpus/`: textos e diálogos de treinamento.
- `tests/`: testes de arquitetura e tokenizador.
- `.github/workflows/treinar.yml`: treinamento remoto em runner de CPU.

## Rodar testes

```bash
python -m unittest discover -s tests -v
```

## Diagnosticar dados

```bash
python -m training.diagnostico
```

O diagnóstico verifica quantidade e qualidade estrutural mínima; passar nele não significa que o corpus seja suficiente para ensinar linguagem geral. Use conteúdo de domínio público, CC0 ou com licença que permita reutilização para treinamento. Não inclua conversas privadas, dados pessoais ou credenciais.

## Treinar

O treino ocorre em ambiente com PyTorch. No GitHub, abra Actions → Treinar GHET 2.5 → Run workflow. O workflow executa testes, valida o corpus, treina pesos do zero e publica os arquivos `ghet.pt` e `vocab.json` juntos como artefato.

O runner gratuito usa CPU e tem limites de tempo e memória. O aparelho Android fica reservado para sincronização, testes leves e inferência; não é necessário treinar o modelo no telefone. Não há promessa de treinamento contínuo gratuito nem de bilhões de parâmetros.

## Conversar

Depois de baixar `ghet.pt` e `vocab.json` do mesmo artefato da versão 2.5 e colocá-los em `models/`:

```bash
python -m core.chat
```

Os arquivos precisam pertencer à mesma execução e arquitetura. Checkpoints 4.x ou anteriores são incompatíveis e devem ser mantidos como backup, não renomeados para parecer compatíveis.

## Próximas etapas

1. Aumentar o corpus com fontes permitidas e diálogos originais revisados.
2. Melhorar a separação treino/validação e medir perda sem vazamento de documentos.
3. Avaliar coerência, repetição e respostas a perguntas que não aparecem no treino.
4. Ajustar arquitetura e hiperparâmetros somente com resultados medidos.
5. Só então planejar uma versão maior.
