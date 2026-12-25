# GHET 2.5

Modelo de linguagem experimental criado do zero neste repositório. Usa um Transformer causal próprio em PyTorch e um tokenizador BPE treinado no corpus do projeto. **Não usa pesos de Qwen, Llama, Gemma, Claude ou qualquer outro modelo pré-treinado.**

## Arquitetura 2.5 — alvo de aproximadamente 15 milhões

- 16 camadas Transformer causais.
- 24 cabeças de atenção.
- Dimensão interna (embedding): 192; cada cabeça recebe 8 dimensões.
- Feed-forward: 608 unidades por bloco.
- Contexto: 128 tokens.
- Vocabulário BPE pretendido: até 23.000 tokens.
- Pesos inicializados do zero e aprendidos durante o treinamento.

**Contagem real:** com vocabulário completo de 23.000 tokens, esta configuração tem aproximadamente 15,01 milhões de parâmetros. O BPE só aprende tokens que aparecem nos textos. Com o corpus atual pequeno, o vocabulário real fica abaixo de 23.000 e a contagem do checkpoint também será menor. Não vamos inventar tokens sem dados só para inflar o número.

Mais parâmetros não criam conhecimento automaticamente. A qualidade depende de dados suficientes, variados e corretos, além de treinamento e avaliação. O corpus atual é um protótipo, não uma base para alegar capacidade equivalente a assistentes comerciais.

## Componentes

- `core/modelo.py`: Transformer causal.
- `core/tokenizador.py`: tokenizador BPE.
- `core/conversar.py`: carregamento e geração.
- `training/`: preparação, diagnóstico e treinamento.
- `data/corpus/`: textos e diálogos de treinamento.
- `tests/`: testes de arquitetura e tokenizador.
- `.github/workflows/treinar.yml`: treinamento remoto em runner de CPU.

## Testes

```bash
python -m unittest discover -s tests -v
```

## Diagnóstico e treinamento

```bash
python -m training.diagnostico
python -m training.treinar
```

Use somente conteúdo de domínio público, CC0 ou com licença que permita reutilização para treinamento. Não inclua conversas privadas, dados pessoais ou credenciais.

O GitHub Actions usa CPU e possui limites de tempo e memória. O telefone Android fica reservado para sincronização e testes leves. Não há promessa de treinamento contínuo gratuito nem de bilhões de parâmetros.

## Conversar

Depois de baixar `ghet.pt` e `vocab.json` do mesmo artefato e colocá-los em `models/`:

```bash
python -m core.chat
```

Os arquivos precisam pertencer à mesma execução e arquitetura. Checkpoints antigos são incompatíveis e devem ficar como backup.
