# GHET 3.0 NOX

Modelo de linguagem experimental desenvolvido do zero neste repositório, com Transformer causal em PyTorch. O projeto não carrega pesos de outro modelo.

## Identidade da versão

- Nome: **GHET 3.0 NOX**
- Versão do projeto: **3.0.0**
- Arquitetura: Transformer causal compacto, pré-normalizado, 6 blocos, dimensão 128, 4 cabeças e contexto de 256 caracteres.
- Tokenizador: caracteres aprendidos exclusivamente a partir do corpus de treino.
- Pesos: inicializados do zero; cada treinamento cria um novo checkpoint.

## Estado real — 25/12/2026

**GHET 3.0 NOX é o nosso modelo próprio; ainda está em construção e não há pesos treinados publicados.** O código contém a arquitetura Transformer causal e o tokenizador, mas `models/ghet.pt` e `models/vocab.json` só serão criados depois de uma execução de treino concluída e validada.

O modo auxiliar que conectava ao Qwen pré-treinado foi removido para não confundir um modelo externo com o cérebro próprio do GHET. O comando oficial de conversa é somente `python -m core.chat` e ele deve informar claramente quando os pesos ainda não existem.

A coleta automática de textos é uma etapa separada. O diagnóstico local mostrar zero arquivos significa que a coleta ainda não foi executada no Termux; a rotina do GitHub Actions coleta em seu próprio ambiente, não preenche automaticamente a pasta do celular. O corpus atual é um ponto de partida experimental, não uma garantia de conversa natural.

**Não é um modelo comparável a Claude ou ChatGPT.** A versão 3.0 organiza a base técnica e o fluxo de diagnóstico/treino; inteligência depende de dados, escala, treinamento e avaliação.

## 1. Diagnosticar os dados no Termux

Na pasta do projeto:

```bash
python -m training.diagnostico
```

Esse comando é leve: só lê arquivos de texto, não importa PyTorch e não inicia treinamento. Para fazer o comando falhar quando o corpus estiver incompleto:

```bash
python -m training.diagnostico --strict
```

## 2. Preparar o corpus

Coloque arquivos `.txt` em `data/corpus/`. Leia [data/corpus/README.md](data/corpus/README.md). Use apenas conteúdo de domínio público, CC0 ou com licença que permita explicitamente reutilização para treinamento. Registre as fontes em `data/corpus/FONTES.md`.

O treinamento exige no mínimo 500 documentos úteis e 100.000 caracteres. Não use conversas privadas, dados pessoais, senhas ou documentos pessoais.

## 3. Treinar

O treinamento padrão usa 3.000 passos. Para um teste técnico curto, defina `GHET_TRAIN_STEPS=10`. Um teste curto valida o fluxo, não produz um chatbot inteligente.

No GitHub: Actions → Treinar GHET-AI → Run workflow. O runner atual é CPU e tem limite de tempo; não é adequado para treinar bilhões de parâmetros nem um modelo da classe Claude.

## 4. Executar no Termux

Baixe `ghet.pt` e `vocab.json` do mesmo artefato de treinamento e coloque os dois em `models/`. Depois:

```bash
python -m core.chat
```

O Termux será usado para diagnóstico, testes leves e inferência. Não vamos executar treinamento pesado no Moto G05.

## Estrutura

- `core/`: arquitetura, tokenizador e conversa.
- `training/`: treinamento e diagnóstico do corpus.
- `data/corpus/`: textos licenciados.
- `models/`: checkpoints e vocabulário.
- `.github/workflows/`: automação de testes e treinamento.
