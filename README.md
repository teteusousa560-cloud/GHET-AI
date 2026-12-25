# GHET 3.1 NOX

Modelo de linguagem experimental desenvolvido do zero neste repositório, com Transformer causal em PyTorch. O projeto não carrega pesos de outro modelo.

## Identidade da versão

- Nome: **GHET 3.1 NOX**
- Versão do projeto: **3.1.0**
- Arquitetura: Transformer causal compacto, pré-normalizado, 6 blocos, dimensão 128, 4 cabeças e contexto de 256 tokens.
- Tokenizador: BPE próprio, aprendido exclusivamente a partir do corpus de treino.
- Pesos: inicializados do zero; cada treinamento cria um novo checkpoint.

## Estado real — 25/12/2026

**GHET 3.1 NOX é um protótipo próprio, ainda em construção e sem pesos treinados publicados nesta versão.** O código contém a arquitetura Transformer causal e o tokenizador BPE. Os arquivos `models/ghet.pt` e `models/vocab.json` só serão criados depois de uma execução de treino concluída e validada.

O modo auxiliar que conectava ao Qwen pré-treinado foi removido. O comando oficial de conversa é `python -m core.chat`; ele informa claramente quando os pesos ainda não existem.

A coleta automática da Wikipédia é uma fonte de textos informativos, não um conjunto suficiente para ensinar conversa natural. Também foi incluído um pequeno conjunto de diálogos originais em português para ensinar o formato de pergunta e resposta. Esses exemplos são apenas um começo, não substituem um corpus amplo e variado.

**O GHET ainda não é comparável a Claude ou ChatGPT.** Um tokenizador melhor e alguns diálogos ajudam a base técnica, mas qualidade depende de muito mais dados, capacidade, treinamento e avaliação.

## 1. Diagnosticar os dados no Termux

Na pasta do projeto:

```bash
python -m training.diagnostico
```

Esse comando é leve: só lê arquivos de texto, não importa PyTorch e não inicia treinamento. Para falhar quando o corpus estiver incompleto:

```bash
python -m training.diagnostico --strict
```

## 2. Preparar o corpus

Coloque arquivos `.txt` em `data/corpus/`. Use apenas conteúdo de domínio público, CC0 ou com licença que permita explicitamente reutilização para treinamento. Registre as fontes em `data/corpus/FONTES.md`.

O treinamento exige no mínimo 500 documentos úteis e 100.000 caracteres. Esse é um limite técnico mínimo, não uma garantia de qualidade. Não use conversas privadas, dados pessoais, senhas ou documentos pessoais.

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

- `core/`: arquitetura, tokenizador BPE e conversa.
- `training/`: treinamento, coleta e diagnóstico do corpus.
- `data/corpus/`: textos licenciados e exemplos originais de diálogo.
- `models/`: checkpoints e vocabulário.
- `.github/workflows/`: automação de testes e treinamento.
