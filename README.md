# GHET 4.5 NOX

Modelo de linguagem experimental desenvolvido do zero neste repositório, com Transformer causal em PyTorch. Não utiliza pesos de Qwen, Llama, Gemma, Claude ou qualquer outro modelo pré-treinado.

## Identidade

- Nome: **GHET 4.5 NOX**
- Versão: **4.5.0**
- Arquitetura experimental: Transformer causal, 8 blocos, dimensão 192, 6 cabeças e contexto de 512 tokens.
- Tokenizador: BPE próprio, aprendido exclusivamente com o corpus de treino.
- Pesos: inicializados do zero em cada treinamento.
- Escala: alguns milhões de parâmetros, não bilhões. A contagem exata depende do vocabulário e é impressa pelo treinador.

## Estado real

Esta atualização altera a configuração e a identificação do código. Ela **não cria automaticamente um checkpoint treinado**, não adiciona conhecimento por si só e não torna o GHET comparável ao Gemini, Claude ou ChatGPT. Os pesos ghet.pt e vocab.json precisam ser gerados juntos por um treinamento concluído.

O GHET ainda não tem sentimentos reais, visão computacional nem pesquisa autônoma integrada. Podemos construir uma personalidade expressiva e interfaces separadas para pesquisa e análise visual, mas esses recursos exigem ferramentas externas e testes próprios. Não devem ser anunciados como prontos antes de existirem.

## Plano de evolução 4.5

1. Base linguística: ampliar o corpus em português com conteúdo permitido e diálogos revisados.
2. Treino controlado: executar etapas reproduzíveis, com validação separada e salvamento do melhor checkpoint.
3. Avaliação: medir perda de validação, repetição, coerência e qualidade em perguntas ausentes do treino.
4. Ferramentas seguras: projetar interfaces separadas para pesquisa, análise de imagens, cálculos e geração de código. Código gerado será texto para revisão, não execução automática.
5. Interface pessoal: manter histórico local e pedir autorização explícita para acessar arquivos ou serviços externos.

Cinco treinamentos independentes simultâneos não multiplicam inteligência nem garantem aceleração. Em um runner de CPU limitado, eles disputariam memória e processador. Paralelismo só deve ser adotado após medições, com checkpoints separados e comparação objetiva.

## Dados e treinamento

O corpus atual é pequeno. A Wikipédia fornece material informativo, mas não substitui dados de conversa, instruções, raciocínio e código com licenças compatíveis. Use apenas dados de domínio público, CC0 ou com licença que permita reutilização para treinamento. Não use conversas privadas, dados pessoais ou credenciais.

O treinador exige pelo menos 500 documentos e 100.000 caracteres como barreira técnica mínima, não como garantia de qualidade. O treinamento padrão usa 3.000 passos e pode exceder os recursos de runners gratuitos. Não há promessa de bilhões de parâmetros ou treinamento gratuito contínuo.

### Diagnóstico

    python -m training.diagnostico

### Testes

    python -m unittest discover -s tests -v

### Treinamento

No GitHub: Actions → Treinar GHET-AI → Run workflow. O runner atual usa CPU e publica ghet.pt e vocab.json juntos como artefato. O treinamento não é executado no Moto G05.

### Conversa no Termux

Baixe os dois arquivos do mesmo artefato e coloque-os em models/:

    python -m core.chat

O Termux fica reservado para sincronização, testes leves e inferência. Checkpoints de versões anteriores são incompatíveis com a arquitetura 4.5 e precisam ser treinados novamente.

## Estrutura

- core/: arquitetura, tokenizador BPE e conversa.
- training/: treinamento, coleta e diagnóstico do corpus.
- data/corpus/: textos licenciados e diálogos originais.
- models/: checkpoint e vocabulário da mesma execução.
- .github/workflows/: automação de testes e treinamento.
