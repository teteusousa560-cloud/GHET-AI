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

## Modo conversacional local recomendado

O Transformer experimental treinado do zero nesta base ainda não é um assistente geral. Para obter conversação útil sem enviar mensagens a uma API externa, use o runtime com um modelo instrucional aberto já pré-treinado, servido localmente pelo llama.cpp. Nesse modo, GHET é a interface/persona e o modelo aberto fornece a capacidade linguística; não confunda isso com pesos treinados do zero pelo projeto.

Com o llama-server iniciado em `http://127.0.0.1:8080`, em outro terminal execute:

    python -m runtime.chat_local

O cliente usa apenas a biblioteca padrão do Python, mantém um histórico curto em memória e envia as mensagens para `/v1/chat/completions`. O modelo precisa estar carregado no servidor. Exemplo de inicialização no ambiente Termux, caso o llama.cpp e um GGUF compatível já estejam instalados:

    ~/GHET-Mobile-AI/src/llama.cpp/build/bin/llama-server -m ~/GHET-Mobile-AI/modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 2048 -t 2

Depois, em outro terminal:

    cd ~/GHET-AI/GHET-AI-GitHub
    python -m runtime.chat_local

O modelo de 0,5B é pequeno e tem limitações; não equivale ao Claude e pode errar. O servidor roda no próprio aparelho, portanto usa RAM, CPU e bateria. Para executar um modelo maior, será necessário hardware remoto com recursos apropriados, não apenas GitHub Actions. O runtime novo não substitui nem altera `models/ghet.pt` e `models/vocab.json`.

Testes do runtime:

    python -m unittest runtime.test_chat_local -v
