# GHET 3.5 NOX — projeto 1B

Esta branch inicia a arquitetura experimental GHET 3.5, um modelo decoder-only
Transformer criado no próprio projeto, sem pesos pré-treinados externos.

## Configuração planejada

- 22 blocos Transformer causais
- 16 cabeças de atenção (dimensão por cabeça: 128)
- dimensão interna: 2.048
- FFN SwiGLU: 4.224
- vocabulário: 32.000 tokens
- contexto: 2.048 tokens
- embeddings de token compartilhados com a saída
- aproximadamente 1.010.374.144 parâmetros treináveis

A contagem é uma estimativa analítica para a implementação atual. Deve ser
confirmada com count_parameters() após a construção do modelo em ambiente
com memória suficiente.

## Limites importantes

O modelo completo não deve ser carregado nem treinado no Moto G05. Mesmo
pesos em precisão reduzida exigem vários GB, e treinamento exige memória
adicional para gradientes, estados do otimizador e ativações. Use o celular
apenas para editar, sincronizar e executar testes pequenos.

GitHub Actions gratuito baseado em CPU não é uma plataforma adequada para
treinar este modelo de 1B. Esta branch contém a arquitetura inicial, não um
checkpoint treinado nem um serviço de treinamento ativo.

## Teste pequeno

A arquitetura aceita configuração reduzida para testes unitários. Não use
build_default_model() no Android.
