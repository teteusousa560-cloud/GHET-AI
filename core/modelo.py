"""Transformer causal próprio do GHET 2.5."""
import torch
from torch import nn


class GHETBrain(nn.Module):
    def __init__(self, vocab_size, emb_size=256, heads=8, layers=6,
                 context=128, dropout=0.1):
        super().__init__()
        if emb_size <= 0 or heads <= 0 or layers <= 0 or context < 2:
            raise ValueError("Dimensões, cabeças, camadas e contexto devem ser positivos.")
        if emb_size % heads:
            raise ValueError("emb_size precisa ser divisível por heads")
        self.context = context
        self.token_embedding = nn.Embedding(vocab_size, emb_size)
        self.position_embedding = nn.Embedding(context, emb_size)
        block = nn.TransformerEncoderLayer(
            d_model=emb_size,
            nhead=heads,
            dim_feedforward=emb_size * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=layers)
        self.norm = nn.LayerNorm(emb_size)
        self.output = nn.Linear(emb_size, vocab_size)

    def forward(self, tokens):
        if tokens.ndim != 2:
            raise ValueError("tokens deve ter formato [lote, sequência]")
        _, length = tokens.shape
        if length == 0 or length > self.context:
            raise ValueError(f"Sequência deve ter entre 1 e {self.context} tokens")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)[None, :, :]
        # Máscara triangular impede que cada posição veja tokens futuros.
        mask = torch.triu(
            torch.ones(length, length, device=tokens.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.transformer(x, mask=mask)
        return self.output(self.norm(x))
