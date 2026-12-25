"""Transformer causal compacto do GHET, implementado com PyTorch."""
import torch
from torch import nn


class GHETBrain(nn.Module):
    def __init__(self, vocab_size, emb_size=128, heads=4, layers=6,
                 context=256, dropout=0.1):
        super().__init__()
        if emb_size % heads:
            raise ValueError("emb_size precisa ser divisível por heads")
        self.context = context
        self.token_embedding = nn.Embedding(vocab_size, emb_size)
        self.position_embedding = nn.Embedding(context, emb_size)
        block = nn.TransformerEncoderLayer(
            d_model=emb_size, nhead=heads, dim_feedforward=emb_size * 4,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=layers)
        self.norm = nn.LayerNorm(emb_size)
        self.output = nn.Linear(emb_size, vocab_size)

    def forward(self, tokens):
        _, length = tokens.shape
        if length > self.context:
            raise ValueError(f"Sequência excede o contexto {self.context}")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)[None, :, :]
        mask = torch.triu(torch.ones(length, length, device=tokens.device,
                                     dtype=torch.bool), diagonal=1)
        x = self.transformer(x, mask=mask)
        return self.output(self.norm(x))
