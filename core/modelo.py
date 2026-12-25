import torch
from torch import nn


class GHETBrain(nn.Module):
    """Transformer causal pequeno para experimentos educacionais."""

    def __init__(
        self,
        vocab_size: int,
        emb_size: int = 128,
        heads: int = 4,
        layers: int = 2,
        context: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if emb_size % heads != 0:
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

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, length = tokens.shape
        if length > self.context:
            raise ValueError(f"Sequência excede o contexto {self.context}")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)[None, :, :]
        causal_mask = torch.triu(
            torch.ones(length, length, device=tokens.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.transformer(x, mask=causal_mask)
        return self.output(self.norm(x))
