"""Decoder-only Transformer causal do GHET 3.5 NOX."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from core.config_35 import DEFAULT_CONFIG

class CausalSelfAttention(nn.Module):
    def __init__(self, emb_size, heads, dropout=0.0):
        super().__init__()
        if emb_size % heads:
            raise ValueError("emb_size precisa ser divisível por heads")
        self.heads = heads
        self.head_dim = emb_size // heads
        self.qkv = nn.Linear(emb_size, 3 * emb_size, bias=True)
        self.proj = nn.Linear(emb_size, emb_size, bias=True)
        self.dropout = dropout

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, length, self.heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(batch, length, width)
        return self.proj(y)

class SwiGLU(nn.Module):
    def __init__(self, emb_size, ffn_size):
        super().__init__()
        self.gate = nn.Linear(emb_size, ffn_size)
        self.up = nn.Linear(emb_size, ffn_size)
        self.down = nn.Linear(ffn_size, emb_size)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class TransformerBlock(nn.Module):
    def __init__(self, emb_size, heads, ffn_size, dropout=0.0, norm_eps=1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size, eps=norm_eps)
        self.attn = CausalSelfAttention(emb_size, heads, dropout)
        self.norm2 = nn.LayerNorm(emb_size, eps=norm_eps)
        self.mlp = SwiGLU(emb_size, ffn_size)
        self.dropout = nn.Dropout(dropout)
        self.gradient_checkpointing = False

    def forward(self, x):
        if self.gradient_checkpointing and self.training:
            attn = checkpoint(self.attn, self.norm1(x), use_reentrant=False)
            x = x + self.dropout(attn)
            mlp = checkpoint(self.mlp, self.norm2(x), use_reentrant=False)
            return x + self.dropout(mlp)
        x = x + self.dropout(self.attn(self.norm1(x)))
        return x + self.dropout(self.mlp(self.norm2(x)))

class GHET35(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        cfg = dict(DEFAULT_CONFIG)
        if config:
            cfg.update(config)
        d = cfg["emb_size"]
        if d % cfg["heads"]:
            raise ValueError("emb_size precisa ser divisível por heads")
        if cfg["context"] < 2 or cfg["vocab_size"] < 2:
            raise ValueError("contexto e vocabulário precisam ser >= 2")
        self.context = cfg["context"]
        self.token_embedding = nn.Embedding(cfg["vocab_size"], d)
        self.position_embedding = nn.Embedding(cfg["context"], d)
        self.blocks = nn.ModuleList([
            TransformerBlock(d, cfg["heads"], cfg["ffn_size"],
                             cfg["dropout"], cfg["norm_eps"])
            for _ in range(cfg["layers"])])
        self.final_norm = nn.LayerNorm(d, eps=cfg["norm_eps"])
        self.lm_head = nn.Linear(d, cfg["vocab_size"], bias=False)
        if cfg["tie_embeddings"]:
            self.lm_head.weight = self.token_embedding.weight
        self.config = cfg

    def forward(self, tokens):
        if tokens.ndim != 2:
            raise ValueError("tokens deve ter formato [lote, sequência]")
        _, length = tokens.shape
        if length < 1 or length > self.context:
            raise ValueError(f"sequência deve ter entre 1 e {self.context} tokens")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def build_default_model():
    """Constrói o modelo completo; requer ambiente de GPU/memória compatível."""
    return GHET35()
