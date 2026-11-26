import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    max_seq_length: int = 512
    d_model: int = 768
    num_layers: int = 24
    num_heads: int = 12
    d_ff: int = 2048
    dropout: float = 0.0

    def __post_init__(self):
        assert self.d_model % self.num_heads == 0, "d_model debe ser divisible por num_heads"
        self.head_dim = self.d_model // self.num_heads


class MultiHeadAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.dropout_p = config.dropout
        self.W_qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        b, t, c = x.size()
        q, k, v = self.W_qkv(x).split(c, dim=2)
        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.W_o(out))


class SwiGLUFFN(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.up_proj = nn.Linear(config.d_model, config.d_ff * 2, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate, value = self.up_proj(x).chunk(2, dim=-1)
        return self.down_proj(self.dropout(F.silu(gate) * value))


class Transformer(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.attention_layer = MultiHeadAttention(config)
        self.ffn = SwiGLUFFN(config)
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

    def forward(self, x):
        x = x + self.attention_layer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class GPT2(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.transformers = nn.Sequential(*[Transformer(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.linear = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("W_o.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.num_layers))
        self.linear.weight = self.token_embed.weight

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        _, t = x.size()
        assert t <= self.config.max_seq_length, "Secuencia más larga que max_seq_length"
        pos = torch.arange(0, t, device=x.device).unsqueeze(0)
        x = self.dropout(self.token_embed(x) + self.pos_embed(pos))
        x = self.transformers(x)
        return self.linear(self.final_norm(x))