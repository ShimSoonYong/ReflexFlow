"""AdaLN-Zero DiT-1D transformer building block using scaled dot-product attention."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FastAdaLNZeroFlowBlock(nn.Module):
    """AdaLN-Zero DiT-1D block combining self-attention, conditioning cross-attention, and FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model)
        self.sa_out = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm_cond = nn.LayerNorm(d_model, eps=1e-6)
        self.ca_q = nn.Linear(d_model, d_model)
        self.ca_kv = nn.Linear(d_model, 2 * d_model)
        self.ca_out = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        lc = cond.shape[1]
        nh, hd = self.n_heads, self.head_dim
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = self.ada_mod(t_emb).unsqueeze(1).chunk(9, dim=-1)

        h = self.norm1(x) * (1.0 + sc1) + sh1
        q, k, v = self.sa_qkv(h).reshape(b, seq_len, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
        sa = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + g1 * self.sa_out(sa.transpose(1, 2).reshape(b, seq_len, d))

        h = self.norm2(x) * (1.0 + sc2) + sh2
        c = self.norm_cond(cond)
        q = self.ca_q(h).reshape(b, seq_len, nh, hd).transpose(1, 2)
        k, v = self.ca_kv(c).reshape(b, lc, 2, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
        ca = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + g2 * self.ca_out(ca.transpose(1, 2).reshape(b, seq_len, d))

        h = self.norm3(x) * (1.0 + sc3) + sh3
        return x + g3 * self.ffn(h)
