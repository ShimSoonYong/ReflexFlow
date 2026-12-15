"""AdaLN-Zero DiT-1D transformer and time-embedding building blocks."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionChunkModule(nn.Module):
    """Shared base module managing min-max state/action normalization buffers for chunk policies."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        state_min: list[float] | None = None,
        state_max: list[float] | None = None,
        action_min: list[float] | None = None,
        action_max: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("state_min", torch.tensor(state_min or [0.0] * state_dim, dtype=torch.float32))
        self.register_buffer("state_max", torch.tensor(state_max or [1.0] * state_dim, dtype=torch.float32))
        self.register_buffer("action_min", torch.tensor(action_min or [-1.0] * action_dim, dtype=torch.float32))
        self.register_buffer("action_max", torch.tensor(action_max or [1.0] * action_dim, dtype=torch.float32))

    def set_bounds(
        self,
        state_min: torch.Tensor,
        state_max: torch.Tensor,
        action_min: torch.Tensor,
        action_max: torch.Tensor,
        cfg: Any | None = None,
    ) -> None:
        for attr, val, key in [
            ("state_min", state_min, "state_min"),
            ("state_max", state_max, "state_max"),
            ("action_min", action_min, "action_min"),
            ("action_max", action_max, "action_max"),
        ]:
            buf = getattr(self, attr)
            buf.copy_(val.to(buf.device, dtype=torch.float32))
            if cfg is not None and hasattr(cfg, key):
                setattr(cfg, key, [float(x) for x in val.cpu().tolist()])

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        denom = (self.state_max - self.state_min).clamp(min=1e-6)
        return 2.0 * (state - self.state_min) / denom - 1.0

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return 2.0 * (action - self.action_min) / denom - 1.0

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return (action_norm.clamp(-1.05, 1.05) + 1.0) * 0.5 * denom + self.action_min


class SinusoidalTimeEmbed(nn.Module):
    """Sinusoidal timestep embedding followed by a two-layer SiLU MLP."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(1, half - 1)
        )
        args = (t[:, None] * 1000.0) * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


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
