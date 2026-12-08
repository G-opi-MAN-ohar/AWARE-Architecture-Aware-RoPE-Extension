"""
Base abstract class for all RoPE variants.
All variants expose the same forward(x, position_ids) -> (cos, sin) interface
so they can be swapped into a Llama-family model via a single monkey-patch.
"""
from __future__ import annotations
from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class RoPEVariant(nn.Module, ABC):
    """
    Abstract base. Subclasses must implement `_compute_inv_freq(seq_len)`
    returning inverse frequencies of shape [head_dim/2] OR
    [batch, seq_len, head_dim/2] for per-example variants.

    They may also override `forward` for non-standard rotation schemes
    (e.g. YaRN attention-temperature scaling).
    """

    def __init__(self, head_dim: int, max_train_len: int, base: float = 10000.0,
                 device: str = "cpu", dtype: torch.dtype = torch.float32):
        super().__init__()
        self.head_dim = head_dim
        self.max_train_len = max_train_len
        self.base = base
        self._device = device
        self._dtype = dtype
        # Default inverse frequencies (standard RoPE schedule)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Attention temperature multiplier (used by YaRN; default = 1.0)
        self.attention_scaling = 1.0

    @abstractmethod
    def _compute_inv_freq(self, seq_len: int, device, dtype) -> torch.Tensor:
        """Return inverse frequencies, shape [head_dim/2]."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        """
        x: [batch, num_heads, seq_len, head_dim] (used for dtype/device)
        position_ids: [batch, seq_len]
        Returns (cos, sin) each [batch, seq_len, head_dim]
        """
        batch_size, seq_len = position_ids.shape
        inv_freq = self._compute_inv_freq(seq_len, x.device, x.dtype)

        # inv_freq: [head_dim/2] -> broadcast outer product with positions
        inv_freq_expanded = inv_freq[None, :, None].float().expand(batch_size, -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        # [batch, head_dim/2, seq_len] -> [batch, seq_len, head_dim/2]
        with torch.autocast(device_type=x.device.type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)  # [batch, seq_len, head_dim]
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(x.dtype), sin.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims: [-x2, x1] along last dim."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor,
                          cos: torch.Tensor, sin: torch.Tensor,
                          unsqueeze_dim: int = 1):
    """
    q, k: [batch, num_heads, seq_len, head_dim]
    cos, sin: [batch, seq_len, head_dim] -> unsqueeze head dim
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot
