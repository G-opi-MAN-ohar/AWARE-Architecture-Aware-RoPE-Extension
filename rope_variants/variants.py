"""
The five RoPE variants compared in the bake-off:
  1. BaseRoPE                 — reference (no extension)
  2. PositionInterpolation    — static linear scaling (Chen et al., 2023)
  3. NTKAwareRoPE             — base-frequency rescaling (bloc97, 2023)
  4. PEPERoPE / DynamicNTK    — per-batch dynamic NTK scaling
  5. YaRNRoPE                 — per-dimension ramp + attention temperature (Peng et al., 2023)
"""
from __future__ import annotations
import math
import torch

from .base import RoPEVariant
from .aware_yarn import AwareYaRN, build_aware_yarn, detect_profile


# ---------------------------------------------------------------------------
# 1. Base RoPE (no extension) — control
# ---------------------------------------------------------------------------
class BaseRoPE(RoPEVariant):
    name = "base"

    def _compute_inv_freq(self, seq_len, device, dtype):
        return self.inv_freq.to(device)


# ---------------------------------------------------------------------------
# 2. Position Interpolation — static linear scaling
# ---------------------------------------------------------------------------
class PositionInterpolation(RoPEVariant):
    name = "pi"

    def __init__(self, head_dim, max_train_len, base=10000.0,
                 scaling_factor: float = 4.0, **kw):
        super().__init__(head_dim, max_train_len, base, **kw)
        self.scaling_factor = scaling_factor

    def _compute_inv_freq(self, seq_len, device, dtype):
        # PI = divide positions by s; equivalent to dividing inv_freq by s
        return (self.inv_freq / self.scaling_factor).to(device)


# ---------------------------------------------------------------------------
# 3. NTK-aware scaling — rescales the base frequency
# ---------------------------------------------------------------------------
class NTKAwareRoPE(RoPEVariant):
    name = "ntk"

    def __init__(self, head_dim, max_train_len, base=10000.0,
                 scaling_factor: float = 4.0, **kw):
        super().__init__(head_dim, max_train_len, base, **kw)
        self.scaling_factor = scaling_factor
        # NTK-aware: b' = b * s^(d/(d-2))
        d = head_dim
        new_base = base * (scaling_factor ** (d / (d - 2)))
        inv_freq = 1.0 / (
            new_base ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
        )
        self.register_buffer("inv_freq_ntk", inv_freq, persistent=False)

    def _compute_inv_freq(self, seq_len, device, dtype):
        return self.inv_freq_ntk.to(device)


# ---------------------------------------------------------------------------
# 4. PEPE — Per-Example Position Extension (Dynamic NTK)
# ---------------------------------------------------------------------------
class PEPERoPE(RoPEVariant):
    """
    Dynamic per-batch NTK scaling.
    s_e = max(1, L_actual / L_train)
    Base frequency rescaled with s_e each forward pass.
    Below L_train, s_e = 1 -> collapses to BaseRoPE exactly.
    """
    name = "pepe"

    def __init__(self, head_dim, max_train_len, base=10000.0, **kw):
        super().__init__(head_dim, max_train_len, base, **kw)

    def _compute_inv_freq(self, seq_len, device, dtype):
        d = self.head_dim
        s_e = max(1.0, seq_len / self.max_train_len)
        # NTK-flavoured dynamic rescale of base
        new_base = self.base * (s_e ** (d / (d - 2)))
        inv_freq = 1.0 / (
            new_base ** (torch.arange(0, d, 2, dtype=torch.float32, device=device) / d)
        )
        return inv_freq


# ---------------------------------------------------------------------------
# 5. YaRN — per-dimension ramp + attention temperature
# ---------------------------------------------------------------------------
class YaRNRoPE(RoPEVariant):
    """
    YaRN (Peng et al., 2023). Combines:
      * NTK-by-parts: low-freq dims interpolated, high-freq dims unchanged,
        middle dims blended with a smooth ramp.
      * Attention temperature: cos/sin scaled by a factor t to compensate
        for extended-context attention entropy drift.
    """
    name = "yarn"

    def __init__(self, head_dim, max_train_len, base=10000.0,
                 scaling_factor: float = 4.0,
                 beta_fast: float = 32.0, beta_slow: float = 1.0,
                 **kw):
        super().__init__(head_dim, max_train_len, base, **kw)
        self.scaling_factor = scaling_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow

        d = head_dim
        s = scaling_factor
        pos = torch.arange(0, d, 2, dtype=torch.float32)
        inv_freq_base = 1.0 / (base ** (pos / d))                    # standard
        inv_freq_interp = inv_freq_base / s                           # PI-style

        # Wavelength per dim: lambda_i = 2*pi / inv_freq_i
        wavelen = 2 * math.pi / inv_freq_base
        # NTK-by-parts ramp. Dims whose wavelength is much smaller than
        # L_train stay untouched; dims with wavelength >> L_train get PI-scaled.
        low = self._find_correction_dim(beta_slow, d, base, max_train_len)
        high = self._find_correction_dim(beta_fast, d, base, max_train_len)
        low = max(math.floor(low), 0)
        high = min(math.ceil(high), d // 2 - 1)
        if low == high:
            high += 0.001
        # Build the ramp
        dim_idx = torch.arange(d // 2, dtype=torch.float32)
        ramp = (dim_idx - low) / (high - low)
        ramp = torch.clamp(ramp, 0.0, 1.0)
        # gamma = 1 -> keep original (high freq), gamma = 0 -> use interpolated
        gamma = 1 - ramp
        inv_freq_yarn = inv_freq_interp * (1 - gamma) + inv_freq_base * gamma
        self.register_buffer("inv_freq_yarn", inv_freq_yarn, persistent=False)

        # Attention temperature (Peng et al., 2023, Eq. 22)
        self.attention_scaling = 0.1 * math.log(s) + 1.0

    @staticmethod
    def _find_correction_dim(num_rotations, dim, base, max_pos):
        """Dim index at which wavelength = max_pos / num_rotations."""
        return (dim * math.log(max_pos / (num_rotations * 2 * math.pi))
                / (2 * math.log(base)))

    def _compute_inv_freq(self, seq_len, device, dtype):
        return self.inv_freq_yarn.to(device)


# ---------------------------------------------------------------------------
# Registry — single point of truth for method selection
# ---------------------------------------------------------------------------
VARIANT_REGISTRY = {
    "base": BaseRoPE,
    "pi":   PositionInterpolation,
    "ntk":  NTKAwareRoPE,
    "pepe": PEPERoPE,
    "yarn": YaRNRoPE,    "aware": build_aware_yarn,

}


def build_variant(name: str, head_dim: int, max_train_len: int,
                  base: float = 10000.0, scaling_factor: float = 4.0,
                  **kw) -> RoPEVariant:
    """Factory. `name` must be in VARIANT_REGISTRY."""
    name = name.lower()
    if name not in VARIANT_REGISTRY:
        raise ValueError(f"Unknown variant '{name}'. "
                         f"Choose from {list(VARIANT_REGISTRY)}")
    cls = VARIANT_REGISTRY[name]
    # Only PI/NTK/YaRN take scaling_factor explicitly
    if cls in (PositionInterpolation, NTKAwareRoPE, YaRNRoPE) or name == "aware":
        return cls(head_dim, max_train_len, base, scaling_factor=scaling_factor, **kw)
    return cls(head_dim, max_train_len, base, **kw)
