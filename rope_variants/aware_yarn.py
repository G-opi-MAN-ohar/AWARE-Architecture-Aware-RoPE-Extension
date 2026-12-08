"""
AWARE: Architecture-Aware YaRN.

Extends Dynamic YaRN with five architecture-aware modifications:
  (1) Dynamic s = max(1, L_input / L_train) — no-regret property (from PEPE / YaRN §3.2)
  (2) Window-aware ramp — uses effective_L = min(W, L_train) for ramp thresholds
  (3) Compositional scaling — composes with trained-in rope_scaling (Llama-3, Qwen-2.5-long)
  (4) GQA-aware attention temperature — adjusts YaRN's 1/t for Q/KV head ratio
  (5) Decoupled-RoPE awareness — applies only to RoPE-encoded head dims (MLA / DeepSeek-V2/V3)

Drop-in replacement for the YaRN variant in `rope_variants/variants.py`.

Usage:
    from rope_variants.aware_yarn import AwareYaRN, detect_profile

    profile = detect_profile(model.config)
    rope = AwareYaRN(profile, target_context=32768)

    # In your model-patching path, same interface as other RoPEVariant subclasses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch

from .base import RoPEVariant, rotate_half  # your existing base class and helper


# ---------------------------------------------------------------------------
# Architecture detection
# ---------------------------------------------------------------------------

@dataclass
class ArchitectureProfile:
    """Properties of the base model that affect how RoPE extension should be applied.

    Attributes:
        L_train: Native training context length (positions the model saw during pretraining).
        base: RoPE base constant (typically 10000).
        head_dim: Full head dimension (per attention head).
        rope_dim: Dimensions that receive RoPE rotation. Equals head_dim for standard
                  transformers; equals qk_rope_head_dim for MLA (DeepSeek-V2/V3).
        window_size: Sliding-window attention size. None means full attention.
        meta_factor: Trained-in rope_scaling.factor. 1.0 if no trained-in scaling.
        meta_scaling_type: The trained-in scaling family ("llama3", "yarn", "linear", or None).
        n_q_heads: Number of query heads.
        n_kv_heads: Number of key/value heads (equals n_q_heads if no GQA).
        model_type: HuggingFace model_type string, for logging / diagnostics.
    """
    L_train: int
    base: float
    head_dim: int
    rope_dim: int
    window_size: Optional[int]
    meta_factor: float
    meta_scaling_type: Optional[str]
    n_q_heads: int
    n_kv_heads: int
    model_type: str = "unknown"

    @property
    def has_sliding_window(self) -> bool:
        return self.window_size is not None

    @property
    def has_trained_scaling(self) -> bool:
        return self.meta_factor != 1.0

    @property
    def has_gqa(self) -> bool:
        return self.n_kv_heads < self.n_q_heads

    @property
    def has_decoupled_rope(self) -> bool:
        return self.rope_dim < self.head_dim

    @property
    def gqa_ratio(self) -> float:
        return self.n_q_heads / self.n_kv_heads

    def summary(self) -> str:
        return (
            f"ArchitectureProfile(model_type={self.model_type}, "
            f"L_train={self.L_train}, base={self.base}, "
            f"head_dim={self.head_dim}, rope_dim={self.rope_dim}, "
            f"window_size={self.window_size}, "
            f"meta_factor={self.meta_factor} ({self.meta_scaling_type}), "
            f"n_q_heads={self.n_q_heads}, n_kv_heads={self.n_kv_heads})"
        )


def detect_profile(model_config) -> ArchitectureProfile:
    """Inspect a HuggingFace model config and build an ArchitectureProfile.

    Handles the common families: llama, mistral, qwen2/qwen2.5, gemma/gemma2,
    deepseek_v2/deepseek_v3. Extend `_HEAD_DIM_KEYS` and the special-case blocks
    below to add others.
    """
    cfg = model_config
    model_type = getattr(cfg, "model_type", "unknown")

    # ---- Training context length ------------------------------------------
    L_train = getattr(cfg, "max_position_embeddings", 2048)

    # ---- RoPE base --------------------------------------------------------
    base = float(getattr(cfg, "rope_theta", 10000.0))

    # ---- Head dimension ---------------------------------------------------
    hidden_size = getattr(cfg, "hidden_size")
    n_q_heads = getattr(cfg, "num_attention_heads", 32)
    head_dim = getattr(cfg, "head_dim", hidden_size // n_q_heads)

    # ---- RoPE dim (full head_dim unless MLA / decoupled RoPE) -------------
    rope_dim = head_dim
    if model_type in ("deepseek_v2", "deepseek_v3"):
        # MLA uses qk_rope_head_dim as the RoPE-encoded part
        rope_dim = getattr(cfg, "qk_rope_head_dim", 64)
        head_dim = getattr(cfg, "qk_rope_head_dim", 64) + getattr(cfg, "qk_nope_head_dim", 128)

    # ---- GQA --------------------------------------------------------------
    n_kv_heads = getattr(cfg, "num_key_value_heads", n_q_heads)

    # ---- Sliding window ---------------------------------------------------
    # Mistral-v0.1 uses sliding_window=4096; Mistral-v0.2+ sets it to None.
    # Qwen-2 configs also carry sliding_window for some variants.
    window_size = getattr(cfg, "sliding_window", None)
    use_sliding = getattr(cfg, "use_sliding_window", True)
    if not use_sliding:
        window_size = None

    # ---- Trained-in rope_scaling ------------------------------------------
    # Llama-3+: rope_scaling = {"rope_type": "llama3", "factor": 32, ...}
    # Qwen-2.5-long: rope_scaling = {"type": "yarn", "factor": 4, ...}
    # Linear PI variants: rope_scaling = {"type": "linear", "factor": X}
    rope_scaling = getattr(cfg, "rope_scaling", None)
    meta_factor = 1.0
    meta_scaling_type = None
    if rope_scaling is not None:
        meta_scaling_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
        meta_factor = float(rope_scaling.get("factor", 1.0))

    return ArchitectureProfile(
        L_train=L_train,
        base=base,
        head_dim=head_dim,
        rope_dim=rope_dim,
        window_size=window_size,
        meta_factor=meta_factor,
        meta_scaling_type=meta_scaling_type,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        model_type=model_type,
    )


# ---------------------------------------------------------------------------
# AWARE — Architecture-Aware YaRN
# ---------------------------------------------------------------------------

class AwareYaRN(RoPEVariant):
    """Architecture-Aware YaRN.

    Base method: Dynamic YaRN (YaRN ramp + attention temperature + dynamic s).

    Modifications on top:
      (1) Window-aware effective training length:   effective_L = min(W, L_train)
      (2) Compositional target scaling:              s_target /= meta_factor
      (3) GQA-aware attention temperature:           coef ← coef · sqrt(gqa_ratio)
      (4) Decoupled-RoPE awareness:                  inv_freq sized to profile.rope_dim
      (5) Dynamic s per input:                       s_e = max(1, L_input / effective_L)

    Args:
        profile: Architecture profile from detect_profile().
        target_context: Desired maximum context length (e.g., 32768).
        alpha: YaRN ramp low-threshold (default 1.0, from the paper).
        beta:  YaRN ramp high-threshold (default 32.0, from the paper).
        temperature_coef: Base coefficient of YaRN's 1/t = coef·ln(s) + 1 (default 0.1).
    """

    def __init__(
        self,
        profile: ArchitectureProfile,
        target_context: int,
        alpha: float = 1.0,
        beta: float = 32.0,
        temperature_coef: float = 0.1,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__(head_dim=profile.head_dim, max_train_len=profile.L_train)
        self.profile = profile
        self.target_context = int(target_context)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature_coef = float(temperature_coef)
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        # ---- Compositional target scaling -------------------------------
        #   s_user is what the user wants: target_context / L_train
        #   But if Meta already provides meta_factor via trained-in scaling,
        #   our extension only needs to supply the REMAINING factor.
        s_user = self.target_context / self.profile.L_train
        self.s_target = max(1.0, s_user / self.profile.meta_factor)

        # ---- Window-aware effective training length ---------------------
        if self.profile.has_sliding_window:
            self.effective_L = min(self.profile.window_size, self.profile.L_train)
        else:
            self.effective_L = self.profile.L_train

        # ---- Precompute base inverse frequencies (per RoPE dim-pair) ----
        # inv_freq_i = 1 / base^(2i / rope_dim)   for i = 0, 2, 4, ..., rope_dim-2
        i = torch.arange(
            0, self.profile.rope_dim, 2,
            device=self.device, dtype=torch.float32,
        )
        self.register_buffer(
            "inv_freq_base",
            1.0 / (self.profile.base ** (i / self.profile.rope_dim)),
            persistent=False,
        )

        # ---- Precompute per-dim YaRN ramp weight gamma_i ----------------
        #   wavelengths   λ_i = 2π / inv_freq_i
        #   rotations     r_i = effective_L / λ_i
        #   gamma(r_i)  ∈ [0, 1]:  0 = full interpolation, 1 = preserve
        wavelengths = 2.0 * math.pi / self.inv_freq_base
        rotations = self.effective_L / wavelengths
        gamma = torch.clamp(
            (rotations - self.alpha) / (self.beta - self.alpha),
            min=0.0, max=1.0,
        )
        self.register_buffer("gamma", gamma, persistent=False)

    # -----------------------------------------------------------------------
    # Core math
    # -----------------------------------------------------------------------

    def _dynamic_s(self, seq_len: int) -> float:
        """Dynamic scaling factor for the current input length.

        Returns 1.0 when seq_len ≤ effective_L (no-regret property),
        else grows linearly with the input length relative to effective_L,
        capped at self.s_target.
        """
        if seq_len <= self.effective_L:
            return 1.0
        return min(float(seq_len) / float(self.effective_L), self.s_target)

    def _compute_inv_freq(self, s_e: float) -> torch.Tensor:
        """YaRN-ramp inverse frequencies at the current dynamic s.

        new_inv_freq_i = (1 - γ_i) · inv_freq_i / s_e  +  γ_i · inv_freq_i
        """
        if s_e <= 1.0:
            # No-regret path: identical to base inv_freq
            return self.inv_freq_base
        interp = self.inv_freq_base / s_e
        return (1.0 - self.gamma) * interp + self.gamma * self.inv_freq_base

    def _attention_scale(self, s_e: float) -> float:
        """GQA-aware attention magnitude correction.

        Standard YaRN:      1/t = coef · ln(s) + 1
        AWARE (GQA-aware):  1/t = coef · ln(s) · sqrt(gqa_ratio) + 1

        The factor √(gqa_ratio) accounts for the reduced KV diversity under GQA
        (multiple Q heads share each KV head, so attention becomes slightly
        "sharper per KV" and needs a mild magnitude correction).

        Returns the scale factor applied to Q (and K): √(1/t).
        """
        if s_e <= 1.0:
            return 1.0
        gqa_ratio = self.profile.gqa_ratio
        inv_t = self.temperature_coef * math.log(s_e) * math.sqrt(gqa_ratio) + 1.0
        return math.sqrt(inv_t)

    # -----------------------------------------------------------------------
    # Forward pass — matches the RoPEVariant interface
    # -----------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute RoPE (cos, sin) for the given positions.

        Args:
            x: Dummy tensor (used for device/dtype inference, as in HF's RoPE).
               Shape: (batch, n_heads, seq_len, head_dim) or similar.
            position_ids: Long tensor of positions, shape (batch, seq_len).

        Returns:
            (cos, sin) each with shape (batch, seq_len, rope_dim), on x.device.
        """
        seq_len = int(position_ids.shape[-1])
        s_e = self._dynamic_s(seq_len)
        inv_freq = self._compute_inv_freq(s_e).to(x.device)

        # Standard RoPE expansion: (position × frequency) per dim-pair
        # position_ids:  (B, S)
        # inv_freq:      (rope_dim/2,)
        # freqs:         (B, S, rope_dim/2)
        freqs = position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)

        # Each dim-pair's angle is applied to a pair of coordinates;
        # emb duplicates freqs so that (cos, sin) span the full rope_dim.
        emb = torch.cat((freqs, freqs), dim=-1)  # (B, S, rope_dim)

        # Attention temperature: apply by scaling cos and sin (equivalent to
        # scaling Q and K by sqrt(1/t), because RoPE is linear).
        attn_scale = self._attention_scale(s_e)
        cos = emb.cos() * attn_scale
        sin = emb.sin() * attn_scale

        return cos.to(x.dtype), sin.to(x.dtype)

    # -----------------------------------------------------------------------
    # Optional: explicit attention_scaling accessor for frameworks that want it
    # separate from cos/sin (e.g., newer HuggingFace Llama implementations).
    # -----------------------------------------------------------------------

    def attention_scaling(self, seq_len: int) -> float:
        """Return just the YaRN attention magnitude correction, for callers that
        prefer to apply it outside the RoPE module (e.g., HF's newer models)."""
        s_e = self._dynamic_s(seq_len)
        return self._attention_scale(s_e)


# ---------------------------------------------------------------------------
# Registry hook — add this to your rope_variants/variants.py VARIANT_REGISTRY
# ---------------------------------------------------------------------------

def build_aware_yarn(
    head_dim: int,
    max_train_len: int,
    base: float = 10000.0,
    scaling_factor: float = 4.0,
    model=None,
    **kwargs,
) -> AwareYaRN:
    """Factory compatible with build_variant's signature.

    If `model` is passed, detects the full architecture profile.
    Otherwise falls back to a minimal vanilla-transformer profile
    (behaves like Dynamic YaRN).
    """
    if model is not None:
        profile = detect_profile(model.config)
        print(f"[AWARE] detected profile: {profile.summary()}")
    else:
        profile = ArchitectureProfile(
            L_train=max_train_len,
            base=base,
            head_dim=head_dim,
            rope_dim=head_dim,
            window_size=None,
            meta_factor=1.0,
            meta_scaling_type=None,
            n_q_heads=1,
            n_kv_heads=1,
            model_type="unknown",
        )
        print(f"[AWARE] minimal profile (no model): {profile.summary()}")
    target_context = int(scaling_factor * max_train_len)
    return AwareYaRN(profile, target_context=target_context)


# ---------------------------------------------------------------------------
# Standalone test — run this file directly to sanity-check the math
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("AWARE sanity tests")
    print("=" * 70)

    # Simulate three model profiles
    profiles = {
        "TinyLlama-1.1B (vanilla)": ArchitectureProfile(
            L_train=2048, base=10000, head_dim=64, rope_dim=64,
            window_size=None, meta_factor=1.0, meta_scaling_type=None,
            n_q_heads=32, n_kv_heads=32, model_type="llama",
        ),
        "Mistral-7B-v0.1 (sliding window)": ArchitectureProfile(
            L_train=8192, base=10000, head_dim=128, rope_dim=128,
            window_size=4096, meta_factor=1.0, meta_scaling_type=None,
            n_q_heads=32, n_kv_heads=8, model_type="mistral",
        ),
        "Llama-3.2-3B (trained-in scaling)": ArchitectureProfile(
            L_train=8192, base=500000, head_dim=128, rope_dim=128,
            window_size=None, meta_factor=32.0, meta_scaling_type="llama3",
            n_q_heads=24, n_kv_heads=8, model_type="llama",
        ),
        "DeepSeek-V2-Lite (MLA)": ArchitectureProfile(
            L_train=4096, base=10000, head_dim=192, rope_dim=64,
            window_size=None, meta_factor=1.0, meta_scaling_type=None,
            n_q_heads=16, n_kv_heads=16, model_type="deepseek_v2",
        ),
    }

    for name, profile in profiles.items():
        print(f"\n{name}")
        print("-" * 70)
        print(profile.summary())
        rope = AwareYaRN(profile, target_context=32768)
        print(f"  s_target (compositional)   = {rope.s_target:.3f}")
        print(f"  effective_L (window-aware) = {rope.effective_L}")

        for L in (1024, profile.L_train, profile.L_train * 2, 32768):
            s_e = rope._dynamic_s(L)
            atn = rope._attention_scale(s_e)
            inv_freq = rope._compute_inv_freq(s_e)
            print(
                f"  L_input={L:>5}  →  s_e={s_e:.2f}  "
                f"attn_scale={atn:.3f}  "
                f"inv_freq[0]={inv_freq[0].item():.5f}  "
                f"inv_freq[-1]={inv_freq[-1].item():.5e}"
            )

        # No-regret check — at L ≤ effective_L, inv_freq should equal base
        inv_freq_short = rope._compute_inv_freq(rope._dynamic_s(rope.effective_L))
        assert torch.allclose(inv_freq_short, rope.inv_freq_base), (
            "No-regret violated at effective_L"
        )
        print("  ✓ no-regret property holds at effective_L")
