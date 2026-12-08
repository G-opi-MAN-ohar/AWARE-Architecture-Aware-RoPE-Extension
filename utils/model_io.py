"""
Model loading, saving, and RoPE patching utilities.

Supports both older HF Llama (per-layer rotary_emb) and newer HF Llama
(single model-level rotary_emb). Also handles TinyLlama & Llama-2.
"""
from __future__ import annotations
import os
import json
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rope_variants import build_variant, RoPEVariant


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------
def load_model(model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
               dtype: torch.dtype = torch.float16,
               device: str = "cuda",
               cache_dir: Optional[str] = None,
               attn_impl: str = "eager"):
    """Load an HF causal LM + tokenizer.

    attn_impl:
      * "eager"  — required for attention profiling (output_attentions=True).
                   O(L^2) memory for the softmax matrix; caps ~8K on A100 40GB.
      * "sdpa"   — Flash-attention backed, O(L) memory; scales to 32K+
                   on A100. Cannot return attention weights, so attention
                   profiling will be unavailable.
      * "flash_attention_2" — explicit FA2, requires flash-attn package.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        cache_dir=cache_dir,
        attn_implementation=attn_impl,
    )
    model = model.to(device)
    model.eval()
    print(f"[load_model] loaded {model_name} with attn_implementation={attn_impl!r}")
    return model, tokenizer


def save_model(model, tokenizer, out_dir: str):
    """Save model weights + tokenizer to disk (local or mounted Drive)."""
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[save_model] saved to {out_dir}")


# ---------------------------------------------------------------------------
# RoPE patching
# ---------------------------------------------------------------------------
def _get_model_config(model):
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    L_train = cfg.max_position_embeddings
    base = getattr(cfg, "rope_theta", 10000.0)
    return head_dim, L_train, base


def patch_rope(model, variant_name: str, scaling_factor: float = 4.0,
               device: str = "cuda", dtype: torch.dtype = torch.float16,
               override_L_train: Optional[int] = None) -> RoPEVariant:
    """
    Replace all rotary embedding modules in `model` with the chosen variant.

    override_L_train: if given, use this as L_train instead of the model's
    native max_position_embeddings. Useful for stress-testing extension
    methods on long-context models (e.g. Llama-3.2 whose native 128K
    makes "extension past L_train" meaningless) by pretending L_train is
    much shorter.
    """
    head_dim, L_train, base = _get_model_config(model)
    if override_L_train is not None:
        print(f"[patch_rope] overriding L_train: {L_train} -> {override_L_train}")
        L_train = override_L_train
    extra_kwargs = {"model": model} if variant_name == "aware" else {}
    variant = build_variant(variant_name, head_dim, L_train, base=base,
                            scaling_factor=scaling_factor, **extra_kwargs)
    variant = variant.to(device=device, dtype=dtype)

    patched = 0
    # Newer HF layout
    if hasattr(model.model, "rotary_emb") and model.model.rotary_emb is not None:
        model.model.rotary_emb = variant
        patched += 1

    # Older HF layout — also patch per layer for safety
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "rotary_emb") and layer.self_attn.rotary_emb is not None:
            layer.self_attn.rotary_emb = variant
            patched += 1

    print(f"[patch_rope] installed {variant_name!r} "
          f"(s={scaling_factor}, patched={patched} module(s))")
    return variant


# ---------------------------------------------------------------------------
# Drive mounting (Colab)
# ---------------------------------------------------------------------------
def mount_drive(mount_point: str = "/content/drive",
                base_subdir: str = "MyDrive/rope_bakeoff") -> str:
    """Mount Google Drive in Colab and return the base results dir."""
    try:
        from google.colab import drive  # type: ignore
        drive.mount(mount_point, force_remount=False)
        base = os.path.join(mount_point, base_subdir)
        os.makedirs(base, exist_ok=True)
        print(f"[mount_drive] Drive mounted. Results dir: {base}")
        return base
    except Exception as e:
        # Local fallback
        fallback = os.path.abspath("./rope_bakeoff_results")
        os.makedirs(fallback, exist_ok=True)
        print(f"[mount_drive] Not in Colab ({e}). Falling back to {fallback}")
        return fallback


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"[save_json] wrote {path}")


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)
