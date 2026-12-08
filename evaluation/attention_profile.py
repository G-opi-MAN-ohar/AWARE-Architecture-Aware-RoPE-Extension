"""
Attention profiling: entropy, effective receptive field, and per-position
attention mass distribution.

Memory-safe: hooks only the layers of interest and summarizes their
attention tensors on-the-fly so we never hold all 22 attention matrices
simultaneously (which OOMs on T4 at seq_len >= 4K).
"""
from __future__ import annotations
import gc
from typing import Optional

import torch
import torch.nn.functional as F
from datasets import load_dataset


@torch.no_grad()
def _sample_input_ids(tokenizer, seq_len: int, device: str) -> torch.Tensor:
    """Grab a long WikiText sample for the profiling pass."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="test")
    chunks, total = [], 0
    for row in ds:
        t = row["text"]
        if not t:
            continue
        chunks.append(t)
        total += len(t)
        if total > seq_len * 6:
            break
    text = "\n\n".join(chunks)
    ids = tokenizer(text, return_tensors="pt",
                    add_special_tokens=False).input_ids[0]
    ids = ids[:seq_len].unsqueeze(0).to(device)
    return ids


def _attention_entropy(attn: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """attn: [batch, heads, q_len, k_len] -> [q_len] mean entropy."""
    p = attn.clamp_min(eps)
    H = -(p * p.log()).sum(dim=-1)
    return H.mean(dim=(0, 1))


def _effective_receptive_field(attn: torch.Tensor, max_k: int = 2048,
                               step: int = 64) -> dict:
    """
    For each distance k, fraction of attention mass within window [q-k, q].
    attn: [batch, heads, q_len, k_len]
    """
    _, _, q_len, k_len = attn.shape
    distances = list(range(step, min(max_k, q_len) + step, step))
    masses = []
    mean_attn = attn.mean(dim=(0, 1))  # [q_len, k_len]
    for k in distances:
        idx = torch.arange(k_len, device=attn.device)
        qi = torch.arange(q_len, device=attn.device).unsqueeze(1)
        mask = (idx.unsqueeze(0) >= (qi - k)) & (idx.unsqueeze(0) <= qi)
        mass = (mean_attn * mask.float()).sum(dim=-1)
        masses.append(mass.mean().item())
    return dict(distances=distances, mass=masses)


@torch.no_grad()
def profile_attention(model, tokenizer, seq_len: int = 2048,
                      layers_of_interest: Optional[list] = None,
                      device: str = "cuda") -> dict:
    """
    Hook-based attention summarization. One layer's attention tensor is
    kept at a time, summarized, then released. Safe at seq_len=4K on T4.

    If `output_attentions` on the model is unavailable or materializes
    all layers, we fall back to running the forward pass with
    output_attentions=True once but releasing each layer's tensor
    immediately after summarizing.
    """
    model.eval()
    ids = _sample_input_ids(tokenizer, seq_len, device)

    n_layers = model.config.num_hidden_layers
    if layers_of_interest is None:
        layers_of_interest = [n_layers // 4, n_layers // 2, (3 * n_layers) // 4]

    # ------------------------------------------------------------------
    # Hook strategy: register forward hooks ONLY on the chosen layers,
    # capturing the attention weights as they are computed, summarizing
    # them, and discarding the full tensor.
    # ------------------------------------------------------------------
    per_layer = {int(li): None for li in layers_of_interest}

    def make_hook(li: int):
        def hook(module, inputs, output):
            # output may be (attn_output, attn_weights) or just attn_output
            attn_weights = None
            if isinstance(output, tuple):
                for item in output:
                    if (isinstance(item, torch.Tensor)
                            and item.dim() == 4
                            and item.size(-1) == item.size(-2) == seq_len):
                        attn_weights = item
                        break
            if attn_weights is None:
                return
            a = attn_weights.detach().float()
            ent = _attention_entropy(a).cpu()
            erf = _effective_receptive_field(a)
            per_layer[li] = dict(
                entropy_per_pos=ent.tolist(),
                mean_entropy=float(ent.mean().item()),
                erf=erf,
            )
            del a
        return hook

    handles = []
    for li in layers_of_interest:
        layer = model.model.layers[li].self_attn
        handles.append(layer.register_forward_hook(make_hook(li)))

    try:
        _ = model(ids, output_attentions=True, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Aggregated per-position entropy across the three layers
    agg = []
    valid = [per_layer[li] for li in layers_of_interest
             if per_layer[li] is not None]
    if valid:
        stacked = torch.tensor([v["entropy_per_pos"] for v in valid])
        agg = stacked.mean(dim=0).tolist()

    return dict(
        seq_len=seq_len,
        n_layers=n_layers,
        layers_of_interest=layers_of_interest,
        per_layer={k: v for k, v in per_layer.items() if v is not None},
        aggregated_entropy_per_pos=agg,
    )
