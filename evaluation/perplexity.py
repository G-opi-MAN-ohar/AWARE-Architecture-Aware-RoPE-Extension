"""
Streaming perplexity evaluation.

Supports WikiText-103, PG19, and any HuggingFace text dataset by name.
Uses a sliding-window loss over long documents so sequence length
is a true knob, not capped by document length.
"""
from __future__ import annotations
import math
import time
from typing import Optional

import torch
import torch.nn.functional as F
from datasets import load_dataset


DATASET_SPECS = {
    "wikitext103": dict(path="Salesforce/wikitext", name="wikitext-103-raw-v1",
                        split="test", text_col="text"),
    "wikitext2":   dict(path="Salesforce/wikitext", name="wikitext-2-raw-v1",
                        split="test", text_col="text"),
    # PG19 removed: datasets>=3 no longer supports its loader script.
    # If you need long-form text, use wikitext103 (concatenated articles
    # already give >300K tokens, enough for seq_len up to 32K).
}


def _load_text(dataset_key: str, max_chars: int = 5_000_000) -> str:
    """Load a dataset and return a single concatenated string."""
    spec = DATASET_SPECS[dataset_key]
    kwargs = dict(path=spec["path"], split=spec["split"])
    if spec["name"] is not None:
        kwargs["name"] = spec["name"]
    ds = load_dataset(**kwargs)
    chunks, total = [], 0
    for row in ds:
        t = row[spec["text_col"]]
        if not t:
            continue
        chunks.append(t)
        total += len(t)
        if total >= max_chars:
            break
    return "\n\n".join(chunks)


@torch.no_grad()
def evaluate_perplexity(model, tokenizer,
                        seq_len: int,
                        dataset: str = "wikitext103",
                        n_windows: int = 20,
                        stride: Optional[int] = None,
                        device: str = "cuda") -> dict:
    """
    Compute perplexity over `n_windows` sliding windows of length `seq_len`.

    Returns a dict with ppl, nll, tokens, elapsed, peak_memory.
    """
    stride = stride or seq_len
    model.eval()
    text = _load_text(dataset)
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc.input_ids[0]  # [T]

    total_tokens = input_ids.size(0)
    if total_tokens < seq_len * 2:
        print(f"[perplexity] warning: only {total_tokens} tokens; "
              f"requested seq_len={seq_len}")

    starts = list(range(0, max(1, total_tokens - seq_len), stride))[:n_windows]
    nll_sum, tok_sum = 0.0, 0

    torch.cuda.empty_cache() if device.startswith("cuda") else None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    # Chunk the cross-entropy to avoid materializing the full fp32 logits
    # tensor at once (critical for large-vocab models like Llama-3.2:
    # vocab=128K × seq=32K × fp32 = 16 GB otherwise).
    CE_CHUNK = 2048  # positions per CE chunk

    t0 = time.time()
    for i, s in enumerate(starts):
        window = input_ids[s : s + seq_len].unsqueeze(0).to(device)
        if window.size(1) < 2:
            continue
        # Forward without labels so the model doesn't compute HF's
        # single-tensor fp32 cross-entropy.
        out = model(window)
        logits = out.logits  # [1, seq, vocab] in fp16
        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :]
        shift_labels = window[:, 1:]
        del out, logits
        total_nll = 0.0
        total_cnt = 0
        for j in range(0, shift_logits.size(1), CE_CHUNK):
            cl = shift_logits[:, j : j + CE_CHUNK, :].float()
            tl = shift_labels[:, j : j + CE_CHUNK]
            loss = F.cross_entropy(
                cl.reshape(-1, cl.size(-1)),
                tl.reshape(-1),
                reduction="sum",
            )
            total_nll += loss.item()
            total_cnt += tl.numel()
            del cl, loss
        nll_sum += total_nll
        tok_sum += total_cnt
        del shift_logits, shift_labels
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    elapsed = time.time() - t0
    nll = nll_sum / max(1, tok_sum)
    ppl = math.exp(nll) if nll < 20 else float("inf")

    peak_mem = (torch.cuda.max_memory_allocated() / 1e9
                if device.startswith("cuda") else 0.0)

    return dict(
        ppl=ppl, nll=nll, tokens=tok_sum,
        n_windows=len(starts), elapsed_sec=elapsed,
        tokens_per_sec=tok_sum / max(1e-6, elapsed),
        peak_memory_gb=peak_mem, seq_len=seq_len, dataset=dataset,
    )
