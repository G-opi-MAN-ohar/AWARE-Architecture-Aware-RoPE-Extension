"""
Inference memory and latency measurement.
"""
from __future__ import annotations
import time
import torch


@torch.no_grad()
def measure_latency(model, tokenizer, seq_len: int,
                    n_warmup: int = 1, n_runs: int = 3,
                    device: str = "cuda") -> dict:
    """Measures forward-pass memory and tokens/sec at the given seq_len."""
    model.eval()
    vocab = model.config.vocab_size
    ids = torch.randint(0, vocab, (1, seq_len), device=device)

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Warmup
    for _ in range(n_warmup):
        _ = model(ids)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(n_runs):
        _ = model(ids)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = (time.time() - t0) / n_runs

    peak_mem = (torch.cuda.max_memory_allocated() / 1e9
                if device.startswith("cuda") else 0.0)
    return dict(
        seq_len=seq_len,
        latency_sec=elapsed,
        tokens_per_sec=seq_len / elapsed,
        peak_memory_gb=peak_mem,
    )
