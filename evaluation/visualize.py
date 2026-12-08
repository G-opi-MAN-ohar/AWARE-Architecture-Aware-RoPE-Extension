"""
Visualization utilities. All plots save to the results directory as PNGs.

Figures:
  * perplexity_vs_length.png     — one curve per method, per dataset
  * niah_heatmap_<method>.png    — depth x length retrieval accuracy
  * attention_entropy.png        — entropy per position, methods overlaid
  * erf_curves.png               — effective receptive field, methods overlaid
  * memory_vs_length.png         — peak GPU memory vs context length
  * latency_vs_length.png        — tokens/sec vs context length
"""
from __future__ import annotations
import os
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt


def _ensure(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


COLORS = {
    "base": "#555555",
    "pi":   "#1f77b4",
    "ntk":  "#2ca02c",
    "pepe": "#d62728",
    "yarn": "#9467bd",
}


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------
def plot_perplexity(results: Dict, out_path: str, dataset: str):
    """
    results[method][seq_len] = {ppl, ...}
    Skips cells where the ppl run failed (no 'ppl' key).
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = 0
    for method, by_len in results.items():
        xs = sorted(by_len.keys())
        # Keep only successful runs
        xs = [x for x in xs if isinstance(by_len[x], dict) and "ppl" in by_len[x]]
        if not xs:
            print(f"[plot_perplexity] skipping {method}: no successful runs")
            continue
        ys = [by_len[x]["ppl"] for x in xs]
        ax.plot(xs, ys, marker="o", label=method.upper(),
                color=COLORS.get(method, None), linewidth=2)
        plotted += 1
    if plotted == 0:
        print(f"[plot_perplexity] no methods to plot; skipping {out_path}")
        plt.close(fig)
        return
    ax.set_xlabel("Sequence length (tokens)")
    ax.set_ylabel("Perplexity")
    ax.set_title(f"Perplexity vs Context Length — {dataset}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _ensure(out_path)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_perplexity] saved {out_path}")


# ---------------------------------------------------------------------------
# NIAH heatmap
# ---------------------------------------------------------------------------
def plot_niah_heatmap(niah: Dict, method: str, out_path: str):
    mat = np.array(niah["matrix"])  # [len, depth]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(niah["depths"])))
    ax.set_xticklabels([f"{int(d*100)}%" for d in niah["depths"]])
    ax.set_yticks(range(len(niah["context_lengths"])))
    ax.set_yticklabels(niah["context_lengths"])
    ax.set_xlabel("Needle depth")
    ax.set_ylabel("Context length")
    ax.set_title(f"NIAH retrieval — {method.upper()}")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}",
                    ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Retrieval accuracy")
    _ensure(out_path)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_niah_heatmap] saved {out_path}")


# ---------------------------------------------------------------------------
# Attention entropy per position
# ---------------------------------------------------------------------------
def plot_attention_entropy(profiles: Dict, out_path: str, seq_len: int):
    """profiles[method] = profile_attention output"""
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, prof in profiles.items():
        ent = prof["aggregated_entropy_per_pos"]
        xs = np.arange(len(ent))
        ax.plot(xs, ent, label=method.upper(),
                color=COLORS.get(method, None), linewidth=1.2, alpha=0.9)
    ax.set_xlabel("Token position")
    ax.set_ylabel("Mean attention entropy (nats)")
    ax.set_title(f"Attention entropy per position @ seq_len={seq_len}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _ensure(out_path)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_attention_entropy] saved {out_path}")


# ---------------------------------------------------------------------------
# Effective receptive field
# ---------------------------------------------------------------------------
def plot_erf(profiles: Dict, out_path: str, seq_len: int,
             use_layer: str = "middle"):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, prof in profiles.items():
        layers = sorted(prof["per_layer"].keys())
        if use_layer == "middle":
            li = layers[len(layers) // 2]
        elif use_layer == "last":
            li = layers[-1]
        else:
            li = layers[0]
        erf = prof["per_layer"][li]["erf"]
        ax.plot(erf["distances"], erf["mass"],
                marker="o", label=method.upper(),
                color=COLORS.get(method, None), linewidth=1.5)
    ax.set_xlabel("Window size k (tokens)")
    ax.set_ylabel("Attention mass within k")
    ax.set_title(f"Effective receptive field @ seq_len={seq_len} ({use_layer} layer)")
    ax.set_xscale("log", base=2)
    ax.grid(True, alpha=0.3)
    ax.legend()
    _ensure(out_path)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_erf] saved {out_path}")


# ---------------------------------------------------------------------------
# Memory & latency
# ---------------------------------------------------------------------------
def plot_memory_latency(latency: Dict, out_dir: str):
    """latency[method][seq_len] = {latency_sec, peak_memory_gb, tokens_per_sec}"""
    fig_m, axm = plt.subplots(figsize=(8, 5))
    fig_l, axl = plt.subplots(figsize=(8, 5))
    for method, by_len in latency.items():
        xs = sorted(by_len.keys())
        xs = [x for x in xs if isinstance(by_len[x], dict)
              and "peak_memory_gb" in by_len[x]]
        if not xs:
            continue
        ms = [by_len[x]["peak_memory_gb"] for x in xs]
        ts = [by_len[x]["tokens_per_sec"] for x in xs]
        axm.plot(xs, ms, marker="o", label=method.upper(),
                 color=COLORS.get(method, None), linewidth=2)
        axl.plot(xs, ts, marker="o", label=method.upper(),
                 color=COLORS.get(method, None), linewidth=2)
    for ax, ylab, title, fname in [
        (axm, "Peak GPU memory (GB)", "Memory vs Context Length", "memory_vs_length.png"),
        (axl, "Tokens / sec",         "Throughput vs Context Length", "latency_vs_length.png"),
    ]:
        ax.set_xlabel("Sequence length (tokens)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.grid(True, alpha=0.3)
        ax.legend()
    for fig, fname in [(fig_m, "memory_vs_length.png"),
                        (fig_l, "latency_vs_length.png")]:
        out_path = os.path.join(out_dir, fname)
        _ensure(out_path)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[plot_memory_latency] saved {out_path}")
