"""
RoPE Extension Bake-Off — generic entry point.

A single CLI driver that:
  1. Loads the base model (any HF causal LM, default TinyLlama-1.1B).
  2. Patches it with the chosen RoPE variant.
  3. Runs any subset of {perplexity, niah, attention, latency} evaluations.
  4. Dumps all results as JSON to Google Drive (or local fallback).

Typical invocations
-------------------
# Run every method x every dataset x every length — the full matrix.
python main.py --methods all --datasets wikitext103 pg19 \
    --seq-lens 2048 4096 8192 --do-ppl --do-niah --do-attn --do-latency

# Smoke test on a single method.
python main.py --methods pepe --seq-lens 2048 --do-ppl

# Only latency sweep.
python main.py --methods all --seq-lens 2048 4096 8192 16384 --do-latency

Results layout
--------------
<drive_base>/
  run_<timestamp>/
    config.json
    results.json
    figures/
      perplexity_<dataset>.png
      niah_heatmap_<method>.png
      attention_entropy.png
      erf_curves.png
      memory_vs_length.png
      latency_vs_length.png
"""
from __future__ import annotations
import argparse
import datetime
import gc
import os
import sys
import traceback

import torch


def _cleanup(device: str):
    """Aggressive memory cleanup between evaluations."""
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

# Package-local imports — make sure the project is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rope_variants import VARIANT_REGISTRY
from utils import (
    load_model, patch_rope, mount_drive, save_json,
)
from evaluation import (
    evaluate_perplexity, run_niah_grid,
    profile_attention, measure_latency,
)
import visualize


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_argparser():
    p = argparse.ArgumentParser(description="RoPE Extension Bake-Off")
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                   help="HF model id or local path")
    p.add_argument("--methods", nargs="+", default=["all"],
                   help="RoPE variants to run. 'all' = base,pi,ntk,pepe,yarn")
    p.add_argument("--seq-lens", nargs="+", type=int,
                   default=[2048, 4096, 8192],
                   help="Context lengths to sweep")
    p.add_argument("--datasets", nargs="+", default=["wikitext103"],
                   choices=["wikitext103", "wikitext2", "pg19"])
    p.add_argument("--scaling-factor", type=float, default=4.0,
                   help="Static scaling s for PI, NTK, YaRN")
    p.add_argument("--n-windows", type=int, default=10,
                   help="Perplexity windows per (method, dataset, length)")
    p.add_argument("--niah-depths", nargs="+", type=float,
                   default=[0.1, 0.5, 0.9])
    p.add_argument("--niah-lengths", nargs="+", type=int,
                   default=[4096, 8192])
    p.add_argument("--niah-trials", type=int, default=1)
    p.add_argument("--attn-seq-len", type=int, default=4096)
    p.add_argument("--do-ppl",     action="store_true")
    p.add_argument("--do-niah",    action="store_true")
    p.add_argument("--do-attn",    action="store_true")
    p.add_argument("--do-latency", action="store_true")
    p.add_argument("--do-all",     action="store_true",
                   help="Shorthand: enable all four evaluations")
    p.add_argument("--out-dir", default=None,
                   help="Explicit output dir (bypasses Drive mount)")
    p.add_argument("--drive-subdir", default="MyDrive/rope_bakeoff",
                   help="Subdir under Drive mount for results")
    p.add_argument("--run-name", default=None,
                   help="Custom folder name under results dir")
    p.add_argument("--dtype", default="float16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--override-l-train", type=int, default=None,
                   help="Pretend L_train is this value instead of the model's "
                        "native max_position_embeddings. Use for stress-testing "
                        "extension methods on long-context models (e.g. "
                        "--override-l-train 4096 on Llama-3.2-3B).")
    p.add_argument("--attn-impl", default="eager",
                   choices=["eager", "sdpa", "flash_attention_2"],
                   help="eager: needed for --do-attn (profiling), O(L^2) memory. "
                        "sdpa: Flash-attn backed, O(L) memory — scales to 32K+ on A100 "
                        "but attention profiling is unavailable.")
    p.add_argument("--save-model", action="store_true",
                   help="Save the patched model weights to Drive (large!)")
    return p


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def resolve_methods(req):
    if "all" in req:
        return list(VARIANT_REGISTRY.keys())
    unknown = [m for m in req if m not in VARIANT_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown method(s): {unknown}. "
                         f"Choose from {list(VARIANT_REGISTRY)}")
    return req


def resolve_dtype(name):
    return {"float16": torch.float16, "bfloat16": torch.bfloat16,
            "float32": torch.float32}[name]


def main():
    args = build_argparser().parse_args()
    if args.do_all:
        args.do_ppl = args.do_niah = args.do_attn = args.do_latency = True
    if not any([args.do_ppl, args.do_niah, args.do_attn, args.do_latency]):
        # Default: everything cheap
        args.do_ppl = args.do_latency = True
        print("[main] no evaluations requested; defaulting to --do-ppl --do-latency")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = resolve_dtype(args.dtype)
    methods = resolve_methods(args.methods)

    # -----------------------------------------------------------------------
    # Output dir
    # -----------------------------------------------------------------------
    if args.out_dir:
        base_dir = args.out_dir
    else:
        base_dir = mount_drive(base_subdir=args.drive_subdir)
    stamp = args.run_name or datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_dir = os.path.join(base_dir, stamp)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    print(f"[main] results dir: {out_dir}")

    save_json(vars(args), os.path.join(out_dir, "config.json"))

    # -----------------------------------------------------------------------
    # Load the base model ONCE; re-patch RoPE per method.
    # -----------------------------------------------------------------------
    # SDPA cannot return attention weights — guard the user against it.
    if args.do_attn and args.attn_impl != "eager":
        print(f"[main] WARNING: --do-attn requires attn_impl='eager', "
              f"but got {args.attn_impl!r}. Attention profiling will be skipped. "
              f"Rerun with --attn-impl eager (and lower seq-lens) for profiling.")

    print(f"[main] loading {args.model} on {device} ({args.dtype}, "
          f"attn={args.attn_impl}) …")
    model, tokenizer = load_model(args.model, dtype=dtype, device=device,
                                   attn_impl=args.attn_impl)

    # Keep a reference to the pristine rotary module so we can restore it.
    # (Not strictly required — patch_rope overwrites every time — but tidy.)
    results = dict(
        model=args.model,
        methods=methods,
        seq_lens=args.seq_lens,
        datasets=args.datasets,
        perplexity={}, niah={}, attention={}, latency={},
    )

    # -----------------------------------------------------------------------
    # Main sweep
    # -----------------------------------------------------------------------
    for method in methods:
        print(f"\n{'=' * 72}\n[main] METHOD = {method}\n{'=' * 72}")
        _cleanup(device)
        try:
            patch_rope(model, method, scaling_factor=args.scaling_factor,
                       device=device, dtype=dtype,
                       override_L_train=args.override_l_train)
        except Exception as e:
            print(f"[main] FAILED to patch {method}: {e}")
            traceback.print_exc()
            continue

        if args.save_model:
            save_path = os.path.join(out_dir, f"model_{method}")
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"[main] saved patched model -> {save_path}")

        # Perplexity
        if args.do_ppl:
            results["perplexity"][method] = {}
            for ds in args.datasets:
                results["perplexity"][method].setdefault(ds, {})
                for L in args.seq_lens:
                    print(f"\n[ppl] {method} / {ds} / L={L}")
                    _cleanup(device)
                    try:
                        r = evaluate_perplexity(
                            model, tokenizer, seq_len=L,
                            dataset=ds, n_windows=args.n_windows,
                            device=device,
                        )
                        results["perplexity"][method][ds][L] = r
                        print(f"      ppl = {r['ppl']:.3f}  "
                              f"({r['tokens']} tok, {r['elapsed_sec']:.1f}s)")
                    except Exception as e:
                        print(f"      FAILED: {e}")
                        traceback.print_exc()
                        results["perplexity"][method][ds][L] = dict(error=str(e))

        # NIAH
        if args.do_niah:
            print(f"\n[niah] {method}")
            _cleanup(device)
            try:
                r = run_niah_grid(
                    model, tokenizer,
                    context_lengths=args.niah_lengths,
                    depths=args.niah_depths,
                    trials_per_cell=args.niah_trials,
                    device=device,
                )
                results["niah"][method] = r
                print(f"       acc matrix: {r['matrix']}")
            except Exception as e:
                print(f"       FAILED: {e}")
                traceback.print_exc()
                results["niah"][method] = dict(error=str(e))

        # Attention profiling (eager only)
        if args.do_attn and args.attn_impl == "eager":
            print(f"\n[attn] {method} @ seq_len={args.attn_seq_len}")
            _cleanup(device)
            try:
                r = profile_attention(model, tokenizer,
                                      seq_len=args.attn_seq_len, device=device)
                results["attention"][method] = r
                print(f"       mean entropy per layer: "
                      f"{{{', '.join(f'{li}: {v['mean_entropy']:.3f}' for li, v in r['per_layer'].items())}}}")
            except Exception as e:
                print(f"       FAILED: {e}")
                traceback.print_exc()
                results["attention"][method] = dict(error=str(e))

        # Latency / memory
        if args.do_latency:
            print(f"\n[lat]  {method}")
            results["latency"][method] = {}
            for L in args.seq_lens:
                _cleanup(device)
                try:
                    r = measure_latency(model, tokenizer, seq_len=L,
                                        device=device)
                    results["latency"][method][L] = r
                    print(f"       L={L}: {r['tokens_per_sec']:.1f} tok/s, "
                          f"{r['peak_memory_gb']:.2f} GB")
                except Exception as e:
                    print(f"       FAILED L={L}: {e}")
                    results["latency"][method][L] = dict(error=str(e))

        # Checkpoint after each method so partial runs survive crashes
        save_json(results, os.path.join(out_dir, "results.json"))

    # -----------------------------------------------------------------------
    # Visualizations
    # -----------------------------------------------------------------------
    try:
        if args.do_ppl and results["perplexity"]:
            for ds in args.datasets:
                sub = {m: results["perplexity"][m].get(ds, {})
                       for m in results["perplexity"]}
                sub = {m: v for m, v in sub.items() if v}
                if sub:
                    visualize.plot_perplexity(
                        sub, os.path.join(fig_dir, f"perplexity_{ds}.png"), ds
                    )
        if args.do_niah and results["niah"]:
            for m, r in results["niah"].items():
                if "matrix" in r:
                    visualize.plot_niah_heatmap(
                        r, m, os.path.join(fig_dir, f"niah_heatmap_{m}.png")
                    )
        if args.do_attn and results["attention"]:
            prof = {m: r for m, r in results["attention"].items() if "per_layer" in r}
            if prof:
                visualize.plot_attention_entropy(
                    prof, os.path.join(fig_dir, "attention_entropy.png"),
                    args.attn_seq_len,
                )
                visualize.plot_erf(
                    prof, os.path.join(fig_dir, "erf_curves.png"),
                    args.attn_seq_len,
                )
        if args.do_latency and results["latency"]:
            visualize.plot_memory_latency(results["latency"], fig_dir)
    except Exception as e:
        print(f"[main] visualization step failed: {e}")
        traceback.print_exc()

    # Final dump
    save_json(results, os.path.join(out_dir, "results.json"))
    print(f"\n[main] DONE. All artefacts in {out_dir}")


if __name__ == "__main__":
    main()
