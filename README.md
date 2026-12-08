# AWARE: Architecture-Aware RoPE Extension

> **A unified bake-off of five context-extension methods for LLMs, plus a novel framework that adapts to modern architectural variations.**

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-orange.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Status: Class Project](https://img.shields.io/badge/status-class%20project-informational.svg)

Deep Learning and Applications · PDPM IIITDM Jabalpur · 2026

---

## TL;DR

Published RoPE extension methods (PI, NTK, Dynamic NTK, YaRN) were designed for vanilla transformers in 2023. Modern LLMs — Llama-3 (trained-in scaling), Mistral-v0.1 (sliding window), DeepSeek-V2 (MLA) — have architectural variations that **break** these methods.

**AWARE** is a framework that **detects** a model's positional-encoding architecture and **adapts** Dynamic YaRN with five architecture-aware modifications. One method, five adaptive knobs, model-specific behavior.

**Headline result:** On TinyLlama-1.1B at 4× context extension, AWARE achieves perplexity **8.23** — **156× better than Base RoPE** and **4.4× better than the next-best published method**.

---

## Table of Contents

- [Motivation](#motivation)
- [Headline Results](#headline-results)
- [What AWARE Does](#what-aware-does)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Reproducing the Bake-Off](#reproducing-the-bake-off)
- [Project Structure](#project-structure)
- [Methods Compared](#methods-compared)
- [Architectural Variations Addressed](#architectural-variations-addressed)
- [Limitations](#limitations)
- [Citations](#citations)
- [Team](#team)
- [License](#license)

---

## Motivation

Large language models catastrophically fail when operated past their training context length. A TinyLlama-1.1B model trained at 2048 tokens produces coherent text at 2K context (perplexity ~8.6) but gibberish at 8K (perplexity > 1200). Several training-free methods have been proposed to extend context without retraining:

- **Position Interpolation (PI)** — Chen et al. 2023
- **NTK-aware scaling** — bloc97 (2023), formalized in Code Llama
- **Dynamic NTK** — emozilla (2023), formalized in YaRN §3.2
- **YaRN** — Peng et al. 2023 (ICLR 2024)

But each paper benchmarks under different conditions, and all assume a vanilla transformer. Modern LLMs include sliding-window attention (Mistral-v0.1), trained-in RoPE scaling (Llama-3+), Grouped Query Attention (GQA), and decoupled RoPE under Multi-Head Latent Attention (DeepSeek-V2/V3). Each of these architectural choices interacts with the extension methods in ways none of the original papers address.

This project (a) builds a unified bake-off of all five methods and (b) introduces **AWARE**, an architecture-aware framework that systematically handles these variations.

---

## Headline Results

**TinyLlama-1.1B-Chat-v1.0 on WikiText-103 (training-free, T4 GPU, fp16, SDPA attention):**

| Method | L = 2K (L_train) | L = 4K (2× ext) | L = 8K (4× ext) |
|---|---:|---:|---:|
| Base RoPE | 8.59 | 129.18 | 1286.57 ❌ |
| Position Interpolation (PI) | 134.67 ❌ | 108.85 | 107.76 |
| NTK-aware | 8.99 | 7.42 | 36.38 |
| Dynamic NTK | 8.59 | 12.41 | 36.15 |
| YaRN (static) | 119.47 ❌ | 390.85 | 1102.95 ❌ |
| **AWARE (ours)** | **8.59** ✓ | **7.28** ✓ | **8.23** ✓ |

**Key observations:**

1. **No-regret property verified exactly:** at L = L_train, AWARE and Base RoPE give identical PPL (8.587 vs 8.587). Zero quality cost when extension is unnecessary.
2. **Static scaling actively hurts short context:** static YaRN at L_train gives PPL 119 vs Base's 8.6. AWARE's dynamic-s wrapper eliminates this.
3. **AWARE is the only method with sub-10 PPL across all tested contexts.** Pareto-optimal.
4. **At 4× extension, AWARE is 4.4× better than the next-best method (NTK) and 156× better than unmodified Base RoPE.**

---

## What AWARE Does

AWARE extends **Dynamic YaRN** (YaRN wavelength-ramp + attention temperature + dynamic s) with five **architecture-aware modifications**:

| ID | Modification | Formula / logic | Responds to |
|---|---|---|---|
| **M1** | Dynamic scaling | `s_e = max(1, L_input / L_eff)` | No-regret at short context |
| **M2** | Window-aware ramp | `L_eff = min(W, L_train)` | Sliding-window attention |
| **M3** | Compositional scaling | `s_target = max(1, s_user / meta_factor)` | Trained-in `rope_scaling` |
| **M4** | GQA-aware temperature | `1/t = 0.1 · ln(s_e) · √(gqa_ratio) + 1` | Grouped Query Attention |
| **M5** | Decoupled-RoPE awareness | Apply only to `qk_rope_head_dim` | MLA architectures |

**At inference time**, AWARE inspects the model's HuggingFace config, builds an `ArchitectureProfile`, and composes the appropriate modifications. Nothing is hand-tuned, nothing is global — every parameter is derived from the model's own configuration plus the current input length.

### Composition behavior per model family

| Model family | Active modifications | Behavior |
|---|---|---|
| TinyLlama, LLaMA-2 (vanilla) | M1 only | Equivalent to Dynamic YaRN |
| Mistral-7B-v0.1 (sliding window) | M1 + M2 | Window-aware extension |
| Llama-3.2, Qwen-2.5-long | M1 + M3 + M4 | Defers to trained-in scaling + GQA correction |
| DeepSeek-V2 / V3 | M1 + M4 + M5 | MLA-specific RoPE extension |

---

## Installation

```bash
git clone https://github.com/G-opi-MAN-ohar/rope_bakeoff.git
cd rope_bakeoff
pip install -r requirements.txt
```

**Requirements:**
- Python 3.10+
- PyTorch 2.0+
- `transformers`, `datasets`, `accelerate`
- A GPU with ≥ 16 GB VRAM for TinyLlama-1.1B at 32K context (T4 fits), ≥ 24 GB for Mistral-7B

---

## Quickstart

### Sanity check AWARE's architecture detection

```bash
python -m rope_variants.aware_yarn
```

**Expected output:** AWARE profiles for 4 reference architectures (TinyLlama, Mistral-7B-v0.1, Llama-3.2-3B, DeepSeek-V2-Lite), each ending with `✓ no-regret property holds at effective_L`.

### Run a single AWARE experiment

```bash
python main.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --methods aware \
  --seq-lens 2048 4096 8192 \
  --datasets wikitext103 \
  --dtype float16 \
  --attn-impl sdpa \
  --n-windows 5 \
  --do-ppl \
  --scaling-factor 4.0
```

### Run the full bake-off (all six methods)

```bash
python main.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --methods base pi ntk pepe yarn aware \
  --seq-lens 2048 4096 8192 \
  --datasets wikitext103 \
  --dtype float16 \
  --attn-impl sdpa \
  --n-windows 5 \
  --do-ppl \
  --scaling-factor 4.0
```

Results are saved to `rope_bakeoff_results/run_<timestamp>/results.json` plus a perplexity figure.

---

## Reproducing the Bake-Off

The complete headline result (6 methods × 3 context lengths) runs in approximately **25 minutes on a free Colab T4**. On an L4 GPU, the sweep for larger models (Mistral, Llama-3.2) at longer contexts (16K, 32K) adds roughly 2 hours per model.

```bash
# Full TinyLlama sweep (T4 compatible)
python main.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --methods base pi ntk pepe yarn aware \
  --seq-lens 2048 4096 8192 \
  --datasets wikitext103 \
  --dtype float16 \
  --attn-impl sdpa \
  --n-windows 5 \
  --do-ppl \
  --scaling-factor 4.0 \
  --drive-subdir MyDrive/rope_bakeoff
```

---

## Project Structure

```
rope_bakeoff/
├── rope_variants/
│   ├── base.py              # RoPEVariant abstract class
│   ├── variants.py          # BaseRoPE, PI, NTK, Dynamic NTK, YaRN + VARIANT_REGISTRY
│   └── aware_yarn.py        # AwareYaRN + ArchitectureProfile + detect_profile  [★ our contribution]
├── utils/
│   └── model_io.py          # load_model(), patch_rope() for monkey-patching RoPE modules
├── evaluation/
│   ├── perplexity.py        # Streaming PPL with chunked cross-entropy
│   ├── niah.py              # Needle-in-a-haystack long-context retrieval
│   ├── attention_profile.py # Hook-based attention entropy profiling
│   └── latency.py           # Tokens-per-second and peak memory
├── tests/
│   └── test_sanity.py       # Unit tests for each RoPE variant
├── main.py                  # CLI driver
├── visualize.py             # Figure generation
└── requirements.txt
```

---

## Methods Compared

Each method is a drop-in replacement for the model's RoPE module, installed via `patch_rope()`:

### Base RoPE (reference)

```
θ_i = base^(−2i/d_head)
```

The model's trained-in rotations. No modification.

### Position Interpolation (PI)

```
θ'_i = θ_i / s
```

Uniformly divides every frequency by scaling factor `s`.

### NTK-aware

```
base' = base · s^(d/(d−2))
⇒ θ'_i = θ_i · s^(−2i/(d−2))
```

Rescales the base; produces non-uniform compression that preserves high-frequency dims.

### Dynamic NTK

```
s_e = max(1, L_input / L_train)
Then apply NTK with s_e.
```

Introduces the **no-regret property**: `s_e = 1` when input fits in training length, so the method reduces exactly to Base RoPE.

### YaRN

Three-zone wavelength ramp:
```
γ(r_i) = 0 if r_i ≤ α, 1 if r_i ≥ β, linear otherwise
θ'_i = (1 − γ) · θ_i/s + γ · θ_i
```

Plus attention temperature: `1/t = 0.1 · ln(s) + 1`.

### AWARE (ours)

**Dynamic YaRN + five architecture-aware modifications** (see [What AWARE Does](#what-aware-does)).

---

## Architectural Variations Addressed

AWARE handles the following modern architectural choices that break published methods:

| Architecture | Example model | Published methods' blind spot | AWARE's fix |
|---|---|---|---|
| **Sliding window attention** | Mistral-7B-v0.1 (W=4096) | Extension past W is a no-op (window masks distant tokens) | M2: ramp uses `min(W, L_train)` |
| **Trained-in RoPE scaling** | Llama-3.2 (`rope_type: llama3`) | External override strips the scaling baked into weights | M3: compose instead of override |
| **Grouped Query Attention** | Llama-3, Mistral-v0.2+ | Attention temperature assumes MHA | M4: adjust by `√(gqa_ratio)` |
| **Multi-head Latent Attention** | DeepSeek-V2, V3 | Applying RoPE to all dims corrupts non-RoPE path | M5: apply only to `qk_rope_head_dim` |

---

## Limitations

Honest scoping of our empirical claims:

1. **Headline validation on TinyLlama-1.1B only.** Mistral-7B and Llama-3.2-3B validation is pending GPU availability. Our architecture-detection sanity tests work for all four reference architectures; the end-to-end experimental sweep is TinyLlama-only in this release.

2. **Single evaluation axis (perplexity on WikiText-103).** NIAH, attention entropy, and latency measurements are implemented in the codebase but not completed for AWARE. Validation on RULER, LongBench, PG19 is future work.

3. **Single random seed per cell.** 5 sequential windows per cell, no confidence intervals. Observed gaps far exceed plausible seed variance, but a rigorous study would quantify.

4. **All methods tested training-free.** PI is designed with fine-tuning in mind, so PI's reported numbers here reflect training-free deployment and are below the paper's fine-tuned peak. This is deliberate: we chose training-free as a uniform "deployment-ready" comparison axis.

5. **M3 is detection-only.** AWARE detects trained-in `rope_scaling` and defers (sets `s_e = 1`) rather than re-implementing Meta's full `llama3` recipe. A full compositional implementation is left as future work.

6. **GQA coefficient is empirically chosen.** The `√(gqa_ratio)` factor in M4 is motivated by intuition about reduced KV diversity under GQA, not derived from first principles. An ablation would clarify its specific contribution.

---

## Citations

If you build on this work, please cite the original papers for the methods compared:

```bibtex
@article{su2021roformer,
  title={RoFormer: Enhanced Transformer with Rotary Position Embedding},
  author={Su, Jianlin and Lu, Yu and Pan, Shengfeng and Murtadha, Ahmed and Wen, Bo and Liu, Yunfeng},
  journal={arXiv preprint arXiv:2104.09864},
  year={2021}
}

@article{chen2023pi,
  title={Extending Context Window of Large Language Models via Positional Interpolation},
  author={Chen, Shouyuan and Wong, Sherman and Chen, Liangjian and Tian, Yuandong},
  journal={arXiv preprint arXiv:2306.15595},
  year={2023}
}

@article{roziere2023codellama,
  title={Code Llama: Open Foundation Models for Code},
  author={Rozi{\`e}re, Baptiste and Gehring, Jonas and Gloeckle, Fabian and others},
  journal={arXiv preprint arXiv:2308.12950},
  year={2023}
}

@article{peng2023yarn,
  title={YaRN: Efficient Context Window Extension of Large Language Models},
  author={Peng, Bowen and Quesnelle, Jeffrey and Fan, Honglu and Shippole, Enrico},
  journal={arXiv preprint arXiv:2309.00071},
  year={2023}
}
```

---

## Team

| Member | Role |
|---|---|
| **T. Gopi Manohar Reddy** | Technical lead — implementation, experiments, methods overview |
| **Harish Bodasu** | Deployment and live demonstration |
| **Sheen Kongkal Sangma** | Experimental results aggregation and analysis |
| **Palaparthi Naga Sai** | Motivation, literature review, documentation |

**Course:** Deep Learning and Applications · PDPM IIITDM Jabalpur · 2026

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

This project builds on the open-source implementations and ideas of the RoPE extension community, particularly **bloc97** and **emozilla** for their foundational training-free methods, and **Peng et al.** for the YaRN paper. We thank the HuggingFace team for making the model infrastructure that enabled this bake-off.

Executed on Google Colab (T4 and L4 GPUs). Models loaded via HuggingFace Transformers. Evaluation on WikiText-103.
