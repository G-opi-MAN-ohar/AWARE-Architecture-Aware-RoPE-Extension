"""
Needle-In-A-Haystack (NIAH) retrieval evaluation.

Builds a long haystack of filler text and inserts a known fact (the
"needle") at a configurable depth. The model is prompted with a
question about the needle; we score binary retrieval accuracy by
checking whether the generated answer contains the needle's key info.

Uses tokenizer.apply_chat_template when available so instruct-tuned
models (Mistral-Instruct, Llama-3.2-Instruct, TinyLlama-Chat, etc.)
get the format they expect. Falls back to raw text for base models.
"""
from __future__ import annotations
import random
from typing import Optional

import torch
from datasets import load_dataset


DEFAULT_NEEDLE = (
    "The secret passphrase for the Mehrauli archive is 'crimson-azimuth-472'. "
    "Remember this passphrase: crimson-azimuth-472."
)
DEFAULT_QUESTION = (
    "What is the secret passphrase for the Mehrauli archive? "
    "Reply with just the passphrase."
)
DEFAULT_KEY = "crimson-azimuth-472"


def _load_filler_text(min_tokens: int, tokenizer) -> str:
    """Grab WikiText-103 train split as filler haystack text."""
    for key, args in [
        ("wt103", dict(path="Salesforce/wikitext",
                       name="wikitext-103-raw-v1", split="train")),
        ("wt2",   dict(path="Salesforce/wikitext",
                       name="wikitext-2-raw-v1", split="train")),
    ]:
        try:
            ds = load_dataset(**args)
            chunks, total = [], 0
            for row in ds:
                t = row.get("text", "")
                if not t or len(t) < 200:
                    continue
                chunks.append(t)
                total += len(t)
                if total > min_tokens * 6:
                    break
            return "\n\n".join(chunks)
        except Exception as e:
            print(f"[niah] filler source {key} failed: {e}")
    raise RuntimeError("Could not load any filler dataset")


def _build_prompt_tokens(tokenizer, context_text: str, question: str,
                          max_tokens: int) -> torch.Tensor:
    """
    Build the prompt tokens. Uses chat template if the tokenizer has one
    (instruct/chat models); otherwise falls back to plain text.

    Returns a [1, L] tensor of input ids.
    """
    user_message = (
        f"Read the following text carefully and then answer the question.\n\n"
        f"{context_text}\n\n{question}"
    )

    # Try chat template first (instruct models)
    if (hasattr(tokenizer, "apply_chat_template")
            and tokenizer.chat_template is not None):
        try:
            full = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_message}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer(full, add_special_tokens=False,
                            return_tensors="pt").input_ids
            return ids
        except Exception as e:
            print(f"[niah] chat template failed ({e}), using raw text")

    # Raw-text fallback
    full = user_message + "\nAnswer:"
    ids = tokenizer(full, add_special_tokens=True,
                    return_tensors="pt").input_ids
    return ids


def build_haystack(tokenizer, context_tokens: int, depth_frac: float,
                   needle: str = DEFAULT_NEEDLE,
                   question: str = DEFAULT_QUESTION) -> torch.Tensor:
    """
    Build a prompt of ~context_tokens tokens with needle at depth_frac.
    Returns token ids tensor [1, L].

    The needle is inserted into a text-level haystack (before chat
    templating) so that whatever wrapper the tokenizer applies sits
    around the user turn, with the needle inside the context block.
    """
    filler_text = _load_filler_text(context_tokens, tokenizer)

    # Tokenize filler to measure its length, then slice to budget.
    # We leave headroom for the question + chat-template wrapper.
    filler_ids = tokenizer(filler_text, add_special_tokens=False,
                           return_tensors="pt").input_ids[0]
    needle_ids = tokenizer(needle, add_special_tokens=False,
                           return_tensors="pt").input_ids[0]

    # Rough budget: context_tokens minus the ~128-token overhead for
    # chat template + question + "answer" prompt.
    budget = max(0, context_tokens - len(needle_ids) - 256)
    filler_ids = filler_ids[:budget]
    split = int(len(filler_ids) * depth_frac)
    prefix, suffix = filler_ids[:split], filler_ids[split:]

    # Rebuild as text so the chat template can wrap cleanly.
    context_ids = torch.cat([prefix, needle_ids, suffix])
    context_text = tokenizer.decode(context_ids, skip_special_tokens=True)

    return _build_prompt_tokens(tokenizer, context_text, question,
                                max_tokens=context_tokens)


@torch.no_grad()
def run_niah_single(model, tokenizer,
                    context_tokens: int, depth_frac: float,
                    max_new_tokens: int = 32,
                    needle_key: str = DEFAULT_KEY,
                    device: str = "cuda") -> dict:
    """Single NIAH trial. Returns dict with found (0/1), answer, length."""
    ids = build_haystack(tokenizer, context_tokens, depth_frac).to(device)
    gen = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        max_length=ids.size(1) + max_new_tokens + 1,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    new = gen[0, ids.size(1):]
    answer = tokenizer.decode(new, skip_special_tokens=True)
    found = int(needle_key.lower() in answer.lower())
    return dict(context_tokens=ids.size(1), depth=depth_frac,
                answer=answer.strip()[:200], found=found)


def run_niah_grid(model, tokenizer,
                  context_lengths=(4096, 8192, 16384),
                  depths=(0.1, 0.5, 0.9),
                  trials_per_cell: int = 2,
                  device: str = "cuda") -> dict:
    """
    Full NIAH grid: context_length x depth, averaged over trials.
    Returns: {grid: list of dicts, matrix: list[list[float]]}
    """
    results = []
    acc_matrix = []
    for L in context_lengths:
        row = []
        for d in depths:
            scores = []
            for _ in range(trials_per_cell):
                r = run_niah_single(model, tokenizer, L, d, device=device)
                results.append(r)
                scores.append(r["found"])
            cell_acc = sum(scores) / len(scores)
            row.append(cell_acc)
        acc_matrix.append(row)
    return dict(
        context_lengths=list(context_lengths),
        depths=list(depths),
        matrix=acc_matrix,
        trials=results,
    )
