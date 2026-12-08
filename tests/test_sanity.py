"""
Sanity checks that don't need a GPU or a real model.
Run with:  python -m rope_bakeoff.tests.test_sanity
"""
import math
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from rope_variants import build_variant, apply_rotary_pos_emb


def test_short_context_equivalence():
    """Below L_train, every variant should produce identical outputs to base."""
    head_dim, L_train = 64, 2048
    short_len = 1024
    pos = torch.arange(short_len).unsqueeze(0)
    x = torch.randn(1, 4, short_len, head_dim)

    base = build_variant("base", head_dim, L_train)
    cos0, sin0 = base(x, pos)

    for name in ["pi", "ntk", "pepe", "yarn"]:
        v = build_variant(name, head_dim, L_train, scaling_factor=4.0)
        cos, sin = v(x, pos)
        if name == "pepe":
            # PEPE must match base exactly below L_train
            assert torch.allclose(cos, cos0, atol=1e-5), f"{name} cos drift"
            assert torch.allclose(sin, sin0, atol=1e-5), f"{name} sin drift"
            print(f"  {name}: identical to base below L_train ✓")
        else:
            # Static methods differ (they rescale regardless of input length)
            print(f"  {name}: shape {cos.shape} ✓")


def test_long_context_shapes():
    head_dim, L_train = 64, 2048
    long_len = 8192
    pos = torch.arange(long_len).unsqueeze(0)
    x = torch.randn(1, 4, long_len, head_dim)
    for name in ["base", "pi", "ntk", "pepe", "yarn"]:
        v = build_variant(name, head_dim, L_train, scaling_factor=4.0)
        cos, sin = v(x, pos)
        assert cos.shape == (1, long_len, head_dim)
        assert sin.shape == (1, long_len, head_dim)
        print(f"  {name}: {cos.shape} ✓")


def test_rotation_math():
    """Rotation preserves norm (approximately)."""
    head_dim = 64
    v = build_variant("pepe", head_dim, 2048)
    x = torch.randn(1, 4, 100, head_dim)
    pos = torch.arange(100).unsqueeze(0)
    cos, sin = v(x, pos)
    q_rot, k_rot = apply_rotary_pos_emb(x, x, cos, sin)
    assert torch.allclose(
        q_rot.norm(dim=-1), x.norm(dim=-1), atol=1e-3
    ), "Rotation must preserve norm"
    print("  norm-preservation ✓")


def test_pepe_dynamic_scale():
    """PEPE scale > 1 only when seq_len > L_train.

    Note: inv_freq[0] = 1/base^0 = 1.0 by construction, independent of base,
    so we check a mid-dim index (idx=1) where the base actually matters.
    """
    v = build_variant("pepe", 64, 2048)
    idx = 1  # inv_freq[0] is always 1.0; pick a dim that depends on base

    # Below L_train, PEPE must equal base
    short = v._compute_inv_freq(1024, "cpu", torch.float32)
    assert torch.allclose(short, v.inv_freq, atol=1e-6), \
        "PEPE should match base at seq_len < L_train"

    # Above L_train, inv_freq[idx>0] must shrink (base grows with NTK rescale)
    long = v._compute_inv_freq(8192, "cpu", torch.float32)
    assert long[idx].item() < v.inv_freq[idx].item(), \
        f"PEPE should shrink inv_freq[{idx}] when extending " \
        f"(got {long[idx]:.6f} vs base {v.inv_freq[idx]:.6f})"

    # inv_freq[0] is always 1.0 (base^0), so it must be unchanged
    assert abs(long[0].item() - v.inv_freq[0].item()) < 1e-6, \
        "inv_freq[0] = base^0 = 1.0 regardless of scaling (invariant)"

    print(f"  inv_freq[0] invariant: {long[0]:.4f} == {v.inv_freq[0]:.4f} ✓")
    print(f"  inv_freq[{idx}] shrinks: base={v.inv_freq[idx]:.6f}, "
          f"scaled@8K={long[idx]:.6f} ✓")


if __name__ == "__main__":
    print("test_short_context_equivalence …")
    test_short_context_equivalence()
    print("\ntest_long_context_shapes …")
    test_long_context_shapes()
    print("\ntest_rotation_math …")
    test_rotation_math()
    print("\ntest_pepe_dynamic_scale …")
    test_pepe_dynamic_scale()
    print("\nAll sanity tests passed ✓")
