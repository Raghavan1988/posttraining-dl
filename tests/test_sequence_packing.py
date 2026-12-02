"""Unit tests for techniques/17_sequence_packing.py."""
import importlib.util
from pathlib import Path

import pytest
import torch


def _load(name):
    """Import a techniques/ script by path (names start with digits). Runs its demo once."""
    path = Path(__file__).resolve().parents[1] / "techniques" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"techniques_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load("17_sequence_packing")
packed_mask = mod.packed_mask


def test_shape_and_dtype():
    m = packed_mask([3, 5, 2])
    assert m.shape == (10, 10) and m.dtype == torch.bool


def test_single_sequence_is_plain_causal():
    m = packed_mask([4])
    expected = ~torch.tril(torch.ones(4, 4, dtype=torch.bool))
    assert torch.equal(m, expected)


def test_diagonal_always_allowed():
    m = packed_mask([2, 3, 1, 4])
    assert not m.diagonal().any()


def test_cross_example_attention_blocked():
    m = packed_mask([3, 2])
    assert m[3:, :3].all()       # second example can't see first
    assert m[:3, 3:].all()       # first can't see second (future anyway)


def test_within_block_causal():
    m = packed_mask([2, 3])
    block = m[2:, 2:]
    assert torch.equal(block, ~torch.tril(torch.ones(3, 3, dtype=torch.bool)))


def test_allowed_count():
    lengths = [3, 5, 2]
    allowed = (~packed_mask(lengths)).sum().item()
    assert allowed == sum(n * (n + 1) // 2 for n in lengths)


def test_packed_attention_equals_separate():
    torch.manual_seed(1)
    D = 8
    attn = torch.nn.MultiheadAttention(D, 2, batch_first=True)
    seqs = [torch.randn(n, D) for n in (4, 1, 3)]
    with torch.no_grad():
        packed = torch.cat(seqs)[None]
        out, _ = attn(packed, packed, packed, attn_mask=packed_mask([len(s) for s in seqs]))
        sep = []
        for s in seqs:
            causal = ~torch.tril(torch.ones(len(s), len(s), dtype=torch.bool))
            sep.append(attn(s[None], s[None], s[None], attn_mask=causal)[0][0])
    assert torch.allclose(out[0], torch.cat(sep), atol=1e-5)
