"""Unit tests for techniques/12_rloo_advantages.py."""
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


mod = _load("12_rloo_advantages")
rloo_advantages = mod.rloo_advantages


def test_known_example():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    expected = torch.tensor([[2 / 3, -2 / 3, -2 / 3, 2 / 3]])
    assert torch.allclose(rloo_advantages(r), expected)


def test_matches_explicit_leave_one_out():
    r = torch.rand(3, 6)
    adv = rloo_advantages(r)
    for p in range(3):
        for i in range(6):
            others = torch.cat([r[p, :i], r[p, i + 1:]])
            assert torch.isclose(adv[p, i], r[p, i] - others.mean(), atol=1e-6)


def test_constant_rewards_give_zero():
    r = torch.full((2, 5), 0.7)
    assert torch.allclose(rloo_advantages(r), torch.zeros(2, 5), atol=1e-6)


def test_advantages_sum_to_zero_per_prompt():
    r = torch.rand(4, 8)
    assert torch.allclose(rloo_advantages(r).sum(1), torch.zeros(4), atol=1e-5)


def test_equals_scaled_mean_baseline():
    # RLOO advantage = k/(k-1) * (r - mean(r))
    r = torch.rand(2, 5)
    k = r.shape[1]
    expected = k / (k - 1) * (r - r.mean(1, keepdim=True))
    assert torch.allclose(rloo_advantages(r), expected, atol=1e-6)


def test_k_equals_two():
    r = torch.tensor([[3.0, 1.0]])
    assert torch.allclose(rloo_advantages(r), torch.tensor([[2.0, -2.0]]))
