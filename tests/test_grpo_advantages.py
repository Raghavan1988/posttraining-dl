"""Unit tests for techniques/06_grpo_advantages.py."""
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


mod = _load("06_grpo_advantages")
group_advantages = mod.group_advantages


def test_shape_preserved():
    r = torch.rand(4, 7)
    assert group_advantages(r).shape == (4, 7)


def test_each_group_zero_mean():
    r = torch.rand(5, 16)
    assert torch.allclose(group_advantages(r).mean(dim=1), torch.zeros(5), atol=1e-5)


def test_each_group_unit_std_when_eps_zero():
    r = torch.rand(3, 10)
    adv = group_advantages(r, eps=0.0)
    assert torch.allclose(adv.std(dim=1), torch.ones(3), atol=1e-5)


def test_constant_group_gets_zero_advantage():
    r = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    assert torch.all(group_advantages(r) == 0)


def test_groups_are_independent():
    a = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    b = torch.tensor([[5.0, 2.0, 9.0, 1.0]])
    joint = group_advantages(torch.cat([a, b]))
    assert torch.allclose(joint[0], group_advantages(a)[0])
    assert torch.allclose(joint[1], group_advantages(b)[0])


def test_invariant_to_affine_reward_shift():
    r = torch.rand(2, 8)
    assert torch.allclose(group_advantages(r, eps=0.0), group_advantages(3 * r + 7, eps=0.0), atol=1e-5)


def test_correct_samples_get_positive_advantage():
    r = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    adv = group_advantages(r)
    assert adv[0, 0] > 0 and torch.all(adv[0, 1:] < 0)
