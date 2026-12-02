"""Unit tests for techniques/18_gae.py."""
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


mod = _load("18_gae")
gae = mod.gae


def test_lambda_zero_is_one_step_td():
    r = torch.tensor([0.1, 0.2, 0.3])
    v = torch.tensor([0.5, 0.4, 0.2])
    adv, _ = gae(r, v, gamma=0.9, lam=0.0)
    expected = torch.tensor([0.1 + 0.9 * 0.4 - 0.5, 0.2 + 0.9 * 0.2 - 0.4, 0.3 - 0.2])
    assert torch.allclose(adv, expected, atol=1e-6)


def test_lambda_one_is_monte_carlo_minus_value():
    r = torch.tensor([0.0, -0.1, 1.0, 0.5])
    v = torch.tensor([0.3, 0.2, 0.9, 0.1])
    gamma = 0.95
    adv, _ = gae(r, v, gamma=gamma, lam=1.0)
    ret, G = torch.zeros(4), 0.0
    for t in reversed(range(4)):
        G = r[t] + gamma * G
        ret[t] = G
    assert torch.allclose(adv, ret - v, atol=1e-6)


def test_returns_equal_adv_plus_values():
    r, v = torch.rand(6), torch.rand(6)
    adv, ret = gae(r, v, gamma=0.99, lam=0.9)
    assert torch.allclose(ret, adv + v)


def test_last_step_bootstraps_from_zero():
    r = torch.tensor([0.0, 2.0])
    v = torch.tensor([0.0, 0.5])
    adv, _ = gae(r, v, lam=0.95)
    assert torch.isclose(adv[-1], torch.tensor(1.5))


def test_perfect_value_function_gives_zero_advantage():
    r = torch.tensor([0.0, 0.0, 1.0])
    v = torch.tensor([1.0, 1.0, 1.0])     # exact returns with gamma=1
    adv, _ = gae(r, v, gamma=1.0, lam=0.7)
    assert torch.allclose(adv, torch.zeros(3), atol=1e-6)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_single_step(lam):
    adv, ret = gae(torch.tensor([2.0]), torch.tensor([0.5]), lam=lam)
    assert torch.allclose(adv, torch.tensor([1.5])) and torch.allclose(ret, torch.tensor([2.0]))
