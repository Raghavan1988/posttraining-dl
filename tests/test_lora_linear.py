"""Unit tests for techniques/07_lora_linear.py."""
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


mod = _load("07_lora_linear")
LoRALinear = mod.LoRALinear


@pytest.fixture
def base():
    torch.manual_seed(0)
    return torch.nn.Linear(12, 6)


def test_identity_at_init(base):
    lora = LoRALinear(base, r=3, alpha=6)
    x = torch.randn(4, 12)
    assert torch.allclose(lora(x), base(x))


def test_shapes_and_scale(base):
    lora = LoRALinear(base, r=3, alpha=6)
    assert lora.A.shape == (3, 12)
    assert lora.B.shape == (6, 3)
    assert lora.scale == 2.0


def test_only_adapters_trainable(base):
    lora = LoRALinear(base, r=2)
    trainable = {n for n, p in lora.named_parameters() if p.requires_grad}
    assert trainable == {"A", "B"}


def test_forward_matches_low_rank_formula(base):
    lora = LoRALinear(base, r=2, alpha=4)
    torch.nn.init.normal_(lora.B)
    x = torch.randn(5, 12)
    expected = base(x) + lora.scale * x @ (lora.B @ lora.A).T
    assert torch.allclose(lora(x), expected, atol=1e-6)


def test_merge_matches_adapter(base):
    lora = LoRALinear(base, r=2, alpha=4)
    torch.nn.init.normal_(lora.B)
    x = torch.randn(5, 12)
    merged = lora.merge()
    assert isinstance(merged, torch.nn.Linear)
    assert torch.allclose(merged(x), lora(x), atol=1e-5)


def test_merge_does_not_mutate_base(base):
    before = base.weight.detach().clone()
    lora = LoRALinear(base, r=2)
    torch.nn.init.normal_(lora.B)
    lora.merge()
    assert torch.equal(base.weight, before)


def test_gradients_flow_only_to_adapters(base):
    lora = LoRALinear(base, r=2)
    lora(torch.randn(3, 12)).sum().backward()
    assert base.weight.grad is None
    assert lora.A.grad is not None and lora.B.grad is not None
