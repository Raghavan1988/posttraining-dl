"""Unit tests for techniques/02_dpo_loss.py."""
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


mod = _load("02_dpo_loss")
dpo_loss = mod.dpo_loss


def test_zero_margin_gives_log2():
    z = torch.zeros(3)
    loss, r_c, r_r = dpo_loss(z, z, z, z)
    assert torch.isclose(loss, torch.log(torch.tensor(2.0)))
    assert torch.all(r_c == 0) and torch.all(r_r == 0)


def test_implicit_rewards_scale_with_beta():
    pc, rc = torch.tensor([-1.0]), torch.tensor([-2.0])
    pr, rr = torch.tensor([-3.0]), torch.tensor([-2.5])
    _, r_c, r_r = dpo_loss(pc, pr, rc, rr, beta=0.5)
    assert torch.allclose(r_c, torch.tensor([0.5]))
    assert torch.allclose(r_r, torch.tensor([-0.25]))


def test_matches_closed_form():
    pc, pr, rc, rr = (torch.randn(8) for _ in range(4))
    beta = 0.2
    loss, _, _ = dpo_loss(pc, pr, rc, rr, beta=beta)
    expected = -torch.nn.functional.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
    assert torch.allclose(loss, expected)


def test_loss_decreases_with_margin():
    z = torch.zeros(1)
    small, _, _ = dpo_loss(torch.tensor([0.1]), z, z, z)
    large, _, _ = dpo_loss(torch.tensor([5.0]), z, z, z)
    assert large < small


def test_rewards_are_detached():
    pc = torch.zeros(2, requires_grad=True)
    z = torch.zeros(2)
    loss, r_c, _ = dpo_loss(pc, z, z, z)
    assert loss.requires_grad and not r_c.requires_grad


def test_gradient_pushes_chosen_up_rejected_down():
    pc = torch.zeros(1, requires_grad=True)
    pr = torch.zeros(1, requires_grad=True)
    z = torch.zeros(1)
    loss, _, _ = dpo_loss(pc, pr, z, z)
    loss.backward()
    assert pc.grad.item() < 0 < pr.grad.item()
