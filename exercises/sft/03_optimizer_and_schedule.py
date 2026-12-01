"""SFT exercise 3: the optimiser plumbing every SFT run needs.

  1. AdamW parameter groups: weight decay on matrices only, never on biases / norm gains
  2. Linear-warmup + cosine-decay learning-rate multiplier (with a floor)
  3. Global-norm gradient clipping, written by hand
  4. Tokens-per-optimiser-step arithmetic (what "batch size" actually means)

Fill in every TODO, then run:  python exercises/sft/03_optimizer_and_schedule.py
"""
import math

import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, d=16, v=32):
        super().__init__()
        self.emb = nn.Embedding(v, d)
        self.ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, v, bias=False)

    def forward(self, ids):
        h = self.emb(ids)
        h = h + self.mlp(self.ln(h))
        return self.head(self.ln_f(h))


def param_groups(model, weight_decay):
    """TODO 1: return a list of two dicts for torch.optim.AdamW:
        [{"params": [...decayed...],  "weight_decay": weight_decay},
         {"params": [...not decayed...], "weight_decay": 0.0}]
    Decay every parameter with ndim >= 2 (Linear/Embedding weights); don't decay
    ndim < 2 (biases, LayerNorm weight/bias). Skip params with requires_grad=False.
    Why: decaying a LayerNorm gain pulls it toward 0, which shrinks activations -- not
    regularisation you want.
    """
    raise NotImplementedError("TODO 1: param_groups")


def lr_multiplier(step, warmup_steps, total_steps, min_ratio=0.1):
    """TODO 2: multiplier on the peak LR at optimiser step `step` (0-indexed).
      * warmup: linear from 1/warmup_steps (at step 0) up to 1.0 (at step warmup_steps-1)
        i.e. (step + 1) / warmup_steps
      * after warmup: cosine from 1.0 (at step == warmup_steps) down to min_ratio
        (at step == total_steps), progress = (step - warmup_steps) / (total_steps - warmup_steps)
      * steps beyond total_steps stay at min_ratio
    """
    raise NotImplementedError("TODO 2: lr_multiplier")


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    """TODO 3: global L2-norm clipping, in place. Return the PRE-clip total norm (a tensor).
    The norm is over ALL gradients concatenated (not per-tensor). Scale every grad by
    max_norm / (total_norm + 1e-6) only if that coefficient is < 1. Skip params with no grad.
    """
    raise NotImplementedError("TODO 3: clip_grad_norm")


def tokens_per_step(micro_batch_size, grad_accum_steps, world_size, seq_len):
    """TODO 4: how many token positions (incl. padding) feed one optimiser step."""
    raise NotImplementedError("TODO 4: tokens_per_step")


# TODO 5 (quiz): you double grad_accum_steps and keep everything else fixed. To keep the
# same number of passes over the data, total optimiser steps should be multiplied by ...?
STEPS_FACTOR_WHEN_ACCUM_DOUBLES = None


# ---- checks (do not edit) ------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    model = Block()
    model.emb.weight.requires_grad_(False)          # e.g. frozen embeddings
    groups = param_groups(model, 0.1)
    names = {id(p): n for n, p in model.named_parameters()}
    dec = sorted(names[id(p)] for p in groups[0]["params"])
    nod = sorted(names[id(p)] for p in groups[1]["params"])
    print("decay   :", dec)
    print("no-decay:", nod)
    assert dec == ["head.weight", "mlp.0.weight", "mlp.2.weight"]
    assert nod == ["ln.bias", "ln.weight", "ln_f.bias", "ln_f.weight", "mlp.0.bias", "mlp.2.bias"]
    assert groups[0]["weight_decay"] == 0.1 and groups[1]["weight_decay"] == 0.0
    torch.optim.AdamW(groups, lr=1e-3)              # must be a valid AdamW config

    W, N = 10, 110
    lrs = [lr_multiplier(s, W, N) for s in range(130)]
    assert math.isclose(lrs[0], 0.1) and math.isclose(lrs[9], 1.0)
    assert math.isclose(lrs[10], 1.0)
    assert math.isclose(lrs[60], 0.55)              # halfway through decay
    assert math.isclose(lrs[110], 0.1) and math.isclose(lrs[129], 0.1)
    assert all(a <= b for a, b in zip(lrs[:10], lrs[1:10]))
    assert all(a >= b for a, b in zip(lrs[10:110], lrs[11:111]))
    print("lr curve:", [round(x, 3) for x in lrs[::10]])

    def fresh_grads(m, scale):
        m.zero_grad()
        (m(torch.randint(0, 32, (4, 8))).pow(2).mean() * scale).backward()

    params = [p for p in model.parameters() if p.requires_grad]
    for scale in (1.0, 1e3):                        # one case below max_norm, one above
        torch.manual_seed(1)
        fresh_grads(model, scale)
        saved = [p.grad.clone() for p in params]
        theirs = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        ref = [p.grad.clone() for p in params]
        for p, g in zip(params, saved):
            p.grad.copy_(g)
        mine = clip_grad_norm(params, max_norm=1.0)
        assert torch.allclose(mine, theirs, rtol=1e-5), (mine, theirs)
        for p, r in zip(params, ref):
            assert torch.allclose(p.grad, r, rtol=1e-5, atol=1e-8)
        print(f"scale {scale:g}: pre-clip norm {float(mine):.4f} ok")

    assert tokens_per_step(4, 8, 2, 1024) == 65536
    assert STEPS_FACTOR_WHEN_ACCUM_DOUBLES == 0.5
    print("exercise 3 passed")
