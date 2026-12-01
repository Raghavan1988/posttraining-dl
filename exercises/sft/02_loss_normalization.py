"""SFT exercise 2: how the SFT loss is normalised -- and the gradient-accumulation bug.

With completion-only loss, sequences contribute different numbers of tokens. "Mean loss"
is therefore ambiguous:
  * token-mean    : sum of NLL over all response tokens in the batch / #response tokens
  * sequence-mean : average each sequence's token-mean, then average over sequences
And gradient accumulation adds a trap: averaging per-micro-batch token-means is NOT the same
as the token-mean over the whole effective batch (this was a real bug in HF Trainer, fixed
in late 2024). You'll reproduce it and fix it.

Fill in every TODO, then run:  python exercises/sft/02_loss_normalization.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100
V, D = 11, 8


class TinyLM(nn.Module):
    """Bag-of-nothing LM: logits depend only on the current token. Enough to test losses."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.head = nn.Linear(D, V)

    def forward(self, ids):
        return self.head(self.emb(ids))


def nll_sum(logits, labels):
    """TODO 1: causal-LM loss as a SUM over contributing tokens, plus the token count.

    logits [B, T, V], labels [B, T] (IGNORE where masked). Position t predicts label t+1.
    Return (loss_sum: scalar tensor, n_tokens: int).
    """
    raise NotImplementedError("TODO 1: nll_sum")


def sequence_mean_loss(logits, labels):
    """TODO 2: per-sequence token-mean, then mean over sequences (skip nothing; every
    sequence here has >= 1 response token)."""
    raise NotImplementedError("TODO 2: sequence_mean_loss")


# TODO 3 (quiz): under TOKEN-mean, does a sequence with a long response get more, less or the
# same total weight in the gradient as one with a short response?  "more" | "less" | "same"
LONG_RESPONSE_WEIGHT_UNDER_TOKEN_MEAN = None


def accumulate_naive(model, micro_batches):
    """Given: what most hand-written loops do. Mean per micro-batch, divide by #micro-batches."""
    model.zero_grad()
    for ids, labels in micro_batches:
        s, n = nll_sum(model(ids), labels)
        (s / n / len(micro_batches)).backward()


def accumulate_correct(model, micro_batches):
    """TODO 4: accumulate gradients so they EXACTLY equal the gradient of the token-mean loss
    over the union of all micro-batches (as if it were one big batch).
    Hint: you are allowed to look at all labels before doing any backward pass.
    """
    raise NotImplementedError("TODO 4: accumulate_correct")


# ---- checks (do not edit) ------------------------------------------------------------------
def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()]).clone()


def make_batch(prompt_lens, total_lens, T):
    g = torch.Generator().manual_seed(sum(total_lens))
    ids = torch.randint(1, V, (len(total_lens), T), generator=g)
    labels = ids.clone()
    for b, (p, t) in enumerate(zip(prompt_lens, total_lens)):
        labels[b, :p] = IGNORE
        labels[b, t:] = IGNORE
        ids[b, t:] = 0
    return ids, labels


if __name__ == "__main__":
    torch.manual_seed(0)
    model = TinyLM()
    ids, labels = make_batch([2, 3], [4, 12], T=12)
    with torch.no_grad():
        logits = model(ids)

    s, n = nll_sum(logits, labels)
    assert n == (4 - 2) + (12 - 3), n
    ref = F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1),
                          ignore_index=IGNORE)
    assert torch.allclose(s / n, ref), "token-mean should match F.cross_entropy default"

    seq = sequence_mean_loss(logits, labels)
    print(f"token-mean {(s / n).item():.4f}  vs  sequence-mean {seq.item():.4f}")
    assert not torch.allclose(seq, s / n)
    assert LONG_RESPONSE_WEIGHT_UNDER_TOKEN_MEAN == "more"

    # gradient accumulation: one micro-batch with a short response, one with a long one
    mb1 = make_batch([3], [5], T=16)
    mb2 = make_batch([2], [16], T=16)
    full = (torch.cat([mb1[0], mb2[0]]), torch.cat([mb1[1], mb2[1]]))

    model.zero_grad()
    fs, fn = nll_sum(model(full[0]), full[1])
    (fs / fn).backward()
    g_full = grads(model)

    accumulate_naive(model, [mb1, mb2])
    g_naive = grads(model)
    accumulate_correct(model, [mb1, mb2])
    g_fixed = grads(model)

    err_naive = (g_naive - g_full).abs().max().item()
    err_fixed = (g_fixed - g_full).abs().max().item()
    print(f"max grad error  naive: {err_naive:.2e}   fixed: {err_fixed:.2e}")
    assert err_naive > 1e-3, "naive accumulation should NOT match here"
    assert err_fixed < 1e-6, "your accumulation should match the full batch exactly"
    print("exercise 2 passed")
