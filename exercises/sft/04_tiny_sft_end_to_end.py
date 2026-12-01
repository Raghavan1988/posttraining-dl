"""SFT exercise 4: SFT a tiny transformer end to end, then decode and evaluate it.

Task: the user sends a string of letters, the assistant replies with it REVERSED.
    <bos> <|user|> abcd <|end|> <|assistant|> dcba <|end|>
The model (given) is a 2-layer causal transformer trained from scratch, so it only knows
what SFT teaches it. You write the parts that make it SFT:
  1. building a masked training example
  2. one training step (masked loss, clipping, optimiser step)
  3. greedy decoding that stops at <|end|>
  4. response-only perplexity

Fill in every TODO, then run:  python exercises/sft/04_tiny_sft_end_to_end.py
Takes ~30 s on a GPU, a few minutes on CPU. Target: >= 90% exact match on held-out strings.
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100
SPECIALS = ["<pad>", "<bos>", "<|user|>", "<|assistant|>", "<|end|>"]
LETTERS = list("abcdefgh")
VOCAB = SPECIALS + LETTERS
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, USER, ASSISTANT, END = (TOK[s] for s in SPECIALS)
MAX_T = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encode(s):
    return [TOK[c] for c in s]


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


class TinyGPT(nn.Module):
    """Given. Pre-LN causal transformer with learned positions."""

    def __init__(self, d=128, n_layers=2, n_heads=4):
        super().__init__()
        self.tok = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(MAX_T, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB))

    def forward(self, ids, attention_mask=None):
        T = ids.size(1)
        h = self.tok(ids) + self.pos(torch.arange(T, device=ids.device))
        causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).triu(1)  # True = blocked
        pad = None if attention_mask is None else attention_mask == 0
        h = self.blocks(h, mask=causal, src_key_padding_mask=pad, is_causal=True)
        return self.head(self.ln(h))


def random_string(rng):
    return "".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 8)))


# ---- exercises -----------------------------------------------------------------------------
def make_example(prompt, response):
    """TODO 1: return (ids, labels) python lists for one conversation turn:
        <bos> <|user|> prompt <|end|> <|assistant|> response <|end|>
    Only the response letters and the final <|end|> are trained.
    """
    raise NotImplementedError("TODO 1: make_example")


def collate(examples):
    """Given: right-pad to the longest example."""
    T = max(len(i) for i, _ in examples)
    ids = torch.full((len(examples), T), PAD)
    lab = torch.full((len(examples), T), IGNORE)
    for b, (i, l) in enumerate(examples):
        ids[b, :len(i)], lab[b, :len(l)] = torch.tensor(i), torch.tensor(l)
    return ids.to(DEVICE), (ids != PAD).long().to(DEVICE), lab.to(DEVICE)


def train_step(model, opt, batch, max_grad_norm=1.0):
    """TODO 2: one optimiser step on a batch (ids, attention_mask, labels).
    Causal shift, token-mean CE ignoring IGNORE, zero grads, backward, clip to
    max_grad_norm, step. Return the loss as a python float.
    """
    raise NotImplementedError("TODO 2: train_step")


@torch.no_grad()
def greedy_generate(model, prompt_ids, max_new_tokens=12):
    """TODO 3: greedy decoding for a SINGLE prompt (python list of ids, ending with the
    <|assistant|> header). Repeatedly run the model on the full sequence so far, append the
    argmax of the LAST position's logits. Stop after emitting <|end|> (don't include it in
    the return value) or after max_new_tokens. Return only the newly generated ids.
    (No KV cache needed -- sequences are tiny.)
    """
    raise NotImplementedError("TODO 3: greedy_generate")


@torch.no_grad()
def response_perplexity(model, batch):
    """TODO 4: exp(token-mean NLL over response tokens only) for a batch."""
    raise NotImplementedError("TODO 4: response_perplexity")


# ---- checks (do not edit) ------------------------------------------------------------------
if __name__ == "__main__":
    ids, labels = make_example("abc", "cba")
    assert decode(ids) == "<bos><|user|>abc<|end|><|assistant|>cba<|end|>", decode(ids)
    assert decode([i for i, l in zip(ids, labels) if l != IGNORE]) == "cba<|end|>"

    random.seed(0)
    torch.manual_seed(0)
    rng = random.Random(0)
    held_out = {random_string(rng) for _ in range(200)}
    model = TinyGPT().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    def batch_of(n):
        xs = []
        while len(xs) < n:
            s = random_string(rng)
            if s not in held_out:                       # never train on eval strings
                xs.append(make_example(s, s[::-1]))
        return collate(xs)

    eval_batch = collate([make_example(s, s[::-1]) for s in sorted(held_out)])
    ppl0 = response_perplexity(model, eval_batch)
    for step in range(1500):
        loss = train_step(model, opt, batch_of(64))
        if step % 300 == 0:
            print(f"step {step:4d}  loss {loss:.4f}")
    ppl = response_perplexity(model, eval_batch)
    print(f"held-out response perplexity: {ppl0:.2f} -> {ppl:.3f}")
    assert ppl0 > 3 and ppl < 1.2

    model.eval()
    correct = 0
    for s in sorted(held_out):
        prompt = [BOS, USER] + encode(s) + [END, ASSISTANT]
        out = decode(greedy_generate(model, prompt))
        correct += out == s[::-1]
    acc = correct / len(held_out)
    for s in sorted(held_out)[:3]:
        print(f"  {s!r:12} -> {decode(greedy_generate(model, [BOS, USER] + encode(s) + [END, ASSISTANT]))!r}")
    print(f"held-out exact match: {acc:.1%}")
    assert acc >= 0.9
    print("exercise 4 passed")
