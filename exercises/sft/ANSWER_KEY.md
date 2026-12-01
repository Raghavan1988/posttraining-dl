# SFT exercises — answer key

Spoilers. Each block is the code that replaces the matching `NotImplementedError` / `None` in `exercises/sft/`.

## `01_chat_template_masking.py`

### TODO 1: apply_template

```python
ids, labels = [BOS], [IGNORE]
for m in messages:
    body = encode(m["content"]) + [END]
    ids += [ROLE[m["role"]]] + body
    if m["role"] == "assistant":
        labels += [IGNORE] + body
    else:
        labels += [IGNORE] * (1 + len(body))
return ids, labels
```

### TODO 2: generation_prompt

```python
ids, _ = apply_template(messages)
return ids + [ROLE["assistant"]]
```

### TODO 3: collate

```python
T = max(len(i) for i, _ in examples)
B = len(examples)
input_ids = torch.full((B, T), PAD, dtype=torch.long)
labels = torch.full((B, T), IGNORE, dtype=torch.long)
attn = torch.zeros((B, T), dtype=torch.long)
for b, (i, l) in enumerate(examples):
    input_ids[b, :len(i)] = torch.tensor(i)
    labels[b, :len(l)] = torch.tensor(l)
    attn[b, :len(i)] = 1
return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}
```

### TODO 4: n_loss_tokens

```python
return int((labels[:, 1:] != IGNORE).sum())
```

## `02_loss_normalization.py`

### TODO 1: nll_sum

```python
lg = logits[:, :-1].reshape(-1, logits.size(-1))
lb = labels[:, 1:].reshape(-1)
loss = F.cross_entropy(lg, lb, ignore_index=IGNORE, reduction="sum")
return loss, int((lb != IGNORE).sum())
```

### TODO 2: sequence_mean_loss

```python
per = []
for b in range(logits.size(0)):
    s, n = nll_sum(logits[b:b + 1], labels[b:b + 1])
    per.append(s / n)
return torch.stack(per).mean()
```

### Quiz: `LONG_RESPONSE_WEIGHT_UNDER_TOKEN_MEAN`

```python
LONG_RESPONSE_WEIGHT_UNDER_TOKEN_MEAN = "more"
```

### TODO 4: accumulate_correct

```python
model.zero_grad()
total = sum(int((lb[:, 1:] != IGNORE).sum()) for _, lb in micro_batches)
for ids, labels in micro_batches:
    s, _ = nll_sum(model(ids), labels)
    (s / total).backward()
```

## `03_optimizer_and_schedule.py`

### TODO 1: param_groups

```python
decay, no_decay = [], []
for p in model.parameters():
    if not p.requires_grad:
        continue
    (decay if p.ndim >= 2 else no_decay).append(p)
return [{"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0}]
```

### TODO 2: lr_multiplier

```python
if step < warmup_steps:
    return (step + 1) / warmup_steps
progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
```

### TODO 3: clip_grad_norm

```python
grads = [p.grad for p in params if p.grad is not None]
total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
coef = max_norm / (total + 1e-6)
if coef < 1:
    for g in grads:
        g.mul_(coef)
return total
```

### TODO 4: tokens_per_step

```python
return micro_batch_size * grad_accum_steps * world_size * seq_len
```

### Quiz: `STEPS_FACTOR_WHEN_ACCUM_DOUBLES`

```python
STEPS_FACTOR_WHEN_ACCUM_DOUBLES = 0.5
```

## `04_tiny_sft_end_to_end.py`

### TODO 1: make_example

```python
prefix = [BOS, USER] + encode(prompt) + [END, ASSISTANT]
target = encode(response) + [END]
return prefix + target, [IGNORE] * len(prefix) + target
```

### TODO 2: train_step

```python
ids, attn, labels = batch
logits = model(ids, attn)
loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                       labels[:, 1:].reshape(-1), ignore_index=IGNORE)
opt.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
opt.step()
return loss.item()
```

### TODO 3: greedy_generate

```python
seq = list(prompt_ids)
out = []
for _ in range(max_new_tokens):
    logits = model(torch.tensor([seq], device=DEVICE))
    nxt = int(logits[0, -1].argmax())
    if nxt == END:
        break
    out.append(nxt)
    seq.append(nxt)
return out
```

### TODO 4: response_perplexity

```python
ids, attn, labels = batch
logits = model(ids, attn)
nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                      labels[:, 1:].reshape(-1), ignore_index=IGNORE)
return float(nll.exp())
```
