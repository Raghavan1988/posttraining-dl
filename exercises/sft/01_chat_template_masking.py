"""SFT exercise 1: chat templating + assistant-only label masking for MULTI-TURN data.

Single-turn masking ("everything before the response is -100") breaks on multi-turn chats:
there are several assistant turns, interleaved with user turns. The rule that generalises is
"train on every assistant turn's content + its end-of-turn token; mask everything else",
including the role headers, because at inference time the *prompt* supplies those.

Template used here (one token per special, one token per character):
    <bos> <|system|> ...text... <|end|> <|user|> ...text... <|end|> <|assistant|> ...text... <|end|> ...

Fill in every TODO, then run:  python exercises/sft/01_chat_template_masking.py
All asserts pass when you're done. Torch only, runs in < 1 s on CPU.
"""
import torch

IGNORE = -100

# ---- toy char-level tokenizer (given) ------------------------------------------------------
SPECIALS = ["<pad>", "<bos>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
CHARS = list("abcdefghijklmnopqrstuvwxyz0123456789 ?.!,'")
VOCAB = SPECIALS + CHARS
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, END = TOK["<pad>"], TOK["<bos>"], TOK["<|end|>"]
ROLE = {r: TOK[f"<|{r}|>"] for r in ("system", "user", "assistant")}


def encode(text):
    return [TOK[c] for c in text]


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


# ---- exercises -----------------------------------------------------------------------------
def apply_template(messages):
    """Render a conversation into (input_ids, labels), both python lists of equal length.

    TODO 1:
      * start with <bos>
      * for each message: role header token, encoded content, then <|end|>
      * labels == input_ids ONLY for assistant content tokens and the assistant's <|end|>;
        every other position (bos, all role headers, system/user content and their <|end|>)
        gets IGNORE.
    Why train on <|end|>? Otherwise the model never learns when to stop talking.
    """
    raise NotImplementedError("TODO 1: apply_template")


def generation_prompt(messages):
    """Ids to feed the model at inference time to get the NEXT assistant reply.

    TODO 2: render all `messages` exactly as in training (ids only), then append the
    assistant role header (the equivalent of HF's `add_generation_prompt=True`).
    The invariant tested below: the generation prompt must be an exact token-prefix of the
    training rendering of the same conversation + reply. If it isn't, you have a
    train/inference template mismatch -- a classic silent SFT bug.
    """
    raise NotImplementedError("TODO 2: generation_prompt")


def collate(examples):
    """Right-pad a list of (ids, labels) into tensors.

    TODO 3: return dict(input_ids, attention_mask, labels), each LongTensor [B, T_max].
      * input_ids padded with PAD
      * attention_mask 1 on real tokens, 0 on padding
      * labels padded with IGNORE (NOT with PAD -- PAD is a real vocab id 0 and would be learned)
    """
    raise NotImplementedError("TODO 3: collate")


def n_loss_tokens(labels):
    """TODO 4: number of positions that contribute to the causal-LM loss.

    Careful: the loss compares logits[:, t] with labels[:, t+1] (shift by one). Which label
    positions can therefore never be predicted, and does it matter here?
    """
    raise NotImplementedError("TODO 4: n_loss_tokens")


# ---- checks (do not edit) ------------------------------------------------------------------
if __name__ == "__main__":
    convo = [
        {"role": "system", "content": "be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello!"},
        {"role": "user", "content": "two times two?"},
        {"role": "assistant", "content": "4"},
    ]
    ids, labels = apply_template(convo)
    assert len(ids) == len(labels)
    assert ids[0] == BOS and labels[0] == IGNORE
    trained = decode([i for i, l in zip(ids, labels) if l != IGNORE])
    print("rendered:", decode(ids))
    print("trained :", trained)
    assert trained == "hello!<|end|>4<|end|>", trained
    assert all(l == IGNORE or l == i for i, l in zip(ids, labels))
    assert ids.count(ROLE["assistant"]) == 2
    assert all(labels[k] == IGNORE for k, t in enumerate(ids) if t in ROLE.values())

    prompt = generation_prompt(convo[:-1])
    assert ids[:len(prompt)] == prompt, "generation prompt is not a prefix of training render"
    assert prompt[-1] == ROLE["assistant"]
    # everything the model is trained on in the LAST turn comes after the generation prompt
    assert decode(ids[len(prompt):]) == "4<|end|>"

    short, _ = apply_template(convo[:3])
    batch = collate([apply_template(convo), apply_template(convo[:3])])
    B, T = batch["input_ids"].shape
    assert (B, T) == (2, len(ids))
    assert batch["attention_mask"][1].sum() == len(short)
    assert (batch["labels"][1, len(short):] == IGNORE).all()
    assert (batch["input_ids"][1, len(short):] == PAD).all()
    assert batch["labels"].dtype == torch.long

    n = n_loss_tokens(batch["labels"])
    assert n == len("hello!") + 1 + len("4") + 1 + len("hello!") + 1, n
    print(f"loss tokens in batch: {n}")
    print("exercise 1 passed")
