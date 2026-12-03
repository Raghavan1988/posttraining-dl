"""REINFORCE (Williams, 1992) from scratch on a tiny autoregressive LM.

Policy gradient: grad J = E[ sum_t grad log pi(a_t | s_t) * G_t ].
Environment: the policy writes T tokens after BOS; each token earns a per-step reward
(+1 for token 3, -1 for token 0, 0 otherwise), so the optimum is "3 3 3 ... 3".
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
V, T, H, BOS = 6, 8, 32, 5              # vocab (BOS is never sampled), episode length, hidden size


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(V, H)
        self.rnn = torch.nn.GRU(H, H, batch_first=True)
        self.head = torch.nn.Linear(H, BOS)  # only real tokens are actions

    def forward(self, x):                   # x: [B, L] -> logits [B, L, BOS]
        h, _ = self.rnn(self.emb(x))
        return self.head(h)


def step_rewards(actions):                  # actions: [B, T] -> per-step rewards [B, T]
    return (actions == 3).float() - (actions == 0).float()


@torch.no_grad()
def rollout(policy, B):
    x = torch.full((B, 1), BOS)
    for _ in range(T):
        nxt = torch.distributions.Categorical(logits=policy(x)[:, -1]).sample()
        x = torch.cat([x, nxt[:, None]], 1)
    return x                                # [B, T+1], x[:, 0] == BOS


def log_probs(policy, x):                   # log pi(a_t | s_t) for every sampled action: [B, T]
    return F.log_softmax(policy(x[:, :-1]), -1).gather(-1, x[:, 1:, None]).squeeze(-1)


def episode_returns(r):                    # vanilla: every action is credited with the full return
    return r.sum(1, keepdim=True).expand_as(r)


def reinforce_loss(logp, weights):          # surrogate whose gradient is the policy gradient
    return -(logp * weights.detach()).sum(1).mean()


def train(steps=200, B=32, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    pol = Policy()
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    hist = []
    for step in range(steps):
        x = rollout(pol, B)
        r = step_rewards(x[:, 1:])
        loss = reinforce_loss(log_probs(pol, x), episode_returns(r))
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(r.sum(1).mean().item())
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:3d}  mean return {hist[-1]:+.2f}")
    return pol, hist


if __name__ == "__main__":
    pol, hist = train()
    print("greedy-ish sample", rollout(pol, 4)[:, 1:].tolist())
