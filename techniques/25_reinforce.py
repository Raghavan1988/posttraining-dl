"""REINFORCE (Williams, 1992) from scratch on a tiny autoregressive LM.

Policy gradient: grad J = E[ sum_t grad log pi(a_t | s_t) * G_t ].
Environment: the policy writes T tokens after BOS; each token earns a per-step reward
(+1 for token 3, -1 for token 0, 0 otherwise), so the optimum is "3 3 3 ... 3".

Built up in layers, each switchable in train():
  * vanilla: weight every log-prob by the whole-episode return
  * reward-to-go: weight a_t only by rewards from t onward (discounted by gamma)
  * baseline: subtract a running mean of G_t (unbiased, lowers variance)
  * whitening: normalize advantages per batch
  * entropy bonus: keeps the policy from collapsing too early
A Monte-Carlo check confirms the score-function estimator matches the exact gradient on a bandit.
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


def log_probs(policy, x, with_entropy=False):  # log pi(a_t | s_t) for every sampled action: [B, T]
    logp_all = F.log_softmax(policy(x[:, :-1]), -1)
    lp = logp_all.gather(-1, x[:, 1:, None]).squeeze(-1)
    if with_entropy:
        return lp, -(logp_all.exp() * logp_all).sum(-1)   # per-step entropy [B, T]
    return lp


def episode_returns(r):                    # vanilla: every action is credited with the full return
    return r.sum(1, keepdim=True).expand_as(r)


def reward_to_go(r, gamma=1.0):           # G_t = sum_{k>=t} gamma^(k-t) r_k: actions can't affect past rewards
    G = torch.zeros_like(r)
    running = torch.zeros(r.shape[0])
    for t in reversed(range(r.shape[1])):
        running = r[:, t] + gamma * running
        G[:, t] = running
    return G


class EMABaseline:                         # b_t: running mean of G_t, independent of the current action -> unbiased
    def __init__(self, decay=0.9):
        self.decay, self.b = decay, None

    def __call__(self, G):                  # returns advantages A_t = G_t - b_t, then updates b
        mean = G.mean(0)
        b = mean if self.b is None else self.b
        self.b = mean if self.b is None else self.decay * self.b + (1 - self.decay) * mean
        return G - b


def reinforce_loss(logp, weights, entropy=None, ent_coef=0.0):  # surrogate whose gradient is the policy gradient
    loss = -(logp * weights.detach()).sum(1).mean()
    if entropy is not None and ent_coef > 0:
        loss = loss - ent_coef * entropy.sum(1).mean()  # entropy bonus keeps exploration alive
    return loss


def train(steps=200, B=32, lr=2e-3, seed=0, rtg=True, gamma=1.0, baseline=True, whiten=False, ent_coef=0.0, verbose=True):
    torch.manual_seed(seed)
    pol = Policy()
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    base, hist = EMABaseline(), []
    for step in range(steps):
        x = rollout(pol, B)
        r = step_rewards(x[:, 1:])
        A = reward_to_go(r, gamma) if rtg else episode_returns(r)
        if baseline:
            A = base(A)
        if whiten:
            A = (A - A.mean()) / (A.std() + 1e-8)
        logp, ent = log_probs(pol, x, with_entropy=True)
        loss = reinforce_loss(logp, A, ent, ent_coef)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(r.sum(1).mean().item())
        if verbose and (step % 50 == 0 or step == steps - 1):
            print(f"step {step:3d}  mean return {hist[-1]:+.2f}  entropy/step {ent.mean().item():.3f}")
    return pol, hist


def check_score_function_estimator(n=200_000):
    """Single-step bandit: Monte-Carlo E[r(a) grad log pi(a)] must match the exact gradient of E[r]."""
    torch.manual_seed(0)
    logits = torch.randn(5, requires_grad=True)
    rew = torch.tensor([0.0, 0.2, 1.0, 0.1, -0.5])
    exact = torch.autograd.grad((logits.softmax(0) * rew).sum(), logits)[0]
    dist = torch.distributions.Categorical(logits=logits)
    a = dist.sample((n,))
    est = torch.autograd.grad((rew[a] * dist.log_prob(a)).mean(), logits)[0]
    print("exact grad   ", [round(g, 3) for g in exact.tolist()])
    print("REINFORCE est", [round(g, 3) for g in est.tolist()])
    assert torch.allclose(exact, est, atol=2e-3)


if __name__ == "__main__":
    check_score_function_estimator()
    r = torch.tensor([[1.0, 0.0, -1.0, 1.0]])
    print("rewards", r.tolist(), "-> reward-to-go (gamma=0.9)",
          [round(g, 3) for g in reward_to_go(r, 0.9)[0].tolist()])
    pol, hist = train(ent_coef=0.01)
    print("greedy-ish sample", rollout(pol, 4)[:, 1:].tolist())
    assert sum(hist[-20:]) / 20 > 7.5, "policy should learn to emit token 3 almost always"

    # Ablation: mean return over the first 40 updates (learning speed), averaged over seeds.
    results = {}
    for name, kw in [("vanilla", dict(rtg=False, baseline=False)),
                     ("reward-to-go", dict(baseline=False)),
                     ("rtg + baseline", dict()),
                     ("rtg + baseline + whiten", dict(whiten=True))]:
        early = sum(sum(train(steps=40, seed=s, verbose=False, **kw)[1]) / 40 for s in range(3)) / 3
        print(f"{name:24s} early mean return {early:+.2f}")
        results[name] = early
    assert results["rtg + baseline"] > results["vanilla"], "variance reduction should speed up learning"
