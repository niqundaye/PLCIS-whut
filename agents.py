import torch as t
from torch import nn
import numpy as np
from copy import deepcopy
from collections import deque


class Q(nn.Module):
    def __init__(self, d, a):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
        )
        self.adv = nn.Linear(64, a)
        self.val = nn.Linear(64, 1)

    def forward(self, x):
        h = self.body(x)
        u = self.adv(h)
        return self.val(h) + u - u.mean(-1, keepdim=True)


def masked(q, m):
    return q.masked_fill(~m, -1e30)


class Agent:
    def __init__(self, d, a, kind="saper", batch=128, lr=0.001, alpha=0.6):
        self.kind = kind
        self.net = Q(d, a)
        self.target = deepcopy(self.net)
        self.batch = batch
        self.alpha = alpha if kind in ["saper", "per"] else 0.0
        self.opt = t.optim.Adam(self.net.parameters(), lr=lr)
        self.mem = deque(maxlen=3000)
        self.pr = deque(maxlen=3000)
        self.k = 0

    @t.no_grad()
    def act(self, s, m, temp):
        if not m.any():
            return None
        q = masked(self.net(t.tensor(s)), t.tensor(m))
        if temp and self.kind in ["saper", "sa"]:
            return int(t.distributions.Categorical(logits=q / temp).sample())
        if temp and np.random.rand() < temp:
            return int(np.random.choice(np.flatnonzero(m)))
        return int(q.argmax())

    def update(self, s, a, r, ns, nm, done):
        if a is None:
            return
        self.mem.append((s, a, r, ns, nm, done))
        self.pr.append(max(self.pr, default=1.0))
        if len(self.mem) < self.batch:
            return
        prob = np.array(self.pr) ** self.alpha
        prob /= prob.sum()
        idx = np.random.choice(len(prob), self.batch, p=prob)
        s, a, r, ns, m, end = [
            t.tensor(np.array(v)) for v in zip(*(self.mem[i] for i in idx))
        ]
        rows = t.arange(self.batch)
        with t.no_grad():
            choose = masked(self.net(ns), m).argmax(1)
            y = r.float() + 0.9 * (~end & m.any(1)) * self.target(ns)[rows, choose]
            w = t.tensor((len(prob) * prob[idx]) ** (-0.4), dtype=t.float32)
        loss = ((self.net(s)[rows, a] - y).square() * w / w.max()).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with t.no_grad():
            for i, e in zip(idx, (self.net(s)[rows, a] - y).abs()):
                self.pr[i] = float(e) + 1e-6
        self.k += 1
        if self.k % 10 == 0:
            self.target.load_state_dict(self.net.state_dict())


# Discrete SAC and clipped PPO controls using the same mask. No method-specific
# compression, cold-start model, or early exits from other papers.
class Actor:
    def __init__(self, d, a, kind, batch=128, lr=0.001, **kw):
        self.kind, self.batch = kind, batch
        self.pi = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, a))
        self.opt = t.optim.Adam(self.pi.parameters(), lr=lr)
        self.mem = deque(maxlen=3000)
        self.v = (
            nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
            if kind == "ppo"
            else nn.ModuleList([Q(d, a), Q(d, a)])
        )
        self.target = deepcopy(self.v)
        self.vo = t.optim.Adam(self.v.parameters(), lr=lr)

    def dist(self, s, m):
        return t.distributions.Categorical(logits=masked(self.pi(s), m))

    @t.no_grad()
    def act(self, s, m, temp):
        if not m.any():
            return None
        self.mask = m
        p = self.dist(t.tensor(s), t.tensor(m))
        return int(p.sample() if temp else p.probs.argmax())

    def update(self, s, a, r, ns, nm, done):
        if a is None:
            return
        self.mem.append((s, self.mask, a, r, ns, nm, done))
        ppo = self.kind == "ppo"
        if len(self.mem) < self.batch and not (ppo and done):
            return
        idx = (
            range(len(self.mem)) if ppo else np.random.choice(len(self.mem), self.batch)
        )
        s, m, a, r, ns, nm, done = [
            t.tensor(np.array(x)) for x in zip(*(self.mem[i] for i in idx))
        ]
        disc = 0.9 * (~done & nm.any(1))
        if ppo:
            self.mem.clear()
            with t.no_grad():
                old = self.dist(s, m).log_prob(a)
                y = r.float() + disc * self.v(ns).flatten()
                adv = y - self.v(s).flatten()
            for _ in range(4):
                ratio = (self.dist(s, m).log_prob(a) - old).exp()
                self.fit(
                    -t.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean(),
                    (self.v(s).flatten() - y).square().mean(),
                )
        else:

            def softvalue(x, mask, nets):
                p = self.dist(x, mask)
                q = t.minimum(*(f(x).detach() for f in nets))
                return (p.probs * (q - 0.05 * p.logits)).sum(-1)

            with t.no_grad():
                y = r.float() + disc * softvalue(ns, nm, self.target)
            self.fit(
                -softvalue(s, m, self.v).mean(),
                sum(
                    (f(s).gather(1, a[:, None]).flatten() - y).square().mean()
                    for f in self.v
                ),
            )
            with t.no_grad():
                for p, v in zip(self.target.parameters(), self.v.parameters()):
                    p.lerp_(v, 0.01)

    def fit(self, policy, value):
        for loss, opt in [(policy, self.opt), (value, self.vo)]:
            opt.zero_grad()
            loss.backward()
            opt.step()
