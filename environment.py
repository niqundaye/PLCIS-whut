"""Scheduling reconstruction. Time in s, size Mbit, power W and cycles Gcycle."""

import numpy as np
import networkx as nx
from scipy.stats import truncnorm
from partition import dabp


def demo():
    g = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
    cuts, q = dabp(g)
    # Measured profiles should replace all of the following surrogate block costs.
    for r in cuts:
        k = len(r["local"])
        r.update(
            local_s=0.035 * k,
            generator_s=0.04 * (8 - k) / 8,
            mbit=5 - 0.45 * k,
            remaining_gc=0.32 * (8 - k),
            pld=[max(0, 0.8 - 0.08 * k - 0.075 * z) for z in range(5)],
        )
    return cuts


class VEC:
    def __init__(
        self,
        profiles,
        eds=10,
        rsus=2,
        seed=7,
        bandwidth=30,
        phi=0.5,
        trace=None,
        snr_db=None,
    ):
        self.p = profiles
        self.I, self.J = eds, rsus
        self.bw, self.phi = bandwidth, phi
        self.rng = np.random.default_rng(seed)
        self.rs = np.stack([np.linspace(2000, 3000, rsus), np.full(rsus, 2500)], 1)
        self.cap = np.linspace(20, 60, rsus)
        self.trace = trace
        self.snr_db = snr_db
        # Remove duplicate CDC actions and zero-compute remote RSU actions.
        rows = [(-1, len(profiles) - 1, 0, 0, 0)]
        for j in range(rsus):
            for b in range(len(profiles) - 1):
                for z in range(5):
                    rows.extend((j, b, z, l, int(l == 0)) for l in range(10))
        self.actions = np.asarray(rows)
        self.j, self.b, self.z, self.l, self.w = self.actions.T
        self.cpu = self.l * self.cap[self.j] / 9
        for name in ["local_s", "mbit", "generator_s", "remaining_gc"]:
            setattr(self, name, np.array([p[name] for p in profiles])[self.b])
        self.pld = np.array([p["pld"] for p in profiles])[self.b, self.z]
        self.pld[0] = 0
        self.reset()

    def reset(self):
        self.tick = self.i = 0
        self.xy = self.rs[np.arange(self.I) % self.J] + self.rng.uniform(
            -210, 210, (self.I, 2)
        )
        self.speed = truncnorm.rvs(
            -7 / 3, 8 / 3, loc=12, scale=3, size=self.I, random_state=self.rng
        )
        self.v = np.stack([self.speed, np.zeros(self.I)], 1)
        self.slot()
        return self.observe()

    def slot(self):
        if self.trace is not None:
            self.xy = self.trace[self.tick]
            self.v = self.trace[self.tick + 1] - self.xy
        self.free = self.cap.copy()
        self.ready = self.rng.uniform(0, 0.09, self.J)
        self.cdc = self.rng.uniform(0.01, 0.08)
        dist = lambda x: np.sqrt(((x[:, None] - self.rs) ** 2).sum(2) + 64)
        d = dist(self.xy)
        self.cover = np.maximum(d, dist(self.xy + self.v)) <= 500
        self.rate = self.bw * np.log2(
            1 + self.rng.exponential(1, d.shape) * d ** (-3) / 1e-11
        )

        if self.snr_db is not None:
            self.rate.fill(self.bw * np.log2(1 + 10 ** (self.snr_db / 10)))

    def observe(self):
        i = self.i
        self.state = np.r_[
            self.xy[i],
            self.v[i],
            self.rate[i],
            self.free,
            self.ready,
            self.cdc,
            i / self.I,
        ].astype("f")
        j = self.j
        up = self.mbit / np.maximum(1e-9, self.rate[i, j])
        arrival = self.local_s + self.generator_s + up
        tail = np.where(
            self.w,
            self.mbit / 100 + self.cdc + self.remaining_gc / 100,
            np.maximum(0, self.ready[j] - arrival)
            + self.remaining_gc / np.maximum(1e-8, self.cpu),
        )
        self.delay = arrival + tail + 0.001
        self.delay[0] = self.local_s[0]
        self.energy = 2 * self.local_s + 5 * self.generator_s + up
        self.energy[0] = 2 * self.local_s[0]
        ok = self.cover[i, j] & (self.cpu <= self.free[j] + 1e-8) & (up <= 20)
        ok[0] = True  # standalone local fallback, explicit relaxation of association
        self.mask = ok & (self.delay <= 0.4) & (self.energy <= 50)
        self.cost = self.delay / 2 + self.phi * self.pld
        return self.state.copy(), self.mask.copy()

    def step(self, a):
        if a is None:
            if self.mask.any():
                raise ValueError("drop only when no feasible action")
            info = dict(completed=0, cost=1.0, delay=None, energy=None, pld=None)
        else:
            if not self.mask[a]:
                raise ValueError("infeasible action")
            if a != 0:
                self.free[self.j[a]] -= self.cpu[a]
            info = dict(
                completed=1,
                cost=float(self.cost[a]),
                delay=float(self.delay[a]),
                energy=float(self.energy[a]),
                pld=float(self.pld[a]),
            )
        self.i += 1
        if self.i == self.I:
            self.i = 0
            self.tick += 1
            self.xy = self.xy + self.v
            self.slot()
        return self.observe(), -info["cost"], info
