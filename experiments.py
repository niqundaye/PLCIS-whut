"""Small benchmark controls. Per-slot oracle is independent of DQN training."""

from environment import VEC, demo
from run import run
import numpy as np
import json
from functools import lru_cache
from copy import deepcopy


def oracle(e):
    # Retain cheapest option per (RSU,level) for each ED, exact for additive
    # per-slot costs and capacity-only coupling with frozen queue snapshots.
    env = deepcopy(e)
    choices = []
    for i in range(env.I):
        env.i = i
        env.observe()
        best = {}
        for a in np.flatnonzero(env.mask):
            j, b, z, l, w = env.actions[a]
            key = (j if l else 0, l)
            best[key] = min(best.get(key, np.inf), env.cost[a])
        choices.append(best)

    @lru_cache(None)
    def opt(i, capacity):
        if i == env.I:
            return 0.0
        vals = []
        for (j, l), cost in choices[i].items():
            if l <= capacity[j]:
                left = list(capacity)
                left[j] -= l
                vals.append(cost + opt(i + 1, tuple(left)))
        return min(vals, default=np.inf)

    return float(opt(0, (9,) * env.J))


def small(i, seed):
    e = VEC(demo(), i, 2, seed=seed)
    best = oracle(e)
    total = 0
    for _ in range(i):
        a = int(np.argmin(np.where(e.mask, e.cost, np.inf)))
        total += e.step(a)[2]["cost"]
    assert total >= best - 1e-8
    return dict(
        eds=i,
        seed=seed,
        oracle=best,
        greedy=total,
        ratio=best / total,
        gap=total / best - 1,
    )


def pareto(x):
    x = np.array(x)
    keep = np.array([not np.any(np.all(x <= r, 1) & np.any(x < r, 1)) for r in x])
    a = x[keep]
    norm = (a - a.min(0)) / np.maximum(np.ptp(a, axis=0), 1e-12)
    return np.flatnonzero(keep), int(
        np.flatnonzero(keep)[np.linalg.norm(norm, axis=1).argmin()]
    )


def sweep(name):
    grid = {
        "eds": [10, 15, 20, 25, 30],
        "rsus": [2, 4, 6, 8, 10],
        "bandwidth": [20, 25, 30, 35, 40],
        "batch": [32, 64, 128, 256],
        "lr": [0.01, 0.001, 0.0001],
        "alpha": [0.2, 0.4, 0.6, 0.8],
        "norm": [True, False],
        "phi": [0, 0.1, 0.25, 0.5, 0.75, 1, 2],
    }
    rows = []
    for x in grid[name]:
        r = run(**{name: x}, episodes=4)
        rows.append({"setting": x, **r})
    if name == "phi":
        ids, winner = pareto(
            [[r["evaluation"][k] for k in ["aid_s", "pld"]] for r in rows]
        )
        for i, r in enumerate(rows):
            r.update(front=i in ids, selected=i == winner)
    return rows


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "compare"
    if name == "compare":
        rows = [
            run(k)
            for k in "saper sa per d3qn ppo sac ali aei neur lyapunov greedy".split()
        ]
    elif name == "oracle":
        rows = [small(i, s) for i in range(2, 6) for s in range(15)]
    else:
        rows = sweep(name)
    print(json.dumps(rows, indent=2))
