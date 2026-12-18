import unittest, itertools, numpy as np, networkx as nx, torch as t
from partition import blocks, dabp
from environment import VEC, demo
from experiments import small, pareto, oracle
from metrics import map_at, cost, leakage
from agents import Agent
from privacy import kl


class Checks(unittest.TestCase):
    def test_closure(self):
        for seed in range(16):
            g = nx.gnp_random_graph(6, 0.35, seed, directed=True)
            g.remove_edges_from([(a, b) for a, b in g.edges if a >= b])
            expected = set()
            for flags in itertools.product([0, 1], repeat=len(g)):
                if all(flags[v] <= flags[u] for u, v in g.edges):
                    expected.add(frozenset(i for i, f in enumerate(flags) if f))
            self.assertEqual(expected, {frozenset(r["local"]) for r in dabp(g)[0]})

    def test_groups(self):
        g = nx.DiGraph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)])
        h, groups = blocks(g)
        self.assertIn([1, 2, 3, 4], groups)
        self.assertEqual(len(h), 3)

    def test_mask(self):
        e = VEC(demo())
        for _ in range(100):
            a = np.flatnonzero(e.mask)[-1]
            self.assertLessEqual(e.delay[a], 0.4)
            if e.w[a]:
                self.assertEqual(e.cpu[a], 0)
            e.step(a)
            self.assertTrue((e.free >= -1e-8).all())
        e.cover[:] = False
        e.observe()
        self.assertEqual(e.mask.sum(), 1)
        with self.assertRaises(ValueError):
            e.step(1)

    def test_oracle(self):
        e = VEC(demo(), 2, 1)
        e.cover[:] = True
        e.observe()
        best = oracle(e)
        c, m, l = [], [], []
        for i in range(2):
            e.i = i
            e.observe()
            c.append(e.cost[e.mask])
            l.append(e.l[e.mask])
        brute = np.min(
            np.where(l[0][:, None] + l[1] <= 9, c[0][:, None] + c[1], np.inf)
        )
        self.assertAlmostEqual(best, brute)

    def test_kl(self):
        a = t.randn(10, 3)
        self.assertAlmostEqual(kl(a, a).item(), 0)
        self.assertEqual(cost(0, kl(a, -a).item()), 0)

    def test_update(self):
        a = Agent(2, 3, batch=2)
        for _ in range(12):
            s = np.ones(2, dtype="f")
            self.assertEqual(a.act(s, np.array([False, True, False]), 1), 1)
            a.update(s, 1, -0.1, s, np.zeros(3, dtype=bool), False)
        self.assertEqual(a.k, 11)
        self.assertTrue(all(t.isfinite(p).all() for p in a.net.parameters()))

    def test_metrics(self):
        self.assertEqual(leakage([1, 2], [1, 1]), 0.5)
        self.assertEqual(map_at([[1, 1, 0, 0, 3, 3]], [[1, 1, 0, 0, 3, 3, 0.9]]), 1)
        self.assertEqual(map_at([[1, 1, 0, 0, 3, 3]], []), 0)
        self.assertEqual(pareto([[2, 2], [1, 1]])[1], 1)


if __name__ == "__main__":
    unittest.main()
