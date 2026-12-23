import tempfile
from pathlib import Path
import unittest
import numpy as np
import tensorflow as tf
from .agents import Agent, targets
from .privacy import fit, protect, protect_selected, kl
from .measure import benchmark
from .run import run


class Checks(unittest.TestCase):
    def test_masked_double_q(self):
        def online(s):
            return tf.constant([[100.0, 4.0, 5.0]] * 3)

        def slow(s):
            return tf.constant([[50.0, 20.0, 10.0]] * 3)

        mask = np.array([[False, True, True], [False] * 3, [True] * 3])
        y = targets(online, slow, None, mask, tf.ones(3), [False, False, True])
        np.testing.assert_allclose(y.numpy(), [10.0, 1.0, 1.0])

    def test_priority_and_sync(self):
        agent = Agent(2, 3, batch=2)
        s = np.ones(2, dtype="f")
        self.assertIsNone(agent.act(s, np.zeros(3, bool), 1.0))
        for _ in range(11):
            a = agent.act(s, np.array([False, True, False]), 1.0)
            self.assertEqual(a, 1)
            agent.update(s, a, 0.2, s, np.zeros(3, bool), False)
        self.assertEqual(agent.k, 10)
        self.assertTrue(all(np.isfinite(agent.pr)))
        for u, v in zip(agent.net.get_weights(), agent.target.get_weights()):
            np.testing.assert_array_equal(u, v)

    def test_sequential_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "q.h5")
            a = run(eds=30, rsus=2, slots=1, batch=16, save=path)
            b = run(eds=10, rsus=2, slots=1, episodes=0, load=path)
        self.assertEqual(a["updates"], 15)
        self.assertEqual((a["decisions"], b["decisions"]), (30, 10))
        self.assertEqual(a["network_outputs"], b["network_outputs"])
        self.assertEqual(a["state_dim"], b["state_dim"])

    def test_generator_weights_and_energy(self):
        x = tf.random.normal((2, 8, 8, 3))
        tail = lambda t: tf.reduce_mean(t, axis=[1, 2])
        self.assertAlmostEqual(float(kl(tail(x), tail(x))), 0)
        g = fit(x, tail, epochs=1)
        self.assertEqual(protect(g, x, 0.1).shape, x.shape)
        with tempfile.TemporaryDirectory() as tmp:
            ir, path, sensor = [
                str(Path(tmp) / f) for f in ("ir.npy", "g.h5", "sensor")
            ]
            np.save(ir, x.numpy())
            g.save_weights(path)
            result = benchmark(ir=ir, weights=path, count=2)
            self.assertIsNone(result["rail_mj_per_call"])
            self.assertEqual(result["output_shape"], [2, 8, 8, 3])
            Path(sensor).write_text("500000")
            self.assertGreater(benchmark(rail=sensor, count=2)["rail_mj_per_call"], 0)
            Path(sensor).write_text("-1")
            with self.assertRaises(ValueError):
                benchmark(rail=sensor, count=1)

    def test_selected_generator(self):
        x = tf.ones((1, 2, 2, 1))
        record = dict(completed=1, boundary=2, noise_index=0, sigma=0.0)
        out = protect_selected({2: lambda v: v[..., :1]}, x, record)
        np.testing.assert_allclose(out.numpy(), 2.0)
        record["sigma"] = None
        with self.assertRaises(ValueError):
            protect_selected({}, x, record)

    def test_strict_run(self):
        import json
        from environment import demo

        with self.assertRaises(ValueError):
            run(strict=True)
        with tempfile.TemporaryDirectory() as d:
            rows = demo()
            for row in rows[:-1]:
                row["noise_levels"] = [0.01, 0.03, 0.07, 0.1, 0.15]
            profiles = Path(d) / "profiles.json"
            profiles.write_text(json.dumps(rows))
            output = Path(d) / "decisions.jsonl"
            result = run(
                strict=True,
                profiles=str(profiles),
                decisions_out=str(output),
                eds=2,
                slots=2,
                eval_slots=3,
                batch=2,
            )
            self.assertEqual(result["updates"], 3)
            self.assertEqual(len(output.read_text().splitlines()), 6)

    def test_complete_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "model.h5")
            model = tf.keras.Sequential(
                [tf.keras.layers.GlobalAveragePooling2D(input_shape=(8, 8, 3))]
            )
            model.save(path)
            got = benchmark(shape=[1, 8, 8, 3], model=path, count=1)
            self.assertEqual(got["output_shape"], [1, 3])
