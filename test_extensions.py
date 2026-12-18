import unittest
from run import run
from hardware.measure import energy
from environment import demo
from baselines import substitute
from datasets import read
from pathlib import Path
from PIL import Image
import tempfile, json


class MoreChecks(unittest.TestCase):
    def test_oracle_policy(self):
        r = run(eds=2, slots=3, episodes=2, batch=4, oracle_trials=3, log_actions=True)
        self.assertTrue(
            all(x["valid"] and x["gap"] >= -1e-8 for x in r["oracle_trials"])
        )
        self.assertEqual(len(r["evaluation"]["actions"]), 6)

    def test_no_ali_leak(self):
        r = run(kind="ali", eds=2, slots=1)["evaluation"]
        self.assertIsNone(r["leakage"])
        self.assertEqual(r["transmitted"], 0)

    def test_profile_data(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.json"
            p = demo()
            for row in p:
                row["leakage"] = [0.3] * 5
            f.write_text(json.dumps(p))
            r = run(kind="aei", profiles=str(f), eds=2, slots=1)["evaluation"]
            self.assertAlmostEqual(r["leakage"], 0.3)

    def test_rail(self):
        self.assertAlmostEqual(energy([0, 1, 2], [1, 3, 5]), 6)
        with self.assertRaises(ValueError):
            energy([2, 1], [1, 1])

    def test_profiles(self):
        self.assertLess(len(substitute(demo(), "prefix")), len(demo()))
        with self.assertRaises(ValueError):
            substitute(demo(), protection="cycle")

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for k in range(3):
                Image.new("RGB", (16, 16)).save(p / f"{k}.png")
            f = p / "index.csv"
            f.write_text("path,split,label\n0.png,train,1\n1.png,val,1\n2.png,test,1")
            self.assertEqual(read(f, 32)[0].shape[0], 3)
            f.write_text(f.read_text().replace("2.png", "0.png"))
            with self.assertRaises(ValueError):
                read(f, 32)


if __name__ == "__main__":
    unittest.main()
