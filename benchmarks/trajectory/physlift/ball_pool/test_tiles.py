import unittest
from pathlib import Path
import numpy as np
from audit import read
from tile_score import cloud, compatible
from rescan import repeat


class TestAblations(unittest.TestCase):
    def test_duplicate(self):
        self.assertTrue(repeat(0.8, 0.16, 0.7))
        self.assertFalse(repeat(0.2, 0.16, 0.2))
        self.assertFalse(repeat(10, 2, 10))

    def test_spacing_and_floor(self):
        d = dict(
            records={
                "0": {
                    mode: {str(j): [[j * 15, 0, score]] for j in range(16)}
                    for mode, score in [("1", 0.1), ("2", 0.2)]
                }
            },
            full=[[[10, 10, 1]]],
        )
        self.assertEqual(cloud(d, 0, "gap", "1", 0.05), ([], 0))
        self.assertEqual(cloud(d, 0, "2x2", "1", 0.15), ([], 4))
        self.assertEqual(cloud(d, 0, "3x3", "both", 0.25), ([], 18))
        points, cost = cloud(d, 0, "roi", "both", 0.15)
        self.assertEqual((len(points), cost), (3, 6))

    def test_intersection(self):
        a = np.array([[0, 0], [400, 0]])
        self.assertFalse(compatible(a, a))
        self.assertTrue(compatible(a, -a))
        self.assertFalse(compatible(a, -a + [0, 30]))

    def test_controls(self):
        refs = read(Path("meta.json"))["refs"]
        count = 0
        for path in Path(".").glob("??.windows.json"):
            d = read(path)
            seen = set()
            r = refs[path.name[:2]]
            for s in d["specs"]:
                self.assertFalse(seen.intersection(s["ids"]))
                seen.update(s["ids"])
                if not s["miss"]:
                    count += 1
                    self.assertTrue(
                        all(
                            abs(d["ts"][i] - u) > 0.34
                            for i in s["ids"]
                            for u in r["truth"] + r["approx_s"]
                        )
                    )
                    self.assertFalse(
                        any(
                            a <= d["ts"][i] < b
                            for i in s["ids"]
                            for a, b in r["unknown_s"]
                        )
                    )
        self.assertEqual(count, 48)


if __name__ == "__main__":
    unittest.main()
