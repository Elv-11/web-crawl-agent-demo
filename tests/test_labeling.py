import csv
import json
import tempfile
import unittest
from pathlib import Path

from crawl_demo import labeling


class LabelingTests(unittest.TestCase):
    def test_allocate_gives_every_stratum_a_floor(self):
        alloc = labeling.allocate({'a/drop': 1000, 'b/drop': 30, 'c/drop': 4}, 150)
        self.assertEqual(alloc['c/drop'], 4)
        self.assertGreaterEqual(alloc['b/drop'], 10)
        self.assertLessEqual(sum(alloc.values()), 150)
        self.assertGreater(alloc['a/drop'], alloc['b/drop'])

    def test_wilson_interval(self):
        self.assertEqual(labeling.wilson(0, 0), (0.0, 1.0))
        lo, hi = labeling.wilson(5, 50)
        self.assertTrue(lo < 0.1 < hi)

    def test_score_weights_strata_by_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample_rules-v2.csv'
            (Path(tmp) / 'strata_rules-v2.json').write_text(json.dumps(
                {'population': {'x/drop': 900, 'y/drop': 100, 'x/keep': 1000}, 'sample': {}}))
            rows = ([('x/drop', 'drop', '1')] * 9 + [('x/drop', 'drop', '0')]          # 10% false drops
                    + [('y/drop', 'drop', '0')] * 5 + [('y/drop', 'drop', '1')] * 5    # 50% false drops
                    + [('x/keep', 'keep', '1')] * 2 + [('x/keep', 'keep', '0')] * 8)   # 20% leaked
            with path.open('w', encoding='utf-8-sig', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=labeling.FIELDS)
                w.writeheader()
                for i, (stratum, label, human) in enumerate(rows):
                    w.writerow({'sample_id': i, 'stratum': stratum, 'rules_label': label, 'human_garbage': human})
            out = labeling.score(path)
        self.assertEqual(out['labeled'], 30)
        self.assertAlmostEqual(out['false_drop_rate']['weighted'], 0.9 * 0.1 + 0.1 * 0.5, places=3)
        self.assertEqual(out['leak_rate']['weighted'], 0.2)


if __name__ == '__main__':
    unittest.main()
