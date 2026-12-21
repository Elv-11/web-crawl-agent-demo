import unittest

from crawl_demo import sufficiency


class Chao2Tests(unittest.TestCase):
    def test_chao2_and_coverage_by_hand(self):
        docs = ['d1', 'd2', 'd3', 'd4']
        doc_events = {'d1': {'A', 'B'}, 'd2': {'A', 'C'}, 'd3': {'A', 'C'}}
        r = sufficiency.chao2(docs, doc_events)
        # S_obs=3, Q1=1 (B), Q2=1 (C), T=4 -> 3 + (3/4) * 1 / 2 = 3.375
        self.assertEqual((r['S_obs'], r['Q1_singletons'], r['Q2_doubletons']), (3, 1, 1))
        self.assertAlmostEqual(r['chao2'], 3.4, places=1)
        # U=6: 1 - (1/6) * (3*1 / (3*1 + 2*1)) = 0.9
        self.assertAlmostEqual(r['sample_coverage'], 0.9, places=4)

    def test_rarefaction_full_sample_sees_everything(self):
        docs = [f'd{i}' for i in range(100)]
        doc_events = {f'd{i}': {f'E{i % 10}'} for i in range(100)}
        curves = sufficiency.rarefaction(docs, doc_events, repeats=5)
        self.assertEqual(curves['m1'][-1]['mean'], 10)
        self.assertEqual(curves['m3'][-1]['mean'], 10)
        self.assertLessEqual(curves['m3'][0]['mean'], curves['m1'][0]['mean'])

    def test_chain_stability_identical_runs(self):
        run = {'nodes': ['E1', 'E2'], 'edges': [['E1', 'E2']]}
        runs = [{**run, 'fraction': f, 'seed': s} for f in sufficiency.CHAIN_FRACTIONS for s in range(2)]
        out = sufficiency.chain_stability(runs)
        self.assertEqual(out['noise_floor']['node_jaccard'], 1.0)
        self.assertEqual(out['20%']['edge_jaccard_vs_full'], 1.0)


    def test_topk_stability_is_one_when_support_ranks_are_clear(self):
        docs = [f'd{i}' for i in range(1000)]
        doc_events = {f'd{i}': {f'E{i % 5}'} for i in range(0, 1000, 1)}
        for i in range(0, 1000, 2):
            doc_events[f'd{i}'].add('BIG')
        out = sufficiency.topk_stability(docs, doc_events, ks=(1,), repeats=3)
        self.assertEqual(out['20%']['top1'], 1.0)

if __name__ == '__main__':
    unittest.main()
