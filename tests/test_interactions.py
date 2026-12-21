import unittest

from crawl_demo import interactions
from crawl_demo.storage import CorpusStore


def post(pid, day, heat, rel=1.0):
    return {'id': pid, 'ref': str(pid), 'day': day, 'heat': heat, 'rel_score': rel, 'done': False}


class PlanTests(unittest.TestCase):
    def test_daily_floor_then_rel_times_heat(self):
        posts = [post(1, 'd1', 100), post(2, 'd1', 50), post(3, 'd1', 10, rel=1.0),
                 post(4, 'd1', 30, rel=0.45), post(5, 'd2', 1)]
        floor, rest = interactions.plan(posts, daily_k=2)
        self.assertEqual([p['id'] for p in floor], [1, 2, 5])
        # rel x heat: post 4 = 13.5, post 3 = 10
        self.assertEqual([p['id'] for p in rest], [4, 3])


class StopRuleTests(unittest.TestCase):
    def test_page_stop_reasons(self):
        self.assertEqual(interactions._stop(1, 0, 0, 0, 0.0), 'empty_page')
        self.assertEqual(interactions._stop(1, 20, 20, 3, 0.9), 'few_valid')
        self.assertIsNone(interactions._stop(2, 20, 20, 18, 0.4))
        self.assertEqual(interactions._stop(3, 20, 20, 18, 0.4), 'lexical_saturation')
        self.assertIsNone(interactions._stop(3, 20, 20, 18, 0.7))

    def test_page_already_stored_by_an_earlier_crawl_does_not_stop_paging(self):
        self.assertIsNone(interactions._stop(1, 20, 0, 0, 0.0))
        self.assertIsNone(interactions._stop(1, 20, 5, 4, 0.9))    # 4 of 5 fresh are valid
        self.assertEqual(interactions._stop(1, 20, 10, 1, 0.9), 'few_valid')


class TrackerTests(unittest.TestCase):
    def test_garbage_and_repeats_are_not_valid(self):
        store = CorpusStore(':memory:')
        self.addCleanup(store.close)
        tracker = interactions.Tracker(store, 'jensen_rumor_geopolitics', 'weibo')
        toks = set()
        valid, new_tok = tracker.page(['哈哈哈', '黄仁勋这次真的要凉了吧，董事会不会放过他', '😂',
                                       '黄仁勋这次真的要凉了吧，董事会不会放过他'], toks)
        self.assertEqual(valid, 1)
        valid, new_tok = tracker.page(['黄仁勋这次真的要凉了吧'], toks)
        self.assertEqual((valid, new_tok), (1, 0.0))

    def test_fresh_counts_only_ids_not_stored_before(self):
        store = CorpusStore(':memory:')
        self.addCleanup(store.close)
        store.upsert_interactions('jensen_rumor_geopolitics', 'weibo', 'm1', {'replies': [
            {'comment_id': 'c1', 'text': '黄仁勋这次真的要凉了吧', 'depth': 1}]})
        tracker = interactions.Tracker(store, 'jensen_rumor_geopolitics', 'weibo')
        page = [{'comment_id': 'c1', 'text': '黄仁勋这次真的要凉了吧'}, {'comment_id': 'c2', 'text': '董事会出手了'}]
        self.assertEqual(tracker.fresh('reply', page, 'comment_id'), 1)
        self.assertEqual(tracker.page([c['text'] for c in page], set())[0], 1)


if __name__ == '__main__':
    unittest.main()
