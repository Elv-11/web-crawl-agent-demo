import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from crawl_demo import expand
from crawl_demo.news_search_mcp import _guardian_query


class ExpandUnitTests(unittest.TestCase):
    def test_select_queries_dedups_and_caps_per_language(self):
        cands = [{'q': f'q{i}', 'lang': 'en'} for i in range(10)] + [
            {'q': ' Q1 ', 'lang': 'en'}, {'q': '黄仁勋 辞职', 'lang': 'zh'}, {'q': 'x', 'lang': 'fr'}]
        out = expand.select_queries(cands, used={'q0'}, cap=3)
        self.assertEqual([c['q'] for c in out], ['q1', 'q2', 'q3', '黄仁勋 辞职'])

    def test_hop_gate(self):
        events = {'R1E001': {'hop': 1}, 'R2E002': {'hop': 2}}
        self.assertEqual(expand.hop_of('T', events), 1)
        self.assertEqual(expand.hop_of('R1E001', events), 2)
        self.assertEqual(expand.hop_of('R2E002', events), 3)  # 跳数只记录，不再被闸门拦
        self.assertIsNone(expand.hop_of('bogus', events))

    def test_queries_spread_over_events_under_covered_first(self):
        def ev(label, docs, zh, en):
            return {'id': label, 'label': label, 'docs': [f'd{i}' for i in range(docs)], 'hop': 1, 'date': '',
                    'reason': '', 'queries': {'zh': zh, 'en': en}}
        events = expand.order_for_queries([ev('big', 50, ['b1', 'b2'], ['B1']), ev('single', 1, ['s1'], []),
                                           ev('small', 3, ['m1'], ['M1', 'M2'])])
        self.assertEqual([e['label'] for e in events], ['small', 'big', 'single'])
        self.assertEqual([c['q'] for c in expand.round_robin(events)], ['m1', 'M1', 'b1', 'B1', 's1', 'M2', 'b2'])

    def test_event_query_window(self):
        start, end = '2026-09-01T00:00:00Z', '2026-12-12T00:00:00Z'
        self.assertEqual(expand.query_window('2026-11-11', start, end), ('2026-11-08T00:00:00Z', '2026-11-25T00:00:00Z'))
        self.assertEqual(expand.query_window('2026-12-05', start, end), ('2026-12-02T00:00:00Z', end))
        self.assertEqual(expand.query_window('', start, end), (start, end))

    def test_round_gain(self):
        self.assertIsNone(expand.round_gain(500, 0))
        self.assertAlmostEqual(expand.round_gain(40, 1000), 0.04)

    def test_clean_profile_requires_anchors_and_events(self):
        p = expand.clean_profile({'anchors': ['黄仁勋', 'x', 'nvidia', 'nvidia'], 'events': ['resign*']})
        self.assertEqual(p, {'anchors': ['黄仁勋', 'nvidia'], 'events': ['resign*'], 'subtopics': []})
        with self.assertRaises(ValueError):
            expand.clean_profile({'anchors': ['nvidia']})

    def test_gate_verdicts_are_parsed_strictly(self):
        self.assertTrue(expand.as_bool(True))
        self.assertTrue(expand.as_bool('true'))
        for v in (False, 'false', '否', None, 'no', 1):
            self.assertFalse(expand.as_bool(v), v)

    def test_guardian_query_requires_all_words(self):
        self.assertEqual(_guardian_query('Nvidia board investigation'), 'Nvidia AND board AND investigation')
        self.assertEqual(_guardian_query('"Jensen Huang" affair'), '"Jensen Huang" affair')
        self.assertEqual(_guardian_query('Nvidia OR AMD'), 'Nvidia OR AMD')


class GateFlowTests(unittest.TestCase):
    def test_merge_gate_register(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(expand, 'LOG_DIR', Path(tmp)), mock.patch.object(expand, 'STATE_DIR', Path(tmp)):
            ex = expand.Expander(store=None, topic='t', description='黄仁勋出轨传闻', start='a', end='b')
            ex.state['events'] = {'R1E001': {'label': '黄仁勋辞职', 'hop': 1, 'doc_count': 3},
                                  'R1E002': {'label': '远方事件', 'hop': 2, 'doc_count': 1}}
            ex.state['used_queries'] = ['senate hearing nvidia']
            cands = [
                {'label': '参议院听证', 'date': '2026-11-01', 'parent': 'R1E001', 'docs': ['post:1'], 'snippet': 's',
                 'queries': {'zh': ['参议院 听证 黄仁勋'], 'en': ['Senate hearing Nvidia']}, 'reason': 'r'},
                {'label': 'Senate hearing on Huang', 'date': '2026-11-01', 'parent': 'T', 'docs': ['news:2'],
                 'snippet': 's', 'queries': {'zh': [], 'en': ['Huang testimony Senate']}, 'reason': 'r'},
                {'label': '黄仁勋再次辞职', 'date': '', 'parent': 'T', 'docs': ['post:3'], 'snippet': 's',
                 'queries': {'zh': ['x y'], 'en': []}, 'reason': 'r'},
                {'label': '三层外事件', 'date': '', 'parent': 'R1E002', 'docs': ['post:4'], 'snippet': 's',
                 'queries': {'zh': ['far away'], 'en': []}, 'reason': 'r'},
                {'label': '无关事件', 'date': '', 'parent': 'T', 'docs': ['post:5'], 'snippet': 's',
                 'queries': {'zh': ['unrelated'], 'en': []}, 'reason': 'r'},
            ]
            replies = [
                {'groups': [{'members': [0, 1], 'label': '参议院举行听证', 'duplicate_of': None},
                            {'members': [2], 'label': '黄仁勋辞职', 'duplicate_of': 'R1E001'},
                            {'members': [3], 'label': '三层外事件', 'duplicate_of': None}]},
                {'judgements': [{'i': 0, 'related': True, 'reason': 'ok'}, {'i': 1, 'related': True, 'reason': 'ok'},
                                {'i': 2, 'related': False, 'reason': 'no'}]},
            ]

            async def fake_llm(system, user, tries=3):
                return replies.pop(0)

            with mock.patch.object(expand, '_llm', fake_llm):
                merged = asyncio.run(ex.merge(cands))
                passed = asyncio.run(ex.gate(merged))
                ex.register(passed)
        labels = {e['label']: e for e in merged}
        self.assertEqual(set(labels), {'参议院举行听证', '三层外事件', '无关事件'})  # unlisted member kept
        self.assertEqual(labels['参议院举行听证']['hop'], 1)               # min over members
        self.assertEqual(ex.state['events']['R1E001']['doc_count'], 4)    # duplicate folded in
        self.assertEqual([e['label'] for e in passed], ['参议院举行听证', '三层外事件', '无关事件'])  # 不拦，只标注
        self.assertEqual({q['q'] for q in ex.state['pending']},
                         {'参议院 听证 黄仁勋', 'Huang testimony Senate', 'far away', 'unrelated'})  # 全部事件都贡献搜索词


    def test_failed_discovery_is_an_error_not_convergence(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(expand, 'LOG_DIR', Path(tmp)), mock.patch.object(expand, 'STATE_DIR', Path(tmp)):
            ex = expand.Expander(store=None, topic='t', description='d', start='a', end='b')
            docs = [{'kind': 'post', 'text': f'doc {i}', 'time': '2026-11-01', 'ref': f'post:{i}'} for i in range(3)]

            async def down(system, user, tries=3):
                raise ConnectionError('proxy')

            with mock.patch.object(ex, '_round_docs', return_value=docs), mock.patch.object(expand, '_llm', down):
                with self.assertRaises(RuntimeError):
                    asyncio.run(ex.discover())

if __name__ == '__main__':
    unittest.main()
