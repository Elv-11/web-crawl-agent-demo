import sqlite3
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from crawl_demo.issue_case import branches, issue_targets, main_path, parse_labels, relations, sample, support
from crawl_demo.issue_case import daily_mentions, discussion_marks
from crawl_demo.issue_review import require_flash, valid


class TargetTest(unittest.IsolatedAsyncioTestCase):
    async def test_reordered_topics(self):
        topics = [dict(id='T1', level=1, label='市场与财务冲击', description=''),
                  dict(id='T2', level=1, label='婚外情丑闻与个人诚信', description='')]
        targets, seed = await issue_targets(topics)
        self.assertEqual(seed, 'T2')
        self.assertEqual(targets['T1'], '看好英伟达市场前景')

    async def test_changed_taxonomy_requires_new_context(self):
        topics = [dict(id='T1', level=1, label='个人传闻', description='')]
        response = dict(seed='T1', targets={'T1': '相信相关传闻属实'})
        with TemporaryDirectory() as tmp, patch('crawl_demo.issue_case.OUT', Path(tmp)), \
                patch('crawl_demo.issue_case.flash', AsyncMock(return_value=response)) as flash:
            expected = await issue_targets(topics, True)
            self.assertEqual(await issue_targets(topics), expected)
            topics[0]['description'] = '另一个语境'
            with self.assertRaises(ValueError):
                await issue_targets(topics)
            flash.assert_awaited_once()


class IssueCaseTest(unittest.TestCase):
    def test_mentions_require_unique_group_and_matching_snapshot(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('CREATE TABLE event_mentions (topic, extractor_version, doc_ref, label)')
        db.executemany('INSERT INTO event_mentions VALUES (?,?,?,?)', [
            ('t', 'v1', 'post:a', '预告'), ('t', 'v1', 'post:a', '听证'),
            ('t', 'v1', 'post:b', '听证'), ('t', 'v1', 'post:b', '听证'),
            ('t', 'v2', 'post:b', '其他版本'), ('x', 'v1', 'post:b', '其他专题')])
        catalog = dict(topic='t', extractor_version='v1', events=[
            dict(id='A', docs=['post:a', 'post:b']), dict(id='B', docs=['post:a'])])
        docs = {'post:a': dict(day='2026-09-01', events=['A', 'B']),
                'post:b': dict(day='2026-09-02', events=['A'])}
        self.assertEqual(daily_mentions(db, catalog, docs), {
            ('2026-09-01', 'A'): {'听证': ['post:a']},
            ('2026-09-02', 'A'): {'听证': ['post:b']}})

    def test_discussion_growth_not_first_mention_or_news_volume(self):
        docs, mentions = {}, {}
        for day, count in [('09-01', 1), ('09-02', 3), ('09-03', 4), ('10-01', 6)]:
            day = '2026-' + day
            refs = [f'post:{day}:{i}' for i in range(count)]
            for ref in refs:
                docs[ref] = dict(day=day, tags=['T1', 'T2'], events=['A', 'A'], text='听证')
            mentions[day, 'A'] = {'听证': refs}
        for i in range(10):
            docs[f'news:{i}'] = dict(day='2026-09-02', tags=['T1'], events=['B'], text='预告')
        docs['comment:1'] = dict(day='2026-09-02', tags=['T1'], events=['A'])
        marks = discussion_marks(docs, mentions)
        self.assertEqual(list(marks), ['2026-09-02', '2026-10-01'])
        m = marks['2026-09-02']
        self.assertEqual((m['id'], m['posts'], m['total'], m['gain']), ('A', 3, 3, 2))
        self.assertEqual(marks['2026-10-01']['previous'], 0)
        self.assertEqual(discussion_marks(docs, {}), {})

    def test_only_post_samples_across_platforms(self):
        docs = {r: dict(tags=['T1'], source=p) for r, p in
                [('post:1', 'a'), ('post:2', 'a'), ('post:3', 'b'), ('news:3', 'n')]}
        refs = sample(docs, 'T1', 2)
        self.assertEqual({docs[r]['source'] for r in refs}, {'a', 'b'})
        self.assertEqual(sample(docs, 'T2', 20), [])

    def test_parse_invalid_codes(self):
        data = dict(labels=[[0, 0, 4], [1, -1, 3], [2, -1, -1], [3, True, 2], [5, 0, 1]])
        self.assertEqual(parse_labels(data, 4), {0: [0, 4], 2: [-1, -1]})

    def test_reject_title_and_shared_topic(self):
        events = {'a': dict(tags=['T1', 'T3']), 'b': dict(tags=['T2.1', 'T3'])}
        docs = {'news:1': dict(tags=['T1'], text='headline only\nbody text')}
        edge = dict(from_node='a', to_node='b', directed=True, relation='causes', basis='',
                    evidence_quotes=[dict(location='news:1', text='headline only')])
        self.assertFalse(relations(events, docs, [edge]))
        edge['evidence_quotes'][0]['text'] = 'body text'
        self.assertEqual(list(relations(events, docs, [edge])), ['T1:T2'])

    def test_seeded_path_excludes_conflict_and_backtracking(self):
        docs = {str(i): dict(day=f'2026-11-0{i}') for i in range(1, 5)}
        def edge(i):
            return [dict(directed=True, conflict=i == 4, quotes=[[str(i), 'text']])]
        links = {'T1:T2': edge(2), 'T2:T3': edge(1), 'T2:T4': edge(3), 'T4:T5': edge(4)}
        self.assertEqual(main_path(links, docs), ['T1', 'T2', 'T4'])

    def test_uncapped_path_and_reverse_branch(self):
        docs = {str(i): dict(day=f'2026-11-0{i}') for i in range(1, 7)}
        links = {f'T{i}:T{i+1}': [dict(directed=True, conflict=False, quotes=[[str(i), 'quote']])]
                 for i in range(1, 6)}
        links['T7:T3'] = [dict(directed=True, conflict=False, quotes=[['6', 'text']])] * 3
        path = main_path(links, docs)
        self.assertEqual(len(path), 6)
        self.assertEqual(support(links, docs)['T7:T3'], ['6'])
        self.assertEqual(branches(path, links, docs, ['T7'])['T7']['pair'], 'T7:T3')

    def test_review_checks(self):
        self.assertFalse(valid('bridge', 'first and second', ['invented text', 'why'], {}))
        self.assertTrue(valid('bridge', 'first and second', ['first and second', 'why'], {}))
        self.assertFalse(valid('tags', '', [['T99']], {'T1': 'topic'}))
        with patch.dict('os.environ', LLM_MODEL='other'):
            with self.assertRaises(ValueError):
                require_flash()
