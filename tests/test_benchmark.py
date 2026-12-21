import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from crawl_demo import benchmark as b
from crawl_demo import benchmark_eval as e
from crawl_demo.benchmark_io import BudgetSpent, Ledger, client, digest, observe


TIME = '2026-10-03T09:00:00Z'
PROGRESS = '公司发言人发布回应'
LEAD = '发帖人讨论回应是否充分'
NEWS = {'id': 'guardian:mock', 'source': 'guardian', 'publisher_id': 'mock',
        'url': 'https://example.invalid/news', 'title': PROGRESS, 'time': TIME}


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_redirect_retry_duplicate_and_block_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            limits = {'thepaper.search': 4}
            ledger = Ledger(root, 'A', limits)
            dispatch = []

            def route(request):
                dispatch.append(request)
                if len(dispatch) == 1:
                    return httpx.Response(503)
                if len(dispatch) == 2:
                    return httpx.Response(307, headers={'Location': '/search/destination'})
                return httpx.Response(200, text='same body')

            mock = httpx.MockTransport(route)
            with ledger.scope('thepaper', 'first', 1, limits):
                async with client(transport=mock, follow_redirects=True) as c:
                    url = 'https://example.invalid/search/start?key=hidden'
                    self.assertEqual((await c.post(url, json={'page': 1})).status_code, 503)
                    response = await c.post(url, json={'page': 1})
                    observe(response, 'id', response.text)
            with ledger.scope('thepaper', 'next', 2, limits):
                async with client(transport=mock) as c:
                    observe(await c.post(url, json={'page': 2}), 'id', 'same body')
                    with self.assertRaises(BudgetSpent):
                        await c.get(url)
            self.assertEqual(len(dispatch), 4)
            self.assertEqual(ledger.used['thepaper.search'], 4)
            self.assertEqual([r['attempt'] for r in b.read_lines(root / 'requests.jsonl')], [1, 2, 1, 1])
            self.assertEqual([r['status'] for r in b.read_lines(root / 'request_outcomes.jsonl')], [503, 307, 200, 200])
            self.assertEqual([r['status'] for r in b.read_lines(root / 'observations.jsonl')], ['returned', 'duplicate'])
            self.assertNotIn('hidden', (root / 'requests.jsonl').read_text())

    async def test_archive_checks_page_count_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def route(request):
                params = request.url.params
                self.assertNotIn('q', params)
                self.assertEqual(params['from-date'], '2026-10-03')
                self.assertEqual(params['to-date'], '2026-10-03')
                n = int(params['page'])
                return httpx.Response(200, json={'response': {
                    'status': 'ok', 'currentPage': n, 'total': 2, 'pages': 2,
                    'results': [{'id': 'same', 'type': 'article', 'webPublicationDate': TIME,
                                 'webTitle': PROGRESS, 'webUrl': NEWS['url']}],
                }})

            with patch.dict('os.environ', {'GUARDIAN_API_KEY': 'fixture'}), \
                 patch.object(b, 'START', '2026-10-03T00:00:00Z'), \
                 patch.object(b, 'END', '2026-10-04T00:00:00Z'), \
                 patch.object(e, 'client', lambda **kw: client(transport=httpx.MockTransport(route))):
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    await e.guardian_frame(root, 2)

    async def test_archive_whole_window_paginates_and_logs_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages = {'1': [{'id': 'a', 'type': 'article', 'webPublicationDate': '2026-10-03T01:00:00Z',
                            'webTitle': PROGRESS, 'webUrl': 'https://example.invalid/a'},
                           {'id': 'b', 'type': 'liveblog', 'webPublicationDate': '2026-10-03T02:00:00Z',
                            'webTitle': PROGRESS, 'webUrl': 'https://example.invalid/b'}],
                     '2': [{'id': 'c', 'type': 'article', 'webPublicationDate': '2026-10-04T03:00:00Z',
                            'webTitle': PROGRESS, 'webUrl': 'https://example.invalid/c'}]}

            def route(request):
                params = request.url.params
                self.assertNotIn('q', params)
                self.assertEqual(params['from-date'], '2026-10-03')
                self.assertEqual(params['to-date'], '2026-10-04')
                n = params['page']
                return httpx.Response(200, json={'response': {
                    'status': 'ok', 'currentPage': int(n), 'total': 3, 'pages': 2,
                    'results': pages[n],
                }})

            with patch.dict('os.environ', {'GUARDIAN_API_KEY': 'fixture'}), \
                 patch.object(b, 'START', '2026-10-03T00:00:00Z'), \
                 patch.object(b, 'END', '2026-10-05T00:00:00Z'), \
                 patch.object(e, 'client', lambda **kw: client(transport=httpx.MockTransport(route))):
                frame = await e.guardian_frame(root, 8)
            self.assertEqual([row['publisher_id'] for row in frame], ['a', 'c'])
            self.assertEqual([row['day'] for row in b.read_lines(root / 'archive_days.jsonl')],
                             ['2026-10-03', '2026-10-04'])
            self.assertEqual(b.read_lines(root / 'archive_days.jsonl')[0], {'day': '2026-10-03', 'total': 2, 'articles': 1})

    def test_weighting_and_unknown_body(self):
        rows = [{'p': .1, 'stratum': 'unreturned', 'relevance': 'full', 'body': 'unknown'},
                {'p': 1., 'stratum': 'returned', 'relevance': 'full', 'body': 'full'}]
        groups = {'unreturned': {'N': 10, 'n': 1}, 'returned': {'N': 1, 'n': 1}}
        result = e.ratio(rows, groups, lambda r: r['body'] == 'full', 2, lambda r: r['body'] == 'unknown')
        self.assertEqual(result['value'], 1 / 11)
        self.assertEqual(result['unresolved_sensitivity'], [1 / 11, 1])
        self.assertIsNone(result['interval95_sampling_only'])
        self.assertIsNone(e.ratio(rows, groups, lambda r: False, 3)['value'])


class BenchmarkFixture(unittest.IsolatedAsyncioTestCase):
    async def test_collect_evaluate_replay(self):
        config = {'judges': ['judge1', 'judge2', 'judge3'], 'reference_model': 'reference',
                  'news_min_positive': 1, 'news_per_stratum': 2,
                  'independent_queries': {'zh': ['独立检索甲', '独立检索乙'], 'en': ['independent a', 'independent b']},
                  'documents': [{'kind': 'news', 'role': 'timeline', 'time': TIME,
                                 'url': 'https://example.invalid/timeline', 'text': PROGRESS + '。'}]}
        caps = b.check_caps({'guardian.search': 8, 'weibo.search': 8})
        env = {'GUARDIAN_API_KEY': 'fixture', 'WEIBO_COOKIE': 'fixture', 'LLM_MODEL': 'fixture', 'LLM_API_KEY': 'fixture'}

        async def mock_preflight(path, *_):
            path.mkdir()
            frame = [NEWS]
            b.write(path / 'archive_frame.json', frame)
            b.write(path / 'preflight.json', {'archive': {'verified': True, 'hash': digest(b.canonical(frame))}})

        async def news_api(task_id, queries, **kwargs):
            arm, wave = task_id.split('-')[1:]
            item = dict(article_url=NEWS['url'], source_type='guardian', article_id='mock',
                        title=PROGRESS, published_at=TIME,
                        content=PROGRESS + '。' if arm == 'C' and int(wave) >= 2 else PROGRESS,
                        content_scope='full_text' if arm == 'C' and int(wave) >= 2 else 'snippet')
            return {'ok': True, 'data': {'items': [item]}}

        async def social_api(task_id, source, queries, **kwargs):
            arm = task_id.split('-')[1]
            if arm == 'A':
                return {'ok': True, 'data': {'posts': []}}
            post = {'post_id': 'fixture-post', 'platform': source, 'text': LEAD + '。', 'post_time': TIME,
                    'post_url': 'https://example.invalid/post', 'author': 'fixture'}
            return {'ok': True, 'data': {'posts': [post]}}

        async def plan(system, user, timeout=None):
            return {'queries': [{'round': wave, 'lang': lang, 'q': f'{lang} query {wave} {n}'}
                                for wave in range(1, 5) for lang in b.SOURCES for n in range(2)],
                    'profile': {'anchors': ['发帖人', '公司', '回应'], 'events': ['回应']}}

        async def advance(adaptive, wave):
            if wave == 1:
                adaptive.state['pending'] = [{'lang': lang, 'q': f'{lang} adaptive'} for lang in b.SOURCES]
            elif wave == 2:
                adaptive.state['pending'] = []
                adaptive.state['natural_stop'] = {'round': wave, 'reason': 'fixture'}
            adaptive.save()

        async def arm_llm(system, user):
            self.assertEqual(system, e.EXTRACT)
            return await fake_model(None, system, json.loads(user))

        async def fake_model(model, system, payload):
            materials = payload['materials']
            if system == e.EXTRACT:
                kinds = payload['allow']
                items = []
                for doc in materials:
                    for statement, kind in [(PROGRESS, 'development'), (LEAD, 'discussion')]:
                        if kind in kinds and statement in doc['text']:
                            items.append({'statement': statement, 'type': kind,
                                          'spans': [{'ref': doc['ref'], 'quote': statement}]})
                return {'items': items}
            task = payload['task']
            statement = payload['statement']
            if isinstance(statement, dict):
                statement = statement['reference']['statement']
            elif isinstance(statement, list):
                statement = statement[0]['statement']
            if not isinstance(statement, str):
                raise AssertionError(statement)
            needle = statement if statement in (PROGRESS, LEAD) else ''
            if 'changed on 3 October' in statement:
                needle = 'changed on 3 October'
            if statement == '发帖人表示自己没看到公告。':
                needle = '发帖人表示自己没有看到任何公告'
            for doc in materials:
                if needle and needle in doc['text']:
                    return {'verdict': 'full', 'ref': doc['ref'], 'quote': needle, 'reason': task}
            return {'verdict': 'no'}

        async def body(_client, _row):
            return PROGRESS + '。'

        async def extract(store, *_args, **_kwargs):
            return {'failed_chunks': 0}

        async def canonicalize(store, *_args, **_kwargs):
            return [{'label': PROGRESS, 'date': '', 'docs': {'news:1'}, 'aliases': []}] if any(
                d['kind'] == 'news' for d in b.document_sets(store)[0]) else []

        async def propose(*_):
            return [{'label': '公司回应', 'description': PROGRESS}]

        async def assign(_desc, _topics, events):
            return {ev['id']: ['T1'] for ev in events}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            with patch.dict('os.environ', env), patch.object(b, 'preflight', mock_preflight), \
                 patch.object(b, 'collect_topic_news', news_api), patch.object(b, 'collect_social_posts', social_api), \
                 patch.object(b.expand, '_llm', plan), patch.object(b.Adaptive, 'advance', advance), \
                 patch.object(b.events, 'extract', extract), \
                 patch.object(b.events, 'canonicalize', canonicalize), patch.object(b.topics, 'propose', propose), \
                 patch.object(b.topics, 'assign', assign), patch.object(b.chain, '_llm', arm_llm), \
                 patch.object(e.Model, '__call__', fake_model), patch.object(e, 'guardian_body', body):
                await b.run(root, caps, config)
                result = await e.evaluate(root, config)
            self.assertEqual(result, e.replay(root))
            self.assertEqual(result['C_minus_B_pp']['issue_coverage'], 100)
            self.assertEqual(result['arms']['C']['news_coverage']['value'], 1)
            self.assertEqual(result['arms']['C']['curves'][0]['news_coverage']['value'], 0)
            self.assertEqual(result['arms']['B']['news_accuracy']['value'], 0)
            self.assertEqual(result['arms']['A']['post_coverage']['value'], 0)
            self.assertEqual(result['arms']['C']['post_accuracy']['value'], 1)
            self.assertEqual(result['review']['control_pass'], 6)
            self.assertEqual(result['arms']['C']['natural_stop']['round'], 2)
            self.assertEqual(b.read_lines(root / 'B' / 'schedule.jsonl')[0]['queries'],
                             b.read_lines(root / 'C' / 'schedule.jsonl')[0]['queries'])
            self.assertFalse(b.read(root / 'A' / 'checkpoint-4.json')['posts'])
            self.assertTrue(b.read(root / 'B' / 'checkpoint-4.json')['posts'])
            scoring_file = root / 'evaluation' / 'scoring.json'
            scores = b.read(scoring_file)
            scores['arms']['C']['issue_accuracy'].clear()
            b.write(scoring_file, scores)
            with self.assertRaisesRegex(ValueError, 'digest'):
                e.replay(root)
