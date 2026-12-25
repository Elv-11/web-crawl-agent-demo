import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from crawl_demo import backfill, interactions, quality, social_mcp
from crawl_demo.enrichment import enrich
from crawl_demo.storage import CorpusStore, TimeWindow


TOPIC = 'new_topic'
PROFILE = {'anchors': ['海湾'], 'events': ['通车']}
START = '2026-01-01T00:00:00Z'
END = '2026-01-02T00:00:00Z'


class EnrichmentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = CorpusStore(':memory:')
        self.addCleanup(self.store.close)
        self.client = MagicMock()
        self.client.__aenter__.return_value = self.client
        self.client.aclose = AsyncMock()
        self.client.get = AsyncMock()
        self.factory = self.mock(social_mcp, '_client', return_value=self.client)
        self.session = self.mock(social_mcp, '_session', return_value='test-session')
        self.mock(backfill, 'os').getenv.return_value = 'test-only'
        self.mock(interactions, 'os').getenv.return_value = 'test-only'
        self.mock(backfill.asyncio, 'sleep')
        self.thread = self.mock(social_mcp, 'bluesky_thread_replies', return_value={'ok': True, 'replies': []})
        self.quotes = self.mock(social_mcp, 'bluesky_quotes_page',
                                return_value={'ok': True, 'quotes': [], 'cursor': None})

    def mock(self, obj, attr, **kwargs):
        patcher = patch.object(obj, attr, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def post(self, pid, platform='bluesky', **fields):
        self.store.upsert_social_posts(TOPIC, [{
            'platform': platform, 'post_id': pid, 'post_uri': 'at://test/' + pid,
            'text': '海湾大桥通车' + pid, 'post_time': START, 'reply_count': 1, **fields,
        }])

    async def collect(self, *platforms, end=END, profile=PROFILE):
        return await enrich(self.store, TOPIC, list(platforms), profile, start=START, end=end)

    async def test_news_only_rescores_current_profile_without_clients(self):
        self.store.upsert_news(TOPIC, [{'article_url': 'news-1', 'title': '海湾大桥通车', 'published_at': START}])
        self.post('other')
        first = await self.collect()
        self.assertEqual(first['warnings'], [])
        self.assertEqual(first['quality']['scored'], 2)
        await self.collect(profile={'anchors': ['湖畔'], 'events': ['清淤']})
        labels = self.store.conn.execute('SELECT label FROM quality_scores WHERE scorer_version = ?',
                                         (quality.SCORER_VERSION,))
        self.assertEqual([r[0] for r in labels], ['drop', 'drop'])
        self.factory.assert_not_called()

    async def test_long_text_before_selection_and_window_before_insert(self):
        self.post('w', 'weibo', text='一则消息...全文')
        self.post('filled', 'weibo', text='已有全文', full_text='其他话题')
        self.post('end', 'weibo', text='海湾...全文', post_time=END)
        self.post('bad', 'weibo', text='海湾...全文', post_time='unknown')
        self.post('not-selected')
        long_text = self.mock(social_mcp, '_weibo_long_text', return_value='海湾大桥今日正式通车')
        comments = self.mock(social_mcp, 'weibo_comments_page', side_effect=[
            {'ok': True, 'replies': [{'comment_id': 'late', 'text': '窗外', 'post_time': END}],
             'max_id': 8, 'max_id_type': 1},
            {'ok': True, 'replies': [
                {'comment_id': 'first', 'text': '以后上班就方便了', 'post_time': '2025-12-31T19:00:00-05:00'},
                {'comment_id': 'bad', 'text': '日期不明', 'post_time': 'unknown'},
                {'comment_id': 'none', 'text': '没有日期'},
            ], 'max_id': 0},
        ])
        self.mock(social_mcp, 'weibo_reposts_page', return_value={
            'ok': True, 'max_page': 1, 'reposted_by': [{'post_id': 'q'}],
            'quotes': [{'post_id': 'q', 'text': '海湾通车以后', 'post_time': '2026-01-02T07:59:59+08:00'},
                       {'post_id': 'old', 'text': '窗前', 'post_time': '2026-01-01T01:00:00+08:00'}],
        })
        result = await self.collect('weibo', 'weibo')
        self.assertEqual(result['backfill']['weibo']['filled'], 1)
        self.assertEqual(result['interactions']['weibo']['excluded'], 4)
        self.assertEqual(result['interactions']['weibo']['inserted'], 2)
        rows = self.store.conn.execute(
            "SELECT i.interaction_id, i.post_time, q.label FROM interactions i LEFT JOIN quality_scores q "
            "ON q.target_table='interactions' AND i.id=q.target_id ORDER BY i.id")
        self.assertEqual([tuple(r) for r in rows], [('first', START, 'keep'), ('q', '2026-01-01T23:59:59Z', 'keep')])
        again = await self.collect('weibo')
        self.assertEqual(again['interactions']['weibo']['done_before'], 1)
        self.assertEqual(comments.await_count, 2)
        long_text.assert_awaited_once()
        self.session.assert_not_awaited()

    async def test_embed_confirmed_empty_and_omitted_uri_resume_separately(self):
        self.post('card', text='请大家关注这条消息')
        self.post('empty', reply_count=0)
        self.post('missing', reply_count=0)
        self.post('known', embed_text='已有卡片', reply_count=0)
        response = MagicMock(status_code=200)
        response.json.side_effect = [
            {'posts': [{'uri': 'at://test/empty'},
                       {'uri': 'at://test/card', 'embed': {'record': {'value': {'text': '海湾通车'}}}}]},
            {'posts': [{'uri': 'at://test/missing'}]},
        ]
        self.client.get.return_value = response
        first = await self.collect('bluesky')
        self.assertEqual(first['backfill']['bluesky']['status'], 'partial')
        self.assertEqual(first['interactions']['bluesky']['status'], 'empty')
        second = await self.collect('bluesky')
        self.assertEqual(second['backfill']['bluesky']['status'], 'empty')
        self.assertEqual(self.client.get.await_args.kwargs['params']['uris'], ['at://test/missing'])
        self.factory.reset_mock()
        await self.collect('bluesky')
        self.factory.assert_not_called()
        self.thread.assert_awaited_once()

    async def test_partial_page_persists_scores_and_retries_without_duplicates(self):
        self.post('root', embed_text='卡片')
        self.thread.return_value = {'ok': True, 'replies': [
            {'comment_id': 'c', 'text': '很期待开通', 'post_time': START, 'depth': 2},
            {'comment_id': 'late', 'text': '窗外', 'post_time': END, 'depth': 1},
        ]}
        first_page = {'ok': True, 'quotes': [{'post_id': 'q', 'text': '海湾交通改进', 'post_time': START}],
                      'cursor': 'next'}
        self.quotes.side_effect = [
            first_page, RuntimeError('https://invalid.test/?token=private'),
            first_page, {'ok': True, 'quotes': [], 'cursor': None},
        ]
        result = await self.collect('bluesky')
        self.assertEqual(result['interactions']['bluesky']['status'], 'partial')
        self.assertEqual(result['quality']['scored'], 3)
        self.assertTrue(result['warnings'])
        self.assertNotIn('://', json.dumps(result))
        self.assertNotIn('private', json.dumps(result))
        retry = await self.collect('bluesky')
        self.assertEqual(retry['interactions']['bluesky']['duplicates'], 2)
        self.assertEqual(retry['interactions']['bluesky']['inserted'], 0)
        await self.collect('bluesky')
        self.assertEqual(self.thread.await_count, 2)
        self.assertEqual(self.quotes.await_count, 4)
        self.assertEqual([r[0] for r in self.store.conn.execute('SELECT status FROM crawl_runs ORDER BY run_id')],
                         ['failed', 'completed'])

    async def test_auth_failure_is_sanitized_and_other_platform_continues(self):
        self.post('a')
        self.post('w', 'weibo')
        self.session.side_effect = SystemExit('https://invalid.test/secret')
        self.mock(social_mcp, 'weibo_comments_page', return_value={'ok': True, 'replies': [], 'max_id': 0})
        self.mock(social_mcp, 'weibo_reposts_page',
                  return_value={'ok': True, 'quotes': [], 'reposted_by': [], 'max_page': 0})
        result = await self.collect('bluesky', 'weibo')
        self.assertEqual(result['backfill']['bluesky']['status'], 'failed')
        self.assertEqual(result['interactions']['bluesky']['status'], 'failed')
        self.assertEqual(result['interactions']['weibo']['status'], 'empty')
        self.assertNotIn('secret', json.dumps(result))
        self.assertNotIn('://', json.dumps(result))

    async def test_larger_window_revisits_post_and_utc_day_is_used(self):
        self.post('a', post_time='2025-12-31T20:00:00-05:00', embed_text='卡片')
        self.thread.return_value = {'ok': True, 'replies': [
            {'comment_id': 'later', 'text': '出行方便多了', 'post_time': END, 'depth': 1},
        ]}
        await self.collect('bluesky')
        posts = interactions.candidates(self.store, TOPIC, 'bluesky', window=TimeWindow(START, END))
        self.assertEqual(posts[0]['day'], '2026-01-01')
        self.assertTrue(posts[0]['done'])
        wider = await self.collect('bluesky', end='2026-01-03')
        self.assertEqual(wider['interactions']['bluesky']['inserted'], 1)
        with self.assertRaises(ValueError):
            await self.collect('bluesky', end=START)
        self.assertEqual(self.thread.await_count, 2)
