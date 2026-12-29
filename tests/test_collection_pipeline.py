"""Offline collection regressions: in-memory SQLite and mock HTTP only."""

import asyncio
import logging
import unittest
from tempfile import TemporaryDirectory
from contextlib import ExitStack, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

from crawl_demo import benchmark_io, ingest, news_search_mcp as news, social_mcp as social
from crawl_demo.storage import CorpusStore


START = '2026-10-01T00:00:00Z'
END = '2026-10-02T00:00:00Z'
SECRET = 'https://private.invalid/search?api-key=fixture-secret'
ARTICLE = {'article_url': 'https://example.invalid/a', 'source_type': 'thepaper',
           'article_id': '17', 'content_scope': 'snippet', 'content': 'summary'}


def web_card(mid, clock):
    return (f'<!--card-wrap--><div action-type="feed_list_item" mid="{mid}">'
            f'<div class="from">2026年10月01日 {clock}</div>'
            '<p node-type="feed_list_content">short</p>'
            '<p node-type="feed_list_content_full" nick-name="作者">完整 &amp; 正文</p></div>')


def empty_web():
    return httpx.Response(200, text='<div class="card-no-result"></div>')


class CollectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.store = stack.enter_context(CorpusStore(':memory:'))
        self.settings = {'GUARDIAN_API_KEY': 'fixture-secret', 'WEIBO_COOKIE': 'fixture',
                         'BSKY_HANDLE': 'fixture', 'BSKY_APP_PASSWORD': 'fixture'}
        for module in (social, news):
            stack.enter_context(patch.object(module, 'os', Mock(getenv=self.settings.get)))
        stack.enter_context(patch.object(social, 'APPVIEW', 'https://social.invalid'))
        stack.enter_context(patch.object(asyncio, 'sleep', AsyncMock()))
        self.handler = Mock()
        factory = benchmark_io.client

        def offline(**kwargs):
            # Do not let an explicit proxy bypass the mock transport.
            kwargs.pop('proxy', None)
            return factory(transport=httpx.MockTransport(self.handler), **kwargs)

        self.client = stack.enter_context(patch.object(benchmark_io, 'client', side_effect=offline))

    async def collect(self, **kwargs):
        params = dict(topic='fixture', queries=['q'], strict_collection=True)
        return await ingest.ingest_topic(self.store, **{**params, **kwargs})

    def audit(self):
        return [tuple(r) for r in self.store.conn.execute(
            'SELECT source, status, error FROM crawl_runs ORDER BY run_id')]

    async def test_proxy_isolation_and_fallback(self):
        self.settings.update(BSKY_HTTPS_PROXY='dedicated', HTTPS_PROXY='fallback',
                             NEWS_HTTPS_PROXY='news', GUARDIAN_HTTPS_PROXY='specific')
        async with social._client(True), social._client(False), news._http_client('guardian'), \
                news._http_client('thepaper'):
            pass
        self.settings.pop('BSKY_HTTPS_PROXY')
        self.settings.pop('NEWS_HTTPS_PROXY')
        async with social._client(True), news._http_client('google_news'):
            pass
        calls = [call.kwargs for call in self.client.call_args_list]
        self.assertEqual([c['proxy'] for c in calls], ['dedicated', None, 'specific', 'news', 'fallback', None])
        self.assertTrue(all(c['trust_env'] is False for c in calls))
        self.assertIs(calls[1]['verify'], True)

    async def test_session_exception_and_http_logging_are_safe(self):
        def fail(request):
            logging.getLogger('httpcore.connection').debug(SECRET)
            raise httpx.ConnectTimeout(SECRET)

        self.handler.side_effect = fail
        with redirect_stderr(StringIO()) as err, self.assertNoLogs('httpcore', level='DEBUG'):
            async with social._client() as client:
                with self.assertRaises(httpx.ConnectTimeout) as raised:
                    await social._session(client)
        self.assertEqual(self.handler.call_count, 3)
        self.assertNotIn('private.invalid', str(raised.exception) + err.getvalue())
        self.handler.side_effect = None
        self.handler.return_value = httpx.Response(500, text=SECRET)
        with self.assertNoLogs('httpx', level='INFO'):
            result = await self.collect(sources=['guardian'])
        self.assertEqual(result['search_errors'], ['guardian:UPSTREAM_ERROR'])
        self.assertNotIn('fixture-secret', repr((result, self.audit())))

    async def test_empty_news_and_social_do_not_enable_other_sources(self):
        self.store.upsert_news('fixture', [ARTICLE])
        self.handler.side_effect = [
            httpx.Response(200, text='<rss><channel/></rss>'),
            httpx.Response(200, json={'ok': 1, 'data': {'cards': []}}),
            httpx.Response(200, json={'accessJwt': 'fixture'}),
            httpx.Response(200, json={'posts': []}),
        ]
        with patch.object(self.store, 'pending_thepaper_articles_for_comments') as pending:
            summaries = [
                await self.collect(sources=['google_news']),
                await self.collect(sources=[], social_platform='weibo'),
                await self.collect(social_only=True, social_platform='bluesky', start=START, end=END),
                await self.collect(sources=[]),
            ]
            pending.assert_not_called()
        for summary in summaries:
            self.assertEqual(summary['errors'], [])
            self.assertEqual(summary['search_errors'], [])
        self.assertEqual(self.handler.call_count, 4)
        self.assertEqual(self.audit(), [(s, 'completed', None) for s in ('google_news', 'weibo', 'bluesky')])
        self.assertEqual([c.kwargs['proxy'] for c in self.client.call_args_list], [None] * 3)

    async def test_news_upgrade_and_optional_comment_failure(self):
        self.store.upsert_news('fixture', [ARTICLE])
        full = {**ARTICLE, 'content_scope': 'full_text', 'content': 'full body'}
        with patch.object(ingest, 'collect_topic_news', return_value={'ok': True, 'data': {'items': [full]}}), \
                patch.object(ingest, 'collect_post_interactions', side_effect=RuntimeError(SECRET)):
            result = await self.collect(sources=['thepaper'], strict_collection=False)
            strict = await self.collect(sources=['thepaper'])
        row = self.store.conn.execute('SELECT content_scope, content FROM news_articles').fetchone()
        self.assertEqual(tuple(row), ('full_text', 'full body'))
        self.assertEqual(result['news_duplicates'], 1)
        self.assertEqual(strict['search_errors'], [])
        self.assertEqual(strict['errors'], ['thepaper_comments:UPSTREAM_ERROR'])
        self.assertEqual(self.audit()[-1][1], 'failed')
        self.assertNotIn('private.invalid', repr((strict, self.audit())))

    async def test_late_news_failure_retains_hits_but_detail_failure_is_not_core(self):
        page = {'data': {'list': [{'contId': '1', 'summary': 'snippet'}]}}
        self.handler.side_effect = [httpx.Response(200, json=page), httpx.ConnectError(SECRET),
                                   httpx.Response(503, text=SECRET)]
        result = await self.collect(sources=['thepaper'], max_comment_articles=0)
        self.assertEqual(result['news_inserted'], 1)
        self.assertEqual(result['search_errors'], ['thepaper:PAGE_FAILED'])
        self.assertEqual(self.audit()[0][1], 'partial')
        self.assertNotIn('fixture-secret', repr((result, self.audit())))

    async def test_partial_includes_failed_source_even_if_other_source_empty(self):
        def handle(request):
            if request.url.host == 'news.google.com':
                return httpx.Response(200, text='<rss><channel/></rss>')
            return httpx.Response(200, json={'response': {'status': 'error', 'message': SECRET}})

        self.handler.side_effect = handle
        result = await self.collect(sources=['guardian', 'google_news'])
        self.assertEqual(result['news_fetched'], 0)
        self.assertEqual(result['search_errors'], ['guardian:UPSTREAM_ERROR'])
        self.assertEqual(self.audit()[0][1], 'partial')

    async def test_news_cap_after_url_dedup_and_second_page_failure(self):
        def page(ids, pages=1):
            rows = [{'id': i, 'webUrl': f'https://example.invalid/{i}'} for i in ids]
            return httpx.Response(200, json={'response': {'results': rows, 'pages': pages}})

        self.handler.side_effect = [page('aa'), page('ab'), page('a', 2), httpx.ReadTimeout(SECRET)]
        result = await self.collect(sources=['guardian'], queries=['a', 'b', 'c'], max_articles_per_query=1)
        self.assertEqual(result['search_errors'], ['guardian:TRUNCATED', 'guardian:PAGE_FAILED'])
        self.assertEqual([r[1] for r in self.audit()], ['completed', 'partial', 'partial'])
        self.assertEqual(result['news_fetched'], 3)

    async def test_social_batches_and_non_strict_default(self):
        failure = {'ok': False, 'error': {'message': SECRET, 'code': SECRET}}
        with patch.object(ingest, 'collect_social_posts', side_effect=[failure, RuntimeError(SECRET)]) as collect:
            result = await ingest.ingest_topic(self.store, topic='fixture', queries=list('abcdefghi'),
                                               social_only=True, social_platform='weibo', max_social_posts=100000)
        self.assertEqual([len(c.kwargs['queries']) for c in collect.await_args_list], [8, 1])
        self.assertEqual([c.kwargs['max_posts'] for c in collect.await_args_list], [100000, 100000])
        self.assertEqual(result['search_errors'], [])
        self.assertEqual(len(result['errors']), 2)
        self.assertNotIn('private.invalid', repr((result, self.audit())))

    async def test_bluesky_daily_cursors_duplicate_page_and_late_failure(self):
        def page(key, cursor):
            return httpx.Response(200, json={'posts': [{'uri': 'at://fixture/' + key}], 'cursor': cursor})

        self.handler.side_effect = [
            httpx.Response(200, json={'accessJwt': 'fixture'}), page('1', 'a'), page('1', 'b'),
            page('2', None), page('3', 'a'), httpx.Response(401, text=SECRET),
        ]
        result = await self.collect(sources=[], social_platform='bluesky', start=START,
                                    end='2026-10-03T00:00:00Z', max_social_posts=100000)
        params = [c.args[0].url.params for c in self.handler.call_args_list[1:]]
        self.assertEqual([p['since'] for p in params], [START] * 3 + [END] * 2)
        self.assertEqual([p.get('cursor') for p in params], [None, 'a', 'b', None, 'a'])
        self.assertTrue(all(p['limit'] == '100' for p in params))
        self.assertEqual(result['social_inserted'], 3)
        self.assertEqual(result['search_errors'], ['bluesky:UNAUTHORIZED'])
        self.assertEqual(self.audit()[0][1], 'partial')

    async def test_bluesky_all_failed_and_cap_do_not_look_empty(self):
        with patch.object(social, '_session', return_value='fixture'):
            self.handler.side_effect = [
                httpx.Response(429, text=SECRET),
                httpx.Response(200, json={'posts': [{'uri': 'at://fixture/1'}], 'cursor': 'more'}),
            ]
            params = dict(social_only=True, social_platform='bluesky', start=START, end=END)
            failure = await self.collect(**params)
            capped = await self.collect(**params, max_social_posts=1)
        self.assertEqual(failure['search_errors'], ['bluesky:UPSTREAM_ERROR'])
        self.assertEqual(capped['search_errors'], ['bluesky:TRUNCATED'])
        self.assertEqual(self.handler.call_count, 2)
        self.assertEqual([r[1] for r in self.audit()], ['failed', 'partial'])

    async def test_weibo_skips_cards_without_time_or_text(self):
        bad = ('<!--card-wrap--><div action-type="feed_list_item" mid="9">'
               '<p node-type="feed_list_content">无时间</p></div>')
        self.handler.side_effect = [
            httpx.Response(200, text=bad + web_card(3, '08:20')), empty_web()]
        result = await self.collect(sources=[], social_platform='weibo', start=START,
                                    end='2026-10-01T01:00:00Z')
        self.assertEqual(result['search_errors'], [])
        self.assertEqual(result['social_inserted'], 1)

    async def test_weibo_window_resume(self):
        params = dict(sources=[], social_platform='weibo', start=START, end='2026-10-01T02:00:00Z')
        self.handler.side_effect = [
            httpx.Response(200, text=web_card(2, '09:10')),
            httpx.Response(200, text=web_card(1, '08:10')), empty_web(),
            httpx.Response(418), httpx.Response(418), httpx.Response(418)]
        first = await self.collect(**params)
        self.assertEqual(first['search_errors'], ['weibo:RATE_LIMITED'])
        self.assertEqual(first['social_inserted'], 1)
        self.assertEqual(self.handler.call_args_list[0].args[0].url.params['page'], '50')
        self.handler.reset_mock()
        self.handler.side_effect = [httpx.Response(200, text=web_card(2, '09:10')), empty_web()]
        second = await self.collect(**params)
        self.assertEqual(second['social_inserted'], 1)
        self.assertEqual(second['weibo_windows'], {'completed': 2})
        self.assertEqual(self.handler.call_count, 2)
        self.assertEqual(self.handler.call_args.args[0].url.params['timescope'],
                         'custom:2026-10-01-09:2026-10-01-10')
        self.assertEqual(self.store.conn.execute('SELECT count(*) FROM social_posts').fetchone()[0], 2)
        self.assertEqual((await self.collect(**params))['social_inserted'], 0)
        self.assertEqual(self.handler.call_count, 2)

    async def test_weibo_capped_hour_is_audited_without_permanent_retry(self):
        self.handler.side_effect = [httpx.Response(200, text=web_card(i, '08:15')) for i in (1, 2)]
        with patch('crawl_demo.weibo_search.WEB_LIMIT', 2):
            result = await self.collect(sources=[], social_platform='weibo', start=START,
                                        end='2026-10-01T01:00:00Z')
        self.assertEqual(result['search_errors'], [])
        self.assertEqual(self.audit(), [('weibo', 'partial', 'weibo:PAGE_LIMIT')])
        self.assertEqual(result['weibo_windows'], {'PAGE_LIMIT': 1})

    async def test_weibo_combined_half_open_dedup(self):
        self.settings['WEIBO_SEARCH_MODE'] = 'web+ajax'
        rows = [{'mid': mid, 'created_at': 'Thu Oct 01 08:15:00 +0800 2026',
                 'text_raw': 'ajax'} for mid in ('1', '3')]
        self.handler.side_effect = [
            httpx.Response(200, text=web_card(9, '08:45')),
            httpx.Response(200, text=web_card(1, '08:15') + web_card(2, '08:30')), empty_web(),
            httpx.Response(200, json={'statuses': rows}), httpx.Response(200, json={'statuses': []})]
        result = await social.collect_social_posts('task', 'weibo', ['q'],
                                                   '2026-10-01T00:15:00Z', '2026-10-01T00:30:00Z')
        posts = result['data']['posts']
        self.assertEqual([p['post_id'] for p in posts], ['1', '3'])
        self.assertEqual(posts[0]['text'], '完整 & 正文')
        self.assertEqual(posts[0]['post_time'], '2026-10-01T00:15:00Z')

    async def test_weibo_probe_and_page_share_budget(self):
        self.handler.side_effect = [empty_web(), httpx.Response(200, text=web_card(1, '08:01'))]
        caps = {'weibo.search': 2}
        with TemporaryDirectory() as tmp:
            ledger = benchmark_io.Ledger(Path(tmp), 'A', caps)
            with ledger.scope('weibo', 'q', 1, caps):
                result = await social.collect_social_posts('task', 'weibo', ['q'], START, END)
            self.assertEqual(ledger.used['weibo.search'], 2)
            self.assertIn(('weibo', 'weibo:1'), ledger.observed)
        self.assertEqual(result['data']['count'], 1)
        self.assertEqual(result['data']['limitations'], ['BUDGET_EXHAUSTED'])

    async def test_weibo_invalid_html_and_login_are_not_empty(self):
        self.handler.side_effect = [httpx.Response(200, text=SECRET)] * 3
        invalid = await self.collect(sources=[], social_platform='weibo', start=START, end=END)
        self.assertEqual(invalid['search_errors'], ['weibo:UPSTREAM_ERROR'])
        self.handler.side_effect = [
            httpx.Response(302, headers={'Location': 'https://passport.weibo.com/'})]
        login = await self.collect(sources=[], social_platform='weibo', start=START, end=END)
        self.assertEqual(login['search_errors'], ['weibo:UNAUTHORIZED'])

    async def test_weibo_out_of_window_and_login_failure_after_hit(self):
        self.settings['WEIBO_SEARCH_MODE'] = 'mobile'
        def page(mid, when):
            card = {'mblog': {'id': mid, 'created_at': when}}
            return httpx.Response(200, json={'ok': 1, 'data': {'cards': [card]}})

        self.handler.side_effect = [page('new', END), page('hit', START),
                                   httpx.Response(200, json={'ok': -100, 'msg': SECRET})]
        result = await self.collect(sources=[], social_platform='weibo', start=START, end=END)
        self.assertEqual(result['search_errors'], ['weibo:UNAUTHORIZED'])
        self.assertEqual(result['social_inserted'], 1)
        self.assertEqual(self.audit()[0][1], 'partial')

    async def test_weibo_page_limit(self):
        def handle(request):
            card = {'mblog': {'id': request.url.params['page']}}
            return httpx.Response(200, json={'ok': 1, 'data': {'cards': [card]}})

        self.handler.side_effect = handle
        result = await self.collect(sources=[], social_platform='weibo', max_social_posts=100000)
        self.assertEqual(self.handler.call_count, 200)
        self.assertEqual(result['social_inserted'], 200)
        self.assertEqual(result['search_errors'], ['weibo:PAGE_LIMIT'])

    async def test_weibo_long_text_is_optional_but_invalid_search_is_not(self):
        card = {'mblog': {'id': '1', 'isLongText': True, 'text': 'short'}}
        self.handler.side_effect = [
            httpx.Response(200, json={'ok': 1, 'data': {'cards': [card]}}),
            httpx.Response(200, json={'ok': 1, 'data': {'cards': []}}),
            httpx.ReadTimeout(SECRET), httpx.Response(200, text=SECRET),
        ]
        result = await self.collect(sources=[], social_platform='weibo')
        self.assertEqual(result['social_inserted'], 1)
        self.assertEqual(result['search_errors'], [])
        failed = await self.collect(sources=[], social_platform='weibo')
        self.assertEqual(failed['search_errors'], ['weibo:UPSTREAM_ERROR'])
        self.assertNotIn('fixture-secret', repr(self.audit()))

    async def test_bluesky_budget_preserves_day_order_and_observations(self):
        caps = {'bluesky.auth': 1, 'bluesky.search': 1}
        ledger = benchmark_io.Ledger(Path('.'), 'fixture', caps)
        ledger.log = Mock()
        self.handler.side_effect = [
            httpx.Response(200, json={'accessJwt': 'fixture'}),
            httpx.Response(200, json={'posts': [{'uri': 'at://fixture/x'}]}),
        ]
        with ledger.scope('bluesky', 'q', 1, caps):
            result = await social.collect_social_posts('fixture', 'bluesky', ['q'], start=START,
                                                       end='2026-10-04T00:00:00Z', max_posts=100000)
        self.assertEqual(result['data']['count'], 1)
        self.assertEqual(self.handler.call_args.args[0].url.params['since'], END)
        self.assertEqual(dict(ledger.used), caps)
        self.assertIn(('bluesky', 'at://fixture/x'), ledger.observed)
        self.assertIn('budget_blocks', [c.args[0] for c in ledger.log.call_args_list])

    async def test_ledger_counts_retries_and_keeps_results_on_budget_stop(self):
        caps = {'thepaper.search': 2}
        ledger = benchmark_io.Ledger(Path('.'), 'fixture', caps)
        ledger.log = Mock()
        self.handler.side_effect = [
            httpx.Response(403), httpx.Response(200, json={'data': {'list': [{'contId': '17'}]}}),
        ]
        with ledger.scope('thepaper', 'q', 1, caps):
            result = await news.collect_topic_news('fixture', ['q'], sources=['thepaper'],
                                                   max_articles=100000, fetch_full_text=False)
        self.assertTrue(result['ok'])
        self.assertEqual(result['data']['accepted_count'], 1)
        self.assertEqual(ledger.used['thepaper.search'], 2)
        self.assertEqual(self.handler.call_count, 2)
        self.assertIn(('thepaper', 'thepaper:17'), ledger.observed)
        self.assertIn('budget_blocks', [c.args[0] for c in ledger.log.call_args_list])
