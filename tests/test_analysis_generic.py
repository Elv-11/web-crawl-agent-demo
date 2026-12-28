import io
import json
import logging
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from crawl_demo import chain, demo, entities, page, sentiment, topics
from crawl_demo.storage import CorpusStore


class GenericAnalysisTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = CorpusStore(':memory:')
        self.addCleanup(self.store.close)
        self.topic = 'transit'
        self.desc = '城市交通调整'
        self.catalog = {'topic': self.topic, 'events': [
            {'id': 'E1', 'label': '地铁延时', 'docs': ['post:p'], 'doc_count': 1, 'date': '2024-04-02'},
        ]}
        self.store.upsert_social_posts(self.topic, [{
            'post_id': 'p', 'platform': 'forum', 'text': '支持地铁延时。', 'post_time': '2024-04-02T01:00:00Z',
        }])
        post_id = self.store.conn.execute('SELECT id FROM social_posts').fetchone()[0]
        self.store.upsert_quality_scores(self.topic, sentiment.SCORER_VERSION, [{
            'target_table': 'social_posts', 'target_id': post_id, 'label': 'keep',
            'info_score': 1, 'rel_score': 1, 'reasons': [],
        }])
        # Even an unexpected LLM call must not access a client or configuration.
        self.request = self.enterContext(patch.object(chain, '_request_llm', new_callable=AsyncMock))
        self.request.return_value = {}
        self.enterContext(patch.object(chain, '_dump_pairs', side_effect=AssertionError('unexpected write')))
        for module in (chain, entities, topics, sentiment, demo):
            self.enterContext(patch.object(module, 'load_catalog', side_effect=AssertionError('unexpected read')))

    def assemble(self, **kwargs):
        with patch.object(demo, '_optional', side_effect=AssertionError('unexpected read')):
            return demo.build(self.topic, self.store, '2024-04-01', '2024-04-03', self.desc, 10,
                              catalog=self.catalog, **kwargs)

    def test_heat_uses_utc_day_before_window_filter(self):
        self.store.conn.execute("UPDATE social_posts SET platform='weibo', post_time='2024-04-02T01:00:00+08:00'")
        result = demo.heat(self.store, self.topic, '2024-04-01', '2024-04-02')
        self.assertEqual(result['days'], ['2024-04-01'])
        self.assertEqual(result['series']['weibo'], [1])
        self.assertEqual(demo.heat(self.store, self.topic, '2024-04-02', '2024-04-03')['totals']['weibo'], 0)

    async def test_in_memory_pipeline_and_target(self):
        original = deepcopy(self.catalog)
        graph = (await chain.build_chain(self.store, self.topic, catalog=self.catalog,
                                         dump_pairs=False)).model_dump(mode='json')
        quote = graph['nodes'][0]['evidence_quotes'][0]['text']
        self.request.side_effect = [
            {'topics': [{'label': '运行时间', 'examples': [0]}]},
            {'assign': [{'i': 0, 'topics': ['T1']}]},
            {'items': [{'i': 0, 'entities': [{'name': '市交委', 'type': '机构'}]}]},
            {'items': [{'i': 0, 'sentiment': '正面', 'stance': '支持'}]},
        ]
        groups = await topics.build(self.topic, self.desc, 10, catalog=self.catalog, chain=graph)
        self.assertEqual(groups['flow']['path'], ['T1'])
        names = await entities.build(self.topic, self.desc, 10, {'E1': quote}, catalog=self.catalog,
                                     alias_groups=[('机构', '市交通委员会', ['市交委'])])
        self.assertEqual(names['entities'][0]['name'], '市交通委员会')
        self.assertEqual(names['event_entity']['E1'][0]['id'], names['entities'][0]['id'])
        self.assertIn(quote, self.request.await_args_list[2].args[1])
        scores = await sentiment.run(self.store, self.topic, self.desc, 10, 1,
                                     target='延长运营时间', catalog=self.catalog)
        self.assertIn('延长运营时间', self.request.await_args.args[0])
        self.assertEqual(scores['target'], '延长运营时间')
        self.assertEqual(scores['by_event']['E1']['stance'], {'支持': 1})
        self.assertEqual(self.catalog, original)
        data = self.assemble(chain=graph, topics=groups, entities=names, sentiment=scores)
        self.assertEqual(data['events'][0]['lane'], '运行时间')
        self.assertEqual(data['events'][0]['quotes'][0]['text'], quote)
        self.assertEqual(data['heat']['totals']['forum'], 1)
        self.assertNotIn('items', data['sentiment'])
        self.assertIn('items', scores)
        output = page.render(data)
        for old in ('黄仁勋', '芯片出口管制', '29%', '约四成'):
            self.assertNotIn(old, output)
            self.assertNotIn(old, str(self.request.await_args_list))
        self.assertIn('延长运营时间', output)

    async def test_default_target_and_legacy_stances(self):
        self.request.return_value = {'items': [{'i': 0, 'sentiment': '负面', 'stance': '反对黄仁勋'}]}
        scores = await sentiment.run(self.store, self.topic, self.desc, 1, 1, catalog=self.catalog)
        self.assertEqual(scores['target'], self.desc)
        self.assertIn('分析目标：' + self.desc, self.request.await_args.args[0])
        self.assertEqual(scores['items'][0]['stance'], '反对')
        self.assertEqual(scores['overall']['stance'], {'反对': 1})
        self.assertIn('反对', scores['by_event']['E1']['quotes'])

        historical = {'overall': {'stance': {'支持黄仁勋': 2, '支持': 1}},
                      'by_event': {'E1': {'stance': {'与人物无关': 1},
                                          'quotes': {'与人物无关': [{'text': '原句'}]}}}}
        data = self.assemble(sentiment=historical)
        self.assertEqual(data['sentiment']['overall']['stance'], {'支持': 3})
        self.assertEqual(data['sentiment']['by_event']['E1']['quotes']['与目标无关'][0]['text'], '原句')
        self.assertIn('支持黄仁勋', historical['overall']['stance'])
        html = page.render({**data, 'sentiment': historical})
        self.assertNotIn('支持黄仁勋', html)
        self.assertNotIn('与人物无关', html)

    def test_absent_modules_never_read_other_runs(self):
        data = self.assemble()
        for key in ('chain', 'topics', 'entities', 'sentiment'):
            self.assertIsNone(data[key])
        self.assertEqual(data['lanes'], ['未归类'])
        self.assertEqual(data['catalog']['event_count'], 1)
        with self.assertRaises(ValueError):
            self.assemble(chain={'topic': 'other'})
        html = page.render({**data, 'topic': 'A & B', 'description': '</script>内容'})
        self.assertIn('A &amp; B', html)
        self.assertNotIn('</script>内容', html)
        self.assertIn(r'\u003c/script>内容', html)

    def test_root_uses_only_this_runs_files(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        args = (self.topic, self.store, '2024-04-01', '2024-04-03', self.desc, 10)
        with self.assertRaises(FileNotFoundError):
            demo.build(*args, root=root)
        (root / 'events').mkdir()
        (root / 'events' / 'transit_catalog.json').write_text(json.dumps(self.catalog), encoding='utf-8')
        for name in ('chain', 'entities', 'topics', 'sentiment'):
            (root / name).mkdir()
            (root / name / 'transit.json').write_text(json.dumps({'topic': self.topic}), encoding='utf-8')
        data = demo.build(*args, root=root)
        for name in ('chain', 'entities', 'topics', 'sentiment'):
            self.assertIsNotNone(data[name])
        with patch.object(demo, 'CHAIN_DIR', root / 'chain'):
            other = root / 'other'
            (other / 'events').mkdir(parents=True)
            (other / 'events' / 'transit_catalog.json').write_text(json.dumps(self.catalog), encoding='utf-8')
            self.assertIsNone(demo.build(*args, root=other)['chain'])

    async def test_alias_defaults_and_explicit_opt_out(self):
        self.request.return_value = {'items': [{'i': 0, 'entities': [
            {'name': '芯片', 'type': '产品技术'}, {'name': 'AI芯片', 'type': '产品技术'},
        ]}]}
        catalog = {'events': self.catalog['events']}
        current = await entities.build(self.topic, self.desc, 10, {}, catalog=catalog)
        self.assertEqual(len(current['entities']), 2)
        self.assertEqual(len(entities.remap(json.loads(json.dumps(current)))['entities']), 2)
        legacy = await entities.build('jensen_rumor_geopolitics', self.desc, 10, {}, catalog=catalog)
        self.assertEqual(len(legacy['entities']), 1)
        self.assertEqual(len(legacy['event_entity']['E1']), 1)
        explicit = await entities.build('jensen_rumor_geopolitics', self.desc, 10, {}, catalog=catalog,
                                        alias_groups=[])
        self.assertEqual(len(explicit['entities']), 2)

    async def test_generic_terms_are_local_to_each_graph(self):
        catalog = {'events': [
            {'id': str(i), 'label': label, 'date': '2024-04-02', 'docs': ['post:p'], 'doc_count': 1}
            for i, label in enumerate(('NVIDIA Alpha', 'NVIDIA Bravo'))
        ]}
        docs = [{'ref': 'post:p', 'text': 'NVIDIA'}]

        async def graph(topic, terms=None):
            return await chain.build_chain(self.store, topic, catalog=catalog, generic_terms=terms,
                                           dump_pairs=False, use_llm=False)

        with patch.object(chain, '_load_docs', return_value=docs):
            for output in (await graph(self.topic, ['Nvidia']), await graph('jensen_rumor_geopolitics')):
                self.assertFalse(output.nodes[0].evidence_quotes)
                self.assertFalse(output.edges)
            for output in (await graph(self.topic), await graph('jensen_rumor_geopolitics', [])):
                self.assertTrue(output.nodes[0].evidence_quotes)
                self.assertEqual(len(output.edges), 1)
        self.request.assert_not_awaited()

    async def test_bad_or_partial_relation_batches_do_not_create_rule_only_edges(self):
        catalog = {'events': [
            {'id': str(i), 'label': label, 'date': '2024-04-02', 'docs': ['post:p'], 'doc_count': 1}
            for i, label in enumerate(('地铁', '延时', '支持'))
        ]}
        self.request.return_value = {'relations': [{'i': 0, 'relation': '未知'}]}
        with self.assertRaises(RuntimeError):
            await chain.build_chain(self.store, self.topic, catalog=catalog, dump_pairs=False)
        self.request.return_value = {'relations': [{'i': 0, 'relation': '并行'}]}
        graph = await chain.build_chain(self.store, self.topic, catalog=catalog, dump_pairs=False)
        self.assertEqual([edge.llm_relation for edge in graph.edges], ['concurrent'])

    async def test_failures_are_sanitized_and_unparsed_rows_are_counted(self):
        marker = 'PRIVATE_NETWORK_DETAIL'

        async def fail(*args, **kwargs):
            logging.getLogger('httpx').warning(marker)
            raise RuntimeError(marker)

        self.request.side_effect = fail
        log = io.StringIO()
        with (self.assertNoLogs('httpx'), redirect_stdout(log), redirect_stderr(log),
              patch.object(chain.asyncio, 'sleep', new_callable=AsyncMock)):
            with self.assertRaises(RuntimeError) as error:
                await chain._llm('system', 'user', tries=2)
            self.assertNotIn(marker, str(error.exception))
            with self.assertRaises(RuntimeError) as error:
                await topics.build(self.topic, self.desc, 10, catalog=self.catalog)
            self.assertNotIn(marker, str(error.exception))
            names = await entities.build(self.topic, self.desc, 10, {}, catalog=self.catalog)
            scores = await sentiment.run(self.store, self.topic, self.desc, 1, 1, catalog=self.catalog)
            catalog = deepcopy(self.catalog)
            catalog['events'].append({**catalog['events'][0], 'id': 'E2', 'label': '支持'})
            with self.assertRaises(RuntimeError) as error:
                await chain.build_chain(self.store, self.topic, catalog=catalog, dump_pairs=False)
            self.assertNotIn(marker, str(error.exception))
        self.assertNotIn(marker, log.getvalue())
        self.assertEqual(names['unparsed_events'], ['E1'])
        self.assertEqual(scores['method']['unparsed'], 1)
        self.assertEqual(scores['overall']['n'], 0)
