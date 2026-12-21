import unittest
from unittest.mock import AsyncMock, patch

from crawl_demo import chain
from crawl_demo.storage import CorpusStore


def event(eid, label, docs, date, doc_count=10, aliases=()):
    return {'id': eid, 'label': label, 'date': date, 'doc_count': doc_count,
            'first_doc_time': f'{date}T00:00:00Z', 'last_doc_time': f'{date}T23:00:00Z',
            'aliases': list(aliases), 'docs': list(docs)}


class ChainGraphTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = CorpusStore(':memory:')
        self.addCleanup(self.store.close)
        self.topic = 'jensen_rumor_geopolitics'

    def add_news(self, name, title, body, timestamp, scope='full_text'):
        self.store.upsert_news(self.topic, [{
            'article_url': f'https://example.invalid/{name}', 'title': title,
            'content': body, 'published_at': timestamp, 'content_scope': scope,
        }])
        return self.store.conn.execute(
            'SELECT id FROM news_articles WHERE article_url_norm = ?',
            (f'https://example.invalid/{name}',)).fetchone()['id']

    # -- 节点 ---------------------------------------------------------------

    async def test_nodes_come_from_the_catalog_with_verbatim_quotes(self):
        nid = self.add_news('a', '董事会启动调查', '董事会启动调查。调查随后引发股价下跌。', '2026-11-10T00:00:00Z')
        events = [event('E0001', '董事会启动调查', [f'news:{nid}'], '2026-11-10')]
        docs = {d['ref']: d for d in chain._load_docs(self.store, self.topic)}
        node = chain.build_nodes(events, docs)[0]
        self.assertEqual((node.node_id, node.node_type, node.label), ('E0001', 'event', '董事会启动调查'))
        self.assertEqual(node.doc_count, 10)
        self.assertEqual(node.event_date, '2026-11-10')
        self.assertTrue(node.evidence_quotes)
        body = self.store.conn.execute('SELECT content FROM news_articles WHERE id = ?', (nid,)).fetchone()['content']
        for quote in node.evidence_quotes:
            self.assertIn(quote.text, body)

    # -- 候选对 + 佐证 ------------------------------------------------------

    async def test_pair_needs_a_shared_document_and_a_supporting_sentence(self):
        a = self.add_news('a', '董事会启动调查', '董事会启动调查。调查随后引发股价下跌。', '2026-11-10T00:00:00Z')
        b = self.add_news('b', '黄仁勋辞任', '黄仁勋辞任。', '2026-11-12T00:00:00Z')
        events = [event('E0001', '董事会启动调查', [f'news:{a}'], '2026-11-10'),
                  event('E0002', '股价下跌', [f'news:{a}'], '2026-11-11'),
                  event('E0003', '黄仁勋辞任', [f'news:{b}'], '2026-11-12')]
        docs = {d['ref']: d for d in chain._load_docs(self.store, self.topic)}
        pairs = chain.candidate_pairs(events, docs)
        self.assertEqual([(p['a']['id'], p['b']['id']) for p in pairs], [('E0001', 'E0002')])
        self.assertTrue(pairs[0]['same_sentence'])
        self.assertIn('引发股价下跌', pairs[0]['quotes'][0].text)

    # -- 规则 ---------------------------------------------------------------

    def pair(self, **kw):
        base = {'a': event('E0001', '董事会启动调查', [], '2026-11-10'),
                'b': event('E0002', '股价下跌', [], '2026-11-11'),
                'quotes': [], 'same_sentence': True, 'co_docs': 3,
                'day_a': '2026-11-10', 'day_b': '2026-11-11', 'days_apart': 1, 'label_sim': 0.0}
        base.update(kw)
        return base

    def test_rule_causal_trigger_sets_direction_from_word_order(self):
        from crawl_demo.evidence import EvidenceQuote
        p = self.pair(quotes=[EvidenceQuote(text='董事会启动调查，随后引发股价下跌。', location='news:1')])
        rule = chain.rule_relation(p)
        self.assertEqual((rule['relation'], rule['direction']), ('causes', 'A->B'))
        p = self.pair(quotes=[EvidenceQuote(text='股价下跌，随后引发董事会启动调查。', location='news:1')])
        rule = chain.rule_relation(p)
        self.assertEqual((rule['relation'], rule['direction']), ('causes', 'B->A'))

    def test_rule_negation_is_an_undirected_contradiction(self):
        from crawl_demo.evidence import EvidenceQuote
        p = self.pair(quotes=[EvidenceQuote(text='英伟达否认董事会启动调查与股价下跌有关。', location='news:1')])
        rule = chain.rule_relation(p)
        self.assertEqual((rule['relation'], rule['direction']), ('contradicts', None))

    def test_rule_time_proximity_is_concurrent_and_far_apart_is_undecided(self):
        from crawl_demo.evidence import EvidenceQuote
        quote = EvidenceQuote(text='董事会启动调查与股价下跌同时被报道。', location='news:1')
        self.assertEqual(chain.rule_relation(self.pair(quotes=[quote]))['relation'], 'concurrent')
        self.assertIsNone(chain.rule_relation(self.pair(quotes=[quote], days_apart=40,
                                                        day_a='2026-09-01', day_b='2026-10-11')))

    def test_rule_same_storyline_plus_time_order_is_advances(self):
        from crawl_demo.evidence import EvidenceQuote
        p = self.pair(a=event('E0001', '英伟达董事会启动调查并支持留任', [], '2026-11-08'),
                      b=event('E0002', '英伟达董事会启动调查并考虑改组', [], '2026-11-20'),
                      quotes=[EvidenceQuote(text='英伟达董事会启动调查并支持留任，之后考虑改组。', location='news:1')],
                      day_a='2026-11-08', day_b='2026-11-20', days_apart=12)
        rule = chain.rule_relation(p)
        self.assertEqual((rule['relation'], rule['direction']), ('advances', 'A->B'))

    # -- 合并 ---------------------------------------------------------------

    def test_merge_agreement_conflict_and_no_relation(self):
        pairs = [self.pair(i=0), self.pair(i=1, a=event('E0003', '甲', [], '2026-11-10'),
                                           b=event('E0004', '乙', [], '2026-11-11')),
                 self.pair(i=2, a=event('E0005', '丙', [], '2026-11-10'),
                           b=event('E0006', '丁', [], '2026-11-11'))]
        rules = [{'relation': 'causes', 'direction': 'A->B', 'trigger': '引发', 'basis': 'r'},
                 {'relation': 'causes', 'direction': 'A->B', 'trigger': '引发', 'basis': 'r'},
                 {'relation': 'concurrent', 'direction': None, 'trigger': None, 'basis': 'r'}]
        llm = {0: {'relation': 'causes', 'direction': 'A->B', 'reason': 'ok'},
               1: {'relation': 'advances', 'direction': 'B->A', 'reason': 'no'},
               2: {'relation': 'none', 'direction': None, 'reason': 'unrelated'}}
        edges = chain.merge_edges(pairs, rules, llm, concurrent_cap=6)
        self.assertEqual(len(edges), 2)
        agreed, conflicted = edges[0], edges[1]
        self.assertEqual((agreed.relation, agreed.directed, agreed.confidence, agreed.conflict),
                         ('causes', True, 'high', False))
        self.assertEqual((conflicted.relation, conflicted.conflict, conflicted.confidence),
                         ('advances', True, 'low'))
        self.assertEqual((conflicted.from_node, conflicted.to_node), ('E0004', 'E0003'))  # B->A 被翻转
        self.assertIn('分歧', conflicted.basis)

    def test_rule_fallback_concurrent_is_not_a_conflict(self):
        pair = self.pair()
        rule = {'relation': 'concurrent', 'direction': None, 'trigger': None, 'basis': 'r'}
        llm = {0: {'relation': 'advances', 'direction': 'A->B', 'reason': '后续'}}
        edge = chain.merge_edges([pair], [rule], llm, concurrent_cap=6)[0]
        self.assertEqual((edge.relation, edge.conflict, edge.confidence), ('advances', False, 'medium'))

    def test_concurrent_edges_are_capped_per_node(self):
        pairs = [self.pair(i=n, a=event('E0001', '甲', [], '2026-11-10'),
                           b=event(f'E{n + 2:04d}', f'事件{n}', [], '2026-11-11'), co_docs=10 - n)
                 for n in range(4)]
        rules = [{'relation': 'concurrent', 'direction': None, 'trigger': None, 'basis': 'r'}] * 4
        llm = {n: {'relation': 'concurrent', 'direction': None, 'reason': ''} for n in range(4)}
        edges = chain.merge_edges(pairs, rules, llm, concurrent_cap=2)
        self.assertEqual(len(edges), 2)
        self.assertEqual({e.co_docs for e in edges}, {10, 9})

    # -- 端到端 -------------------------------------------------------------

    async def test_build_chain_types_edges_and_never_emits_one_without_evidence(self):
        a = self.add_news('a', '董事会启动调查', '董事会启动调查。调查随后引发股价下跌。', '2026-11-10T00:00:00Z')
        b = self.add_news('b', '黄仁勋辞任', '黄仁勋辞任。', '2026-11-12T00:00:00Z')
        catalog = {'events': [event('E0001', '董事会启动调查', [f'news:{a}'], '2026-11-10', doc_count=50),
                              event('E0002', '股价下跌', [f'news:{a}'], '2026-11-11', doc_count=20),
                              event('E0003', '黄仁勋辞任', [f'news:{b}'], '2026-11-12', doc_count=30)]}
        reply = {'relations': [{'i': 0, 'reason': '调查引发下跌', 'relation': '引发', 'direction': 'A->B'}]}
        with patch.object(chain, '_llm_json', new=AsyncMock(return_value=reply)):
            output = await chain.build_chain(self.store, self.topic, catalog=catalog, description='测试专题')
        self.assertEqual([n.node_id for n in output.nodes], ['E0001', 'E0003', 'E0002'])  # 按文档数降序
        self.assertEqual(len(output.edges), 1)
        edge = output.edges[0]
        self.assertEqual((edge.relation, edge.from_node, edge.to_node, edge.directed), ('causes', 'E0001', 'E0002', True))
        self.assertTrue(edge.evidence_quotes)
        self.assertEqual(output.coverage.relation_counts, {'causes': 1})
        self.assertEqual([b.time for b in output.timeline], ['2026-11-10', '2026-11-11', '2026-11-12'])

    async def test_total_llm_failure_raises_instead_of_shipping_rule_only_edges(self):
        a = self.add_news('a', '董事会启动调查', '董事会启动调查。调查随后引发股价下跌。', '2026-11-10T00:00:00Z')
        catalog = {'events': [event('E0001', '董事会启动调查', [f'news:{a}'], '2026-11-10'),
                              event('E0002', '股价下跌', [f'news:{a}'], '2026-11-11')]}
        with patch.object(chain, '_llm', new=AsyncMock(side_effect=RuntimeError('offline'))):
            with self.assertRaises(RuntimeError):
                await chain.build_chain(self.store, self.topic, catalog=catalog, description='测试专题')

    # -- 语料窗口（沿用） ---------------------------------------------------

    async def test_window_is_utc_half_open_for_all_sources_and_comment_ref_resolves(self):
        start, end = '2026-11-08T00:00:00Z', '2026-11-09T00:00:00Z'
        self.add_news('start', '起点', '收录。', '2026-11-08T08:00:00+08:00')
        self.add_news('end', '终点', '排除。', end)
        self.add_news('missing', '无时间', '排除。', None)
        self.store.upsert_social_posts(self.topic, [
            {'platform': 'bluesky', 'post_id': 'before', 'post_time': '2026-11-07T23:59:59Z'},
        ])
        for platform in ('weibo', 'thepaper'):
            self.store.upsert_interactions(self.topic, platform, 'parent', {'replies': [
                {'comment_id': 'same-id', 'text': f'{platform} 评论原文', 'post_time': start},
                {'comment_id': 'end-id', 'text': '窗口外评论', 'post_time': end},
            ]})
        docs = chain._load_docs(self.store, self.topic, start=start, end=end)
        self.assertEqual([d['kind'] for d in docs], ['news', 'comment', 'comment'])
        quotes = chain._extract_quotes(docs, ['评论原文'])
        self.assertEqual(len(quotes), 2)
        for quote in quotes:
            row = self.store.conn.execute('SELECT text FROM interactions WHERE id = ?',
                                          (quote.location.removeprefix('comment:'),)).fetchone()
            self.assertEqual(row['text'], quote.text)
