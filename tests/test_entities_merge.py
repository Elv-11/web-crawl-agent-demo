import json
import unittest

from crawl_demo import entities, events


class EntityAliasTests(unittest.TestCase):
    def test_alias_groups_merge_same_entity_only(self):
        docs = {
            'topic': 't',
            'entities': [
                {'id': 'X1', 'name': '霍华德·卢特尼克', 'type': '人物', 'event_count': 1, 'events': ['E1'], 'aliases': []},
                {'id': 'X2', 'name': '卢特尼克', 'type': '人物', 'event_count': 1, 'events': ['E2'], 'aliases': []},
                {'id': 'X3', 'name': '芯片', 'type': '产品技术', 'event_count': 1, 'events': ['E1'], 'aliases': []},
                {'id': 'X4', 'name': 'AI芯片', 'type': '产品技术', 'event_count': 1, 'events': ['E3'], 'aliases': []},
                {'id': 'X5', 'name': '中国', 'type': '机构', 'event_count': 1, 'events': ['E4'], 'aliases': []},
                {'id': 'X6', 'name': '中国外交部', 'type': '机构', 'event_count': 1, 'events': ['E5'], 'aliases': []},
            ],
            'event_entity': {
                'E1': [{'id': 'X1', 'name': '霍华德·卢特尼克', 'type': '人物', 'role': '作证'},
                       {'id': 'X3', 'name': '芯片', 'type': '产品技术', 'role': '标的'}],
                'E2': [{'id': 'X2', 'name': '卢特尼克', 'type': '人物', 'role': ''}],
                'E3': [{'id': 'X4', 'name': 'AI芯片', 'type': '产品技术', 'role': ''}],
                'E4': [{'id': 'X5', 'name': '中国', 'type': '机构', 'role': ''}],
                'E5': [{'id': 'X6', 'name': '中国外交部', 'type': '机构', 'role': ''}],
            },
            'unparsed_events': [],
        }
        out = entities.remap(docs)
        names = {x['name']: x for x in out['entities']}
        self.assertIn('霍华德·卢特尼克', names)
        self.assertEqual(names['霍华德·卢特尼克']['events'], ['E1', 'E2'])
        self.assertIn('AI芯片', names)
        self.assertEqual(names['AI芯片']['events'], ['E1', 'E3'])
        # 机构不做子串合并：「中国」和「中国外交部」仍是两个实体
        self.assertIn('中国', names)
        self.assertIn('中国外交部', names)
        lu = [x for x in out['event_entity']['E2']]
        self.assertEqual(lu[0]['name'], '霍华德·卢特尼克')
        self.assertNotIn('X2', {x['id'] for x in out['entities']})


class ExpandMergeTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_match_and_new_event_keep_top_events_stable(self):
        import asyncio
        catalog = {
            'topic': 't', 'docs_processed': 1, 'event_count': 2,
            'events': [
                {'id': 'E0001', 'label': '董事会启动调查', 'date': '2026-11-10', 'doc_count': 100,
                 'first_doc_time': None, 'last_doc_time': None, 'kinds': {}, 'aliases': [], 'docs': []},
                {'id': 'E0002', 'label': '另一件事', 'date': '2026-11-11', 'doc_count': 50,
                 'first_doc_time': None, 'last_doc_time': None, 'kinds': {}, 'aliases': [], 'docs': []},
            ],
        }
        state = {'events': {
            'R1E001': {'label': '董事会启动调查', 'date': '2026-11-10', 'parent': 'T', 'hop': 1, 'round': 1,
                       'doc_count': 5, 'reason': '', 'gate_reason': ''},
            'R1E002': {'label': '全新事件', 'date': '2026-11-12', 'parent': 'R1E001', 'hop': 2, 'round': 2,
                       'doc_count': 7, 'reason': 'r', 'gate_reason': 'ok'},
        }}
        out = await events.merge_expanded_catalog(catalog, state, use_llm=False)
        self.assertEqual(out['event_count'], 3)
        self.assertEqual(len(out['events'][0]['expand_matches']), 1)
        new = out['events'][2]
        self.assertEqual(new['source'], 'expand')
        self.assertEqual(new['doc_count'], 0)          # 不能挤掉真实头部事件
        self.assertEqual(new['expand']['support_docs'], 7)
        self.assertEqual(new['expand']['parent'], 'E0001')  # parent 映射到事件表 id
        # 再跑一次应当幂等
        out2 = await events.merge_expanded_catalog(out, state, use_llm=False)
        self.assertEqual(out2['event_count'], 3)


if __name__ == '__main__':
    unittest.main()
