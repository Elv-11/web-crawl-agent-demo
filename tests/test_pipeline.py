import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from crawl_demo import pipeline


class _FakeChain:
    def model_dump(self, mode='json'):
        return {
            'topic': 'fixture_topic',
            'nodes': [],
            'edges': [],
            'timeline': [],
            'coverage': {},
        }


class _FakeExpander:
    def __init__(self, store, topic, description, start, end, *, root, **kwargs):
        self.topic = topic
        self.root = root
        self.state = {'warnings': []}

    async def run(self):
        state_dir = self.root / 'expand' / self.topic
        state_dir.mkdir(parents=True)
        (state_dir / 'state.json').write_text(
            json.dumps({'topic': self.topic, 'events': {}}),
            encoding='utf-8',
        )
        profile_dir = self.root / 'profiles'
        profile_dir.mkdir(parents=True)
        (profile_dir / f'{self.topic}.json').write_text(
            json.dumps({'anchors': ['fixture']}),
            encoding='utf-8',
        )
        return {'rounds': [], 'stop': 'fixture'}


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def config(self):
        return pipeline.Config(
            topic='fixture_topic',
            description='fixture description',
            start='2026-01-01',
            end='2026-01-02',
            sources=('google_news',),
        )

    async def test_run_writes_all_stages_and_resume_is_idempotent(self):
        cfg = self.config()
        catalog = {
            'topic': cfg.topic,
            'extractor_version': 'fixture',
            'events': [{
                'id': 'E1',
                'label': 'Fixture event',
                'docs': [],
                'doc_count': 0,
            }],
        }
        issues = {
            'topic': cfg.topic,
            'topics': [{
                'id': 'T1',
                'label': 'Fixture topic',
                'description': 'Fixture topic description',
                'events': ['E1'],
                'level': 1,
                'children': [],
            }],
            'event_topic': {'E1': ['T1']},
            'topic_edges': [],
            'flow': {'path': ['T1']},
        }
        people = {'topic': cfg.topic, 'entities': [], 'event_entity': {}}
        opinions = {
            'topic': cfg.topic,
            'method': {'sampled': 0, 'unparsed': 0},
            'overall': {'n': 0},
        }

        with TemporaryDirectory() as temp:
            root = Path(temp)
            with (
                patch.object(pipeline, 'check_environment'),
                patch.object(pipeline.expand, 'Expander', _FakeExpander),
                patch.object(pipeline, 'enrich', new=AsyncMock(return_value={'warnings': []})),
                patch.object(pipeline, 'catalog_for', new=AsyncMock(return_value=catalog)),
                patch.object(pipeline.chain, 'build_chain', new=AsyncMock(return_value=_FakeChain())),
                patch.object(pipeline.topics, 'build', new=AsyncMock(return_value=issues)),
                patch.object(pipeline.entities, 'build', new=AsyncMock(return_value=people)),
                patch.object(pipeline.sentiment, 'run', new=AsyncMock(return_value=opinions)),
            ):
                def fake_render(cfg, output, db):
                    files = pipeline.paths(output, cfg.topic)
                    files['demo'].parent.mkdir(parents=True, exist_ok=True)
                    files['demo'].write_text('{}', encoding='utf-8')
                    files['html'].write_text('<html></html>', encoding='utf-8')
                    return {}

                with patch.object(pipeline, 'render', side_effect=fake_render):
                    report = await pipeline.run(cfg, root)

                self.assertEqual(report['status'], 'complete')
                self.assertEqual(report['done'], list(pipeline.STAGES))
                page = pipeline.paths(root, cfg.topic)['issues']
                html = page.read_text(encoding='utf-8')
                self.assertIn('"title":"fixture description"', html)
                self.assertIn('"start":"2026-01-01T00:00:00Z"', html)
                self.assertIn('id="eventRail"', html)
                self.assertNotIn('/*CASE_DATA*/', html)
                self.assertEqual(report['summary']['timeline_events'], 1)
                self.assertTrue((root / 'run.json').is_file())
                self.assertTrue((root / 'corpus.db').is_file())

                resumed = await pipeline.run(cfg, root, resume=True)
                self.assertEqual(resumed['status'], 'complete')
                self.assertEqual(resumed['done'], list(pipeline.STAGES))

                # A completed run from before the issues stage only needs offline rendering.
                resumed['done'].remove('issues')
                resumed['stage'] = 'demo'
                pipeline.write_json(root / 'run.json', resumed)
                page.unlink()
                with patch.object(pipeline, 'render', side_effect=AssertionError), \
                        patch.object(pipeline, 'check_environment', side_effect=AssertionError):
                    upgraded = await pipeline.run(cfg, root, resume=True)
                self.assertEqual(upgraded['done'], list(pipeline.STAGES))
                self.assertEqual(page.read_text(encoding='utf-8'), html)

    def test_config_rejects_secrets_and_bad_topic(self):
        with self.assertRaises(Exception):
            pipeline.Config(
                topic='bad/topic',
                description='x',
                start='2026-01-01',
                end='2026-01-02',
                api_key='must-not-be-accepted',
            )
