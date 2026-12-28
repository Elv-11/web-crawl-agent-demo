"""Run one topic end to end. Benchmark construction and scoring are separate."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from crawl_demo import chain, demo, entities, events, expand, issue_case, page, sentiment, topics
from crawl_demo.enrichment import enrich
from crawl_demo.pipeline_io import read_json, write_json, write_text
from crawl_demo.storage import CorpusStore


class PipelineError(RuntimeError):
    """Operator-facing errors; never include exception bodies from a provider."""


STAGES = (
    'search',
    'enrich',
    'catalog',
    'chain',
    'topics',
    'entities',
    'sentiment',
    'demo',
    'issues',
)


class Config(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True, frozen=True)

    topic: str = Field(pattern=r'^[\p{L}\p{N}_-]{1,80}$')
    description: str = Field(min_length=1)
    start: str
    end: str
    sources: tuple[str, ...] = expand.SOURCES
    target: str | None = Field(default=None, min_length=1)
    generic_terms: tuple[str, ...] | None = None
    alias_groups: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    max_rounds: int = Field(default=expand.MAX_ROUNDS, ge=1)
    min_gain: float = Field(default=expand.MIN_GAIN, ge=0, le=1)
    max_social_posts: int = Field(default=100000, ge=1, le=100000)
    max_articles: int = Field(default=100000, ge=1, le=100000)
    graph_events: int = Field(default=136, ge=1)
    topic_events: int = Field(default=400, ge=1)
    sentiment_total: int = Field(default=5000, ge=1)
    sentiment_per_event: int = Field(default=20, ge=1)
    concurrency: int = Field(default=4, ge=1, le=32)

    @field_validator('start', 'end')
    @classmethod
    def utc(cls, value: str) -> str:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if dt.microsecond or (dt.tzinfo is None and len(value) != 10):
            raise ValueError('use YYYY-MM-DD or timezone-aware whole seconds')
        return dt.replace(tzinfo=dt.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')

    @model_validator(mode='after')
    def check(self) -> Config:
        if self.start >= self.end:
            raise ValueError('start must be before end')
        if not self.sources or set(self.sources) - set(expand.SOURCES) or len(set(self.sources)) != len(self.sources):
            raise ValueError('sources must be a non-empty selection without duplicates')
        return self


def check_environment(cfg: Config, *, need_sources: bool) -> None:
    required = ['LLM_MODEL', 'LLM_API_KEY']
    if need_sources:
        for source, names in {'bluesky': ['BSKY_HANDLE', 'BSKY_APP_PASSWORD'],
                              'guardian': ['GUARDIAN_API_KEY'], 'weibo': ['WEIBO_COOKIE']}.items():
            if source in cfg.sources:
                required.extend(names)
    missing = [k for k in required if not os.getenv(k, '').strip()]
    if missing:
        raise PipelineError('缺少环境变量：' + ', '.join(missing))


def paths(root: Path, topic: str) -> dict[str, Path]:
    return {
        'search': root / 'expand' / topic / 'state.json',
        'enrich': root / 'enrichment.json',
        'catalog': root / 'events' / f'{topic}_catalog.json',
        **{name: root / name / f'{topic}.json' for name in ('chain', 'topics', 'entities', 'sentiment', 'demo')},
        'html': root / 'demo' / f'{topic}.html',
        'issues': root / 'demo' / f'{topic}_issues.html',
    }


def load_config(path: Path) -> Config:
    """Load only the public run configuration from JSON."""
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise PipelineError('找不到配置文件') from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError('配置文件不是有效 JSON') from exc

    if not isinstance(raw, dict):
        raise PipelineError('配置文件顶层必须是 JSON 对象')
    try:
        return Config.model_validate(raw)
    except ValidationError as exc:
        fields = []
        for error in exc.errors():
            loc = '.'.join(str(part) for part in error.get('loc', ()))
            fields.append(f'{loc or "config"}: {error.get("msg", "invalid")}')
        raise PipelineError('配置校验失败：' + '; '.join(fields)) from None


def load_environment(
    *,
    env_file: Path = Path('.env'),
    social_env_file: Path = Path('.env.social'),
) -> None:
    """Load both environment files without echoing their contents."""
    load_dotenv(env_file)
    load_dotenv(social_env_file)


def topic_relations(result: dict, graph: dict, catalog: dict) -> dict:
    if not result.get('topics'):
        raise PipelineError('未能将事件归入议题，请检查议题抽取输出')
    result['topic_edges'] = topics.topic_edges(result, graph)
    result['flow'] = topics.topic_flow(result, graph, catalog)
    return result


async def catalog_for(store: CorpusStore, cfg: Config, state: dict) -> dict:
    stats = await events.extract(store, cfg.topic, cfg.description, cfg.concurrency, start=cfg.start, end=cfg.end)
    if stats['failed_chunks']:
        raise PipelineError(f"事件抽取未完成：{stats['failed_chunks']} 批待重试，已成功的文档已缓存")
    if not stats['docs_total']:
        raise PipelineError('当前窗口没有可分析的材料，请检查来源和质量结果')
    items = await events.canonicalize(store, cfg.topic, cfg.description, cfg.concurrency)
    times = {d['ref']: d['time'] for d in chain._load_docs(store, cfg.topic, start=cfg.start, end=cfg.end)}
    catalog = events.build_catalog(store, cfg.topic, items, times=times)
    catalog = await events.merge_expanded_catalog(catalog, state, concurrency=cfg.concurrency, times=times)
    if not catalog['events']:
        raise PipelineError('没有带原文引用的事件')
    return catalog


def render(cfg: Config, root: Path, db: Path) -> dict:
    files = paths(root, cfg.topic)
    data = demo.build(cfg.topic, str(db), cfg.start, cfg.end, cfg.description, cfg.graph_events, root=root)
    write_json(files['demo'], data)
    write_text(files['html'], page.render(data))
    return data


def summary(catalog: dict, graph: dict, issues: dict, people: dict, opinions: dict) -> dict:
    return {
        'events': len(catalog['events']), 'nodes': len(graph['nodes']), 'edges': len(graph['edges']),
        'topics': len(issues['topics']), 'topic_edges': len(issues['topic_edges']),
        'entities': len(people['entities']), 'unparsed_entities': len(people.get('unparsed_events', [])),
        'sentiment_sampled': opinions['method']['sampled'], 'sentiment_labelled': opinions['overall']['n'],
    }


async def run(cfg: Config, root: Path, *, resume: bool = False) -> dict:
    """Only advance a checkpoint after its output is durable."""
    manifest = root / 'run.json'
    db = root / 'corpus.db'
    files = paths(root, cfg.topic)
    config = cfg.model_dump(mode='json')
    if resume:
        if not manifest.is_file():
            raise PipelineError('找不到该运行的 run.json，首次运行请去掉 --resume')
        report = read_json(manifest)
        if report.get('mode') != 'live' or report.get('config') != config:
            raise PipelineError('配置与已有运行不符，请换一个空输出目录')
        if not db.is_file():
            raise PipelineError('缺少原运行数据库，不能续跑')
        for name in report['done']:
            if not files[name].is_file():
                raise PipelineError(f'缺少已完成阶段的产物：{name}')
        if report['status'] in ('complete', 'complete_with_warnings') and 'issues' in report['done']:
            return report
    else:
        if root.exists() and any(root.iterdir()):
            raise PipelineError('输出目录非空，请用 --resume 或指定新的 --output')
        report = {'mode': 'live', 'config': config, 'done': [], 'warnings': []}
    if 'sentiment' not in report['done']:
        check_environment(cfg, need_sources='enrich' not in report['done'])
    root.mkdir(parents=True, exist_ok=True)

    def begin(stage: str) -> None:
        report.update(stage=stage, status='running')
        report.pop('error', None)
        write_json(manifest, report)
        print(f'[pipeline] {stage}', flush=True)

    def finish(stage: str, value: dict | None = None) -> None:
        if value is not None:
            write_json(files[stage], value)
        report['done'].append(stage)
        write_json(manifest, report)

    done = report['done']
    try:
        with CorpusStore(db) as store:
            if 'search' not in done:
                begin('search')
                search = expand.Expander(store, cfg.topic, cfg.description, cfg.start, cfg.end, root=root,
                                         sources=cfg.sources, max_rounds=cfg.max_rounds, min_gain=cfg.min_gain,
                                         max_articles=cfg.max_articles, max_social_posts=cfg.max_social_posts)
                report['search'] = await search.run()
                report['warnings'].extend(search.state.get('warnings', []))
                finish('search')
            state = read_json(files['search'])
            profile = read_json(root / 'profiles' / f'{cfg.topic}.json')
            if 'enrich' not in done:
                begin('enrich')
                platforms = [s for s in cfg.sources if s in expand.SOCIAL]
                enriched = await enrich(store, cfg.topic, platforms, profile, start=cfg.start, end=cfg.end)
                report['warnings'].extend(enriched['warnings'])
                finish('enrich', enriched)
            if 'catalog' not in done:
                begin('catalog')
                finish('catalog', await catalog_for(store, cfg, state))
            catalog = read_json(files['catalog'])
            if 'chain' not in done:
                begin('chain')
                terms = cfg.generic_terms if cfg.generic_terms is not None else profile['anchors']
                result = await chain.build_chain(store, cfg.topic, catalog=catalog, description=cfg.description,
                                                 limit=cfg.graph_events, start=cfg.start, end=cfg.end,
                                                 generic_terms=terms, dump_pairs=False)
                finish('chain', result.model_dump(mode='json'))
            graph = read_json(files['chain'])
            if 'topics' not in done:
                begin('topics')
                issues = await topics.build(cfg.topic, cfg.description, cfg.topic_events, catalog=catalog)
                finish('topics', topic_relations(issues, graph, catalog))
            if 'entities' not in done:
                begin('entities')
                quotes = {n['node_id']: n['evidence_quotes'][0]['text'] for n in graph['nodes']
                          if n.get('evidence_quotes')}
                people = await entities.build(cfg.topic, cfg.description, cfg.graph_events, quotes,
                                              catalog=catalog, alias_groups=cfg.alias_groups)
                if people.get('unparsed_events'):
                    report['warnings'].append(f"未提取到实体的事件：{len(people['unparsed_events'])}")
                finish('entities', people)
            if 'sentiment' not in done:
                begin('sentiment')
                opinions = await sentiment.run(store, cfg.topic, cfg.description, cfg.sentiment_total,
                                               cfg.sentiment_per_event, catalog=catalog, target=cfg.target,
                                               start=cfg.start, end=cfg.end)
                if opinions['method']['sampled'] and not opinions['overall']['n']:
                    raise PipelineError('情感分析没有返回有效结果')
                if opinions['method']['unparsed']:
                    report['warnings'].append(f"未打标的社媒材料：{opinions['method']['unparsed']}")
                finish('sentiment', opinions)
        if 'demo' not in done:
            begin('demo')
            render(cfg, root, db)
            finish('demo')
        report['summary'] = summary(catalog, graph, *(read_json(files[k]) for k in ('topics', 'entities', 'sentiment')))
        begin('issues')
        report['summary'].update(issue_case.render_pipeline(cfg, root, db, files))
        report['done'] = list(STAGES)
        report['status'] = 'complete_with_warnings' if report['warnings'] else 'complete'
        write_json(manifest, report)
        return report
    except (Exception, KeyboardInterrupt, asyncio.CancelledError) as exc:
        report.update(status='interrupted', error=type(exc).__name__)
        write_json(manifest, report)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='运行专题采集、事件分析、图谱和单页 Demo 流水线',
    )
    parser.add_argument(
        '--config',
        type=Path,
        required=True,
        help='JSON 配置文件；不要在其中写密钥或代理地址',
    )
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='本次运行的独立输出目录',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='从该输出目录的 run.json 继续',
    )
    parser.add_argument(
        '--env-file',
        type=Path,
        default=Path('.env'),
        help='普通环境变量文件',
    )
    parser.add_argument(
        '--social-env-file',
        type=Path,
        default=Path('.env.social'),
        help='社交平台环境变量文件',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        load_environment(
            env_file=args.env_file,
            social_env_file=args.social_env_file,
        )
        cfg = load_config(args.config)
        report = asyncio.run(run(cfg, args.output, resume=args.resume))
    except PipelineError as exc:
        print(f'pipeline error: {exc}', file=sys.stderr)
        return 2
    except (KeyboardInterrupt, asyncio.CancelledError):
        print('pipeline interrupted', file=sys.stderr)
        return 130
    except expand.CollectionIncomplete:
        print(
            'pipeline error: collection incomplete; fix the source and resume',
            file=sys.stderr,
        )
        return 2
    except OSError:
        print('pipeline error: cannot read or write the requested files', file=sys.stderr)
        return 2
    except Exception:
        print('pipeline error: an unexpected internal error occurred', file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
