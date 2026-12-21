"""Isolated A/B/C experiment for the Jensen case (see collection_evaluation_benchmark.md)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from collections import Counter
from datetime import timedelta
from pathlib import Path

import httpx
from dotenv import load_dotenv

from crawl_demo import chain, events, expand, interactions, quality, topics
from crawl_demo.benchmark_io import BudgetSpent, Ledger, append, digest, llm_usage, stamp
from crawl_demo.news_search_mcp import collect_topic_news
from crawl_demo.social_mcp import collect_post_interactions, collect_social_posts
from crawl_demo.storage import CorpusStore

ARMS = ('A', 'B', 'C')
TOPIC = 'jensen_benchmark'
DESC = '围绕黄仁勋相关传闻的公开讨论'
START, END = '2026-09-01T00:00:00Z', '2026-12-12T00:00:00Z'
SOURCES = {'zh': ('thepaper', 'weibo'), 'en': ('guardian', 'google_news', 'bluesky')}
LANGS = tuple(SOURCES)
SOCIAL = ('weibo', 'bluesky')
LITERAL = {'zh': ['黄仁勋 传闻', '黃仁勳 傳聞'], 'en': ['Jensen Huang rumor', 'Jen-Hsun Huang rumor']}
WIDE = ('黄仁勋', '黃仁勳', 'jensen huang', 'jen-hsun huang', 'nvidia', '英伟达', '輝達')
DEFAULT_CAPS = {'guardian.search': 80, 'thepaper.search': 80, 'thepaper.detail': 120,
                'thepaper.interaction': 20, 'google_news.search': 16,
                'weibo.search': 80, 'weibo.detail': 80, 'weibo.interaction': 40,
                'bluesky.search': 480, 'bluesky.auth': 64, 'bluesky.interaction': 40}
WAVES, SLOTS = 4, 2
PLAN_PROMPT = """只根据给出的种子和 UTC 窗口，事先为第1至4批各制定中文和英文搜索词，每批每种语言各2个（共4条）。
不要把所猜测的事当事实。不使用外部工具。可给日期（YYYY-MM-DD，未知留空），第一批不限定日期。
给三组共用的相关性词表（anchors/events/subtopics），anchors 与 events 各至少一项；
events 可用“传闻/回应”等通用种子词，不把猜测的具体进展写进词表。
每批必须恰好有 2 条 lang=zh 和 2 条 lang=en，四种语言-批次组合的 q 互不相同。
只输出 JSON {"queries":[{"round":1,"q":"...","lang":"zh","date":""}], "profile":{"anchors":[],"events":[],"subtopics":[]}}。"""


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def write(path: Path, data) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding='utf-8')
    temp.replace(path)


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def check_caps(caps: dict) -> dict[str, int]:
    if set(caps) - set(DEFAULT_CAPS) or not caps or any(type(x) is not int or x < 0 for x in caps.values()):
        raise ValueError('budgets must use known request keys and nonnegative integer caps')
    caps = {key: caps.get(key, 0) for key in DEFAULT_CAPS}
    if not any(caps[key] >= WAVES * SLOTS for key in caps if key.endswith('.search')):
        raise ValueError('enable at least one search source with >=8 requests')
    for key, cap in caps.items():
        if key.endswith('.search') and 0 < cap < WAVES * SLOTS:
            raise ValueError(f'{key} needs >=8 requests or must be disabled')
        if cap and not caps[key.split('.')[0] + '.search']:
            raise ValueError(f'{key} requires that source’s search budget')
    if caps['bluesky.search'] and caps['bluesky.auth'] < WAVES * SLOTS:
        raise ValueError('Bluesky requires >=8 auth attempts (search and interactions share this cap)')
    return caps


def validate_plan(data: dict) -> tuple[dict, list[list[dict]]]:
    profile = expand.clean_profile(data.get('profile') or {})
    result, used = [], set()
    for wave in range(1, WAVES + 1):
        accepted = []
        for row in data.get('queries', []):
            if not isinstance(row, dict) or row.get('round') not in (wave, None):
                continue
            q, lang = row.get('q'), row.get('lang')
            if not isinstance(q, str) or not 0 < len(q.strip()) <= 140 or lang not in LANGS:
                continue
            # A missing round number is treated as the first planned batch,
            # never silently repeated as every later batch.
            planned = row.get('round') or 1
            if planned != wave:
                continue
            accepted.append({'q': q.strip(), 'lang': lang, 'date': '' if wave == 1 else str(row.get('date') or '')[:10]})
        queue = expand.select_queries(accepted, used, SLOTS)
        if len(queue) != SLOTS * len(LANGS):
            raise ValueError(f'static plan needs {SLOTS} distinct queries per language in wave {wave}')
        used.update(expand.norm_query(q['q']) for q in queue)
        result.append(queue)
    return profile, result


def literal_queries(wave: int) -> list[dict]:
    # Fixed disjoint date slices avoid repeatedly buying the same first page.
    lower, upper = chain._utc(START), chain._utc(END)
    days = (upper - lower).days
    window = [(lower + timedelta(days=days * i // WAVES)).isoformat() for i in (wave - 1, wave)]
    return [{'q': q, 'lang': lang, 'window': window} for lang, terms in LITERAL.items() for q in terms]


def score_quality(store, profile):
    store.upsert_quality_scores(TOPIC, quality.SCORER_VERSION, quality.score_topic(store, TOPIC, profile))


def caps_for_slot(limits, wave, slot):
    """Cumulative caps at this slot. Earlier under-spend can carry forward within the same source/type."""
    return {key: val * ((wave - 1) * SLOTS + slot + 1) // (WAVES * SLOTS)
            for key, val in limits.items()}


async def collect_wave(store, ledger, queue, wave):
    slots = Counter()
    for entry in queue:
        query, lang = entry['q'], entry['lang']
        lo, hi = entry.get('window') or expand.query_window(entry.get('date', ''), START, END)
        caps = caps_for_slot(ledger.limits, wave, slots[lang])
        slots[lang] += 1
        for source in SOURCES[lang]:
            search = f'{source}.search'
            if ledger.used[search] >= caps[search]:
                continue
            try:
                with ledger.scope(source, query, wave, caps):
                    if source in SOCIAL:
                        res = await collect_social_posts(f'benchmark-{ledger.arm}-{wave}', source, [query],
                                                         start=lo, end=hi, max_posts=100000)
                        if res.get('ok'):
                            store.upsert_social_posts(TOPIC, res['data']['posts'], wave)
                    else:
                        res = await collect_topic_news(f'benchmark-{ledger.arm}-{wave}', [query], start=lo,
                                                       end=hi, sources=[source], max_articles=100000)
                        if res.get('ok'):
                            store.upsert_news(TOPIC, res['data']['items'], wave, upgrade_body=True)
                if not res.get('ok'):
                    append(ledger.path / 'collection_errors.jsonl', {'source': source, 'round': wave,
                           'code': (res.get('error') or {}).get('code')})
            except BudgetSpent:
                continue
            except (httpx.HTTPError, ValueError) as exc:
                append(ledger.path / 'collection_errors.jsonl', {'source': source, 'round': wave,
                       'code': type(exc).__name__})


async def collect_threads(store, ledger, wave, seen, *, collect_unfiltered=False):
    for source in (*SOCIAL, 'thepaper'):
        key = f'{source}.interaction'
        caps = caps_for_slot(ledger.limits, wave, SLOTS - 1)
        if ledger.used[key] >= caps[key]:
            continue
        if source == 'thepaper':
            candidates = [r['article_id'] for r in store.pending_thepaper_articles_for_comments(TOPIC, limit=500)]
        else:
            eligible = interactions.candidates(store, TOPIC, source, include_dropped=collect_unfiltered)
            floor, rest = interactions.plan([r for r in eligible if in_window(r['post_time'])], daily_k=1)
            candidates = [r['ref'] for r in floor + rest]
        for ref in candidates:
            if not ref or (source, ref) in seen:
                continue
            if ledger.used[key] >= caps[key] or (source == 'bluesky'
                    and ledger.used['bluesky.auth'] >= caps['bluesky.auth']):
                break
            try:
                with ledger.scope(source, ref, wave, caps, interaction=True):
                    res = await collect_post_interactions(f'benchmark-{ledger.arm}-context', source, ref,
                                                          max_replies=80, max_quotes=25, max_reposts=25)
                if res.get('ok'):
                    store.upsert_interactions(TOPIC, source, ref, res['data'])
                    seen.add((source, ref))
                else:
                    append(ledger.path / 'collection_errors.jsonl',
                           {'source': source, 'round': wave, 'code': (res.get('error') or {}).get('code')})
            except BudgetSpent:
                break
            except (httpx.HTTPError, ValueError) as exc:
                append(ledger.path / 'collection_errors.jsonl',
                       {'source': source, 'round': wave, 'code': type(exc).__name__})


class Adaptive(expand.Expander):
    """Reuse the discover/merge/register algorithm without using any global files."""

    def __init__(self, store, path, queue, profile):
        self.store, self.dir, self.profile = store, path, profile
        self.topic, self.description, self.start, self.end = TOPIC, DESC, START, END
        self.state_path = path / 'adaptive.json'
        self.state = {'events': {}, 'used_queries': [], 'pending': queue, 'rounds': [], 'stop': None}

    def log(self, row):
        append(self.dir / 'adaptive.jsonl', {**row, 'at': stamp()})

    def _round_docs(self):
        return [doc for doc in super()._round_docs() if in_window(doc.get('time'))]

    async def advance(self, wave):
        self.state['round'] = wave
        self.state['used_queries'] += [expand.norm_query(q['q']) for q in self.state['pending']]
        summary = self.score()
        if self.state['stop'] and 'natural_stop' not in self.state:
            self.state['natural_stop'] = {'round': wave, 'reason': self.state['stop']}
        self.state['stop'] = None
        if wave < WAVES:
            # No discovery proposed without support may drive a supposedly
            # evidence-adaptive query.
            grounded = [item for item in await self.discover() if item['docs']]
            self.register(await self.gate(await self.merge(grounded)))
            self.state['pending'] = expand.select_queries(self.state['pending'],
                                                          self.state['used_queries'], SLOTS)
            if not self.state['pending']:
                self.state.setdefault('natural_stop', {'round': wave, 'reason': 'no unused query left'})
        self.save()
        return summary


def checkpoint(store, ledger, wave):
    news = [dict(r) for r in store.conn.execute(
        'SELECT id, article_id, article_url_norm, source_type, title, content_hash, content_scope, published_at, '
        "COALESCE(json_extract(raw_json, '$.truncated'), 0) AS truncated "
        'FROM news_articles ORDER BY id') if in_window(r['published_at'])]
    raw, kept = document_sets(store, snippets=True)
    write(ledger.path / f'documents-{wave}.json', {'raw': raw, 'kept_refs': [d['ref'] for d in kept]})
    posts = [{'ref': d['ref'], 'hash': digest(d['text'])} for d in raw if d['kind'] != 'news']
    write(ledger.path / f'checkpoint-{wave}.json', {'wave': wave, 'requests': dict(ledger.used),
                                                   'news': news, 'posts': posts})


def in_window(value):
    try:
        return bool(value and chain._utc(START) <= chain._utc(value) < chain._utc(END))
    except (ValueError, TypeError, AttributeError):
        return False


def document_sets(store, *, snippets=False):
    kept = {d['ref'] for d in chain._load_docs(store, TOPIC, start=START, end=END)}
    raw = []
    for row in store.conn.execute('SELECT * FROM news_articles ORDER BY id'):
        if in_window(row['published_at']) and (snippets or row['content_scope'] == 'full_text'):
            raw.append(dict(ref=f"news:{row['id']}", kind='news', source=row['source_type'],
                            url=row['article_url_norm'], publisher_id=row['article_id'], title=row['title'],
                            time=row['published_at'], text=row['content'], scope=row['content_scope'],
                            truncated=bool(json.loads(row['raw_json'] or '{}').get('truncated'))))
    for row in store.conn.execute('SELECT * FROM social_posts ORDER BY id'):
        if in_window(row['post_time']):
            text = (row['full_text'] or row['text'] or '') + ('\n' + row['embed_text'] if row['embed_text'] else '')
            raw.append(dict(ref=f"post:{row['post_id']}", kind='post', source=row['platform'], url=row['post_url'],
                            author=row['author'], source_id=row['post_id'],
                            parent='', thread=(row['post_uri'] if row['platform'] == 'bluesky' else row['post_id']),
                            time=row['post_time'], text=text))
    for row in store.conn.execute("SELECT * FROM interactions WHERE interaction_type IN ('reply','quote') ORDER BY id"):
        if in_window(row['post_time']):
            raw.append(dict(ref=f"comment:{row['id']}", kind='comment', source=row['platform'], url='',
                            author=row['author'], source_id=row['interaction_id'],
                            parent=row['parent_id'], thread=row['post_ref'], time=row['post_time'], text=row['text'] or ''))
    if len({d['ref'] for d in raw}) != len(raw):
        raise ValueError('post ID overlaps between platforms; cannot safely resolve evidence refs')
    return raw, [d for d in raw if d['ref'] in kept]


def statements_for_issues(catalog, graph, result):
    by_id = {row['id']: row for row in catalog['events']}
    nodes = {n['node_id']: n for n in graph['nodes']}
    labels = {t['id']: t['label'] for t in result['topics']}
    def spans(quote_list):
        return [{'ref': q['location'], 'quote': q['text']} for q in quote_list]
    items = []
    for topic in result['topics']:
        if topic.get('description'):
            quotes = [q for eid in topic['events'] for q in nodes.get(eid, {}).get('evidence_quotes', [])][:8]
            for statement in chain._split_sentences(topic['description']):
                items.append(dict(type='summary', statement=statement, spans=spans(quotes)))
    for eid, groups in result['event_topic'].items():
        if groups:
            items.append(dict(type='development', statement=by_id[eid]['label'], date=by_id[eid]['date'],
                              spans=spans(nodes.get(eid, {}).get('evidence_quotes', []))))
    for edge in graph['edges']:
        if not edge['directed'] or edge['relation'] not in ('advances', 'causes'):
            continue
        a, b = edge['from_node'], edge['to_node']
        for left in result['event_topic'].get(a, []):
            for right in result['event_topic'].get(b, []):
                if left != right:
                    items.append(dict(type='transition', old=labels[left], new=labels[right], relation=edge['relation'],
                                      statement=f"{labels[left]}：{by_id[a]['label']} → {labels[right]}：{by_id[b]['label']}；{edge['basis']}",
                                      spans=spans(edge['evidence_quotes'])))
    for idx, item in enumerate(items):
        item.update(id=f'i{idx}', doc_refs=sorted({s['ref'] for s in item['spans']}))
    return items


async def downstream(store, path):
    from crawl_demo.benchmark_eval import post_output

    stats = await events.extract(store, TOPIC, DESC, concurrency=2, start=START, end=END)
    if stats['failed_chunks']:
        raise RuntimeError(f"{path.name}: incomplete event extraction ({stats['failed_chunks']} failed batches)")
    catalog = events.build_catalog(store, TOPIC, await events.canonicalize(store, TOPIC, DESC, concurrency=2))
    graph = (await chain.build_chain(store, TOPIC, catalog=catalog, description=DESC,
                                     start=START, end=END, dump_pairs=False)).model_dump(mode='json')
    result = await topics.build(TOPIC, DESC, 400, catalog=catalog)
    result['topic_edges'] = topics.topic_edges(result, graph)
    result['flow'] = topics.topic_flow(result, graph, catalog)
    for name, value in [('catalog', catalog), ('graph', graph), ('topics', result),
                        ('issue_output', statements_for_issues(catalog, graph, result))]:
        write(path / f'{name}.json', value)
    _, kept = document_sets(store)
    write(path / 'post_output.json', await post_output(kept))


def credential_check(caps):
    needs = ['LLM_API_KEY', 'LLM_MODEL']
    if caps['guardian.search']:
        needs += ['GUARDIAN_API_KEY']
    if caps['weibo.search']:
        needs += ['WEIBO_COOKIE']
    if caps['bluesky.search']:
        needs += ['BSKY_HANDLE', 'BSKY_APP_PASSWORD']
    missing = [k for k in needs if not os.getenv(k)]
    if missing:
        raise ValueError('missing configuration: ' + ', '.join(missing))


def code_hashes():
    return {p.name: digest(p.read_text(encoding='utf-8'))
            for p in sorted(Path(__file__).parent.glob('*.py'))}


async def preflight(path, caps, config):
    from crawl_demo.benchmark_eval import guardian_frame

    path.mkdir()
    probes = {k: (min(v, 3) if not k.endswith('.interaction') else 0) for k, v in caps.items()}
    ledger = Ledger(path, 'preflight', probes, pace_guardian=True)
    report = {'sources': {}, 'archive': None}
    for lang, sources in SOURCES.items():
        for source in sources:
            if not caps[f'{source}.search']:
                report['sources'][source] = 'disabled_in_all_arms'
                continue
            query = '黄仁勋' if lang == 'zh' else 'news'
            # The mobile Weibo endpoint returns recent results first and only
            # clips dates client-side. Probe connectivity separately from
            # historical coverage; no probe rows enter any arm.
            end = stamp() if source == 'weibo' else END
            try:
                with ledger.scope(source, query, 0, probes):
                    if source in SOCIAL:
                        result = await collect_social_posts('benchmark-preflight', source, [query],
                                                            start=START, end=end, max_posts=20)
                    else:
                        result = await collect_topic_news('benchmark-preflight', [query], start=START, end=END,
                                                          sources=[source], max_articles=10)
                status = 'not_verified'
                outcomes = read_lines(path / 'request_outcomes.jsonl') if (path / 'request_outcomes.jsonl').exists() else []
                valid = any(r['source'] == source and r['kind'] == 'search' and r['status'] == 200 for r in outcomes)
                data = result.get('data') or {}
                if result.get('ok') and valid and (data.get('posts') or data.get('items')):
                    status = 'verified'
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                status = type(exc).__name__
            report['sources'][source] = status
    write(path / 'preflight.json', report)
    bad = [key for key, value in report['sources'].items()
           if value not in ('verified', 'disabled_in_all_arms')]
    if bad:
        raise RuntimeError('common source check failed: ' + ', '.join(bad))
    if caps['guardian.search']:
        try:
            frame = await guardian_frame(path, config['archive_requests'], pace=True)
            if not frame:
                raise ValueError('empty Guardian date archive')
            write(path / 'archive_frame.json', frame)
            report['archive'] = {'verified': True, 'articles': len(frame), 'hash': digest(canonical(frame))}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            report['archive'] = {'verified': False, 'reason': f'Guardian date archive not verified: {type(exc).__name__}'}
    else:
        report['archive'] = {'verified': False, 'reason': 'Guardian was disabled in all arms'}
    write(path / 'preflight.json', report)
    return report


async def run(root: Path, caps: dict, reference: dict):
    from contextlib import ExitStack
    from crawl_demo.benchmark_eval import protocol, protocol_id

    reference = protocol(reference)
    if not any(caps[f'{source}.search'] for source in SOCIAL):
        raise ValueError('the three-object experiment requires an enabled social source')
    credential_check(caps)
    if not (os.getenv('BENCH_LLM_API_KEY') or os.getenv('LLM_API_KEY')):
        raise ValueError('missing evaluation model credentials')
    root.mkdir(parents=True, exist_ok=False)
    config = {'case': TOPIC, 'seed': DESC, 'window': [START, END], 'started': stamp(), 'budgets': caps,
              'waves': WAVES, 'slots_per_wave_per_language': SLOTS, 'primary': 'C-B final issue coverage',
              'model': os.getenv('LLM_MODEL'), 'quality_version': quality.SCORER_VERSION, 'random_seed': 6106,
              'source_scope': SOURCES, 'literal': LITERAL,
              'code_hashes': code_hashes(), 'protocol_id': protocol_id(reference),
              'judge_models': reference['judges'], 'reference_model': reference['reference_model'],
              'sampling_and_matching': {k: v for k, v in reference.items() if type(v) is int},
              'stopping': 'four budget ceilings; natural low-gain stop logged separately'}
    write(root / 'manifest.json', config)
    await preflight(root / 'preflight', caps, reference)
    # Planning happens before any arm sees results, so a bounded retry of an
    # invalid sample cannot contaminate the A/B/C comparison.
    for attempt in range(3):
        try:
            with llm_usage(root / 'llm.jsonl', 'shared_planning'):
                profile, static = validate_plan(await expand._llm(PLAN_PROMPT, f'{DESC}\n{START} 至 {END}',
                                                                  timeout=expand.PLAN_TIMEOUT))
            break
        except ValueError as exc:
            append(root / 'planning_attempts.jsonl', {'attempt': attempt + 1, 'error': str(exc)})
            if attempt == 2:
                raise
            logging.warning('shared planning attempt %d invalid: %s', attempt + 1, exc)
    write(root / 'query_plan.json', {'B': static, 'profile': profile})
    with ExitStack() as stack:
        ledgers, stores, seen = {}, {}, {a: set() for a in ARMS}
        for arm in ARMS:
            path = root / arm
            path.mkdir()
            ledgers[arm] = Ledger(path, arm, caps, pace_guardian=True)
            stores[arm] = stack.enter_context(CorpusStore(path / 'corpus.db'))
        adaptive = Adaptive(stores['C'], root / 'C', static[0], profile)
        for wave in range(1, WAVES + 1):
            order = ARMS[(wave - 1) % 3:] + ARMS[:(wave - 1) % 3]
            for arm in order:
                store, ledger = stores[arm], ledgers[arm]
                queue = literal_queries(wave) if arm == 'A' else static[wave - 1] if arm == 'B' else adaptive.state['pending']
                append(ledger.path / 'schedule.jsonl', {'round': wave, 'queries': queue})
                # A and B retain a fixed schedule. C cannot acquire context after total query exhaustion.
                await collect_wave(store, ledger, queue, wave)
                score_quality(store, profile)
                if queue:
                    await collect_threads(store, ledger, wave, seen[arm])
                score_quality(store, profile)
                checkpoint(store, ledger, wave)
                if arm == 'C' and queue:
                    with llm_usage(ledger.path / 'llm.jsonl', 'adaptive_planning'):
                        await adaptive.advance(wave)
        for arm in ARMS:
            with llm_usage(root / arm / 'llm.jsonl', 'common_downstream'):
                await downstream(stores[arm], root / arm)
    write(root / 'collection_complete.json', {'completed': stamp()})


def main():
    from crawl_demo import benchmark_eval

    parser = argparse.ArgumentParser(description=__doc__)
    active = parser.add_subparsers(dest='command', required=True)
    active.add_parser('budget-template', help='print proposed per-arm request caps')
    collect = active.add_parser('collect')
    collect.add_argument('--run', required=True, type=Path)
    collect.add_argument('--budgets', required=True, type=Path, help='approved, frozen budget JSON')
    collect.add_argument('--reference', required=True, type=Path, help='freeze evaluation inputs without sending them to agents')
    evaluate = active.add_parser('evaluate')
    evaluate.add_argument('--run', required=True, type=Path)
    evaluate.add_argument('--reference', required=True, type=Path, help='independent reference inputs JSON')
    replay = active.add_parser('replay')
    replay.add_argument('--run', required=True, type=Path)
    opt = parser.parse_args()
    load_dotenv()
    load_dotenv('.env.social')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    try:
        if opt.command == 'budget-template':
            print(json.dumps(DEFAULT_CAPS, indent=2))
        elif opt.command == 'collect':
            asyncio.run(run(opt.run, check_caps(read(opt.budgets)), read(opt.reference)))
        elif opt.command == 'evaluate':
            asyncio.run(benchmark_eval.evaluate(opt.run, read(opt.reference)))
        else:
            print(json.dumps(benchmark_eval.replay(opt.run), ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
        parser.exit(1, f'{opt.command} failed: {type(exc).__name__}: {exc if not isinstance(exc, httpx.HTTPError) else "see request ledger"}\n')


if __name__ == '__main__':
    main()
