"""Sentiment and stance over the social corpus (posts + replies + quotes), via LLM.

Scope: social content only — news is reporting, its sentiment lives in the quotes it
carries, so news is not scored (design decision D13).

Sampling: `total` items, stratified by event, with a per-event floor so small events
are not sampled away, then filled up round-robin over the biggest remaining groups.
Every item is a real row from the database; the LLM only labels it.

Output `outputs/sentiment/<topic>.json`:
  items      every sampled row with its labels (text truncated)
  by_event   per event: sentiment / stance counts and up to two verbatim quotes per stance
  overall    corpus-wide counts
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo.chain import _llm, load_catalog
from crawl_demo.quality import SCORER_VERSION
from crawl_demo.storage import CorpusStore

OUT_DIR = Path('outputs/sentiment')
SENTIMENTS = ['正面', '负面', '中性']
STANCES = ['支持黄仁勋', '反对黄仁勋', '质疑', '中立', '与人物无关']
BATCH = 30
CONCURRENCY = 5
TEXT_LIMIT = 300

PROMPT = (
    '你是舆论情感与立场分析器。专题：{description}\n'
    '下面每行是一条社媒内容（主帖或评论）：[编号|平台|日期] 文本。\n'
    '对每条判断两件事：\n'
    '1. 情感：对黄仁勋及其相关事件的态度情绪，只能是 正面 / 负面 / 中性 之一。\n'
    '2. 立场：只能是下面之一——支持黄仁勋 / 反对黄仁勋 / 质疑（要求追责、调查、问责）/ '
    '中立（陈述事实或没有明确态度）/ 与人物无关。\n'
    '只依据文本本身判断，看不出态度就选中立。\n'
    '只输出 JSON：{{"items":[{{"i":0,"sentiment":"负面","stance":"质疑"}}]}}'
)


def _population(store: CorpusStore, topic: str) -> list[dict[str, Any]]:
    """keep 主帖 + keep 评论/引用；每条带 ref（与事件表一致）、热度、文本。"""
    rows: list[dict[str, Any]] = []
    for p in store.conn.execute(
        'SELECT p.post_id, p.platform, p.text, p.full_text, p.post_time, p.like_count, p.reply_count, '
        'p.repost_count, p.quote_count FROM social_posts p JOIN quality_scores q '
        "ON q.target_table = 'social_posts' AND q.target_id = p.id AND q.scorer_version = ? AND q.label = 'keep' "
        'WHERE p.topic = ?', (SCORER_VERSION, topic),
    ):
        rows.append({'ref': f"post:{p['post_id']}", 'kind': 'post', 'platform': p['platform'],
                     'day': (p['post_time'] or '')[:10], 'text': (p['full_text'] or p['text'] or '')[:TEXT_LIMIT],
                     'heat': (p['like_count'] or 0) + (p['reply_count'] or 0) + (p['repost_count'] or 0)
                             + (p['quote_count'] or 0)})
    for c in store.conn.execute(
        'SELECT c.id, c.platform, c.text, c.post_time, c.like_count FROM interactions c JOIN quality_scores q '
        "ON q.target_table = 'interactions' AND q.target_id = c.id AND q.scorer_version = ? AND q.label = 'keep' "
        "WHERE c.topic = ? AND c.interaction_type IN ('reply', 'quote')", (SCORER_VERSION, topic),
    ):
        rows.append({'ref': f"comment:{c['id']}", 'kind': 'comment', 'platform': c['platform'],
                     'day': (c['post_time'] or '')[:10], 'text': (c['text'] or '')[:TEXT_LIMIT],
                     'heat': c['like_count'] or 0})
    return [r for r in rows if r['text'].strip()]


def event_of_refs(catalog: dict[str, Any]) -> dict[str, str]:
    """文档 → 事件；一篇文档提到多个事件时归给文档数最多的那个。"""
    best: dict[str, tuple[int, str]] = {}
    for ev in catalog['events']:
        for ref in ev['docs']:
            cur = best.get(ref)
            if cur is None or ev['doc_count'] > cur[0]:
                best[ref] = (ev['doc_count'], ev['id'])
    return {ref: eid for ref, (_, eid) in best.items()}


def sample(items: list[dict[str, Any]], ref_event: dict[str, str], total: int, per_event: int,
           seed: int = 42) -> list[dict[str, Any]]:
    """每个事件先保底 `per_event` 条（按天轮转），再用剩余名额按事件大小轮转补齐。"""
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        it['event'] = ref_event.get(it['ref'], 'other')
        groups[it['event']].append(it)
    # 每个事件内部按天轮转排队：先各天各出一条，再第二轮，保证时间上不扎堆
    queues: dict[str, list[dict[str, Any]]] = {}
    for eid, group in groups.items():
        by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in group:
            by_day[it['day']].append(it)
        days = sorted(by_day)
        for day in days:
            rng.shuffle(by_day[day])
        queue: list[dict[str, Any]] = []
        while any(by_day[d] for d in days):
            for day in days:
                if by_day[day]:
                    queue.append(by_day[day].pop())
        queues[eid] = queue
    picked: list[dict[str, Any]] = []
    cursor: Counter[str] = Counter()
    for eid, queue in queues.items():
        take = min(per_event, len(queue))
        picked.extend(queue[:take])
        cursor[eid] = take
    order = sorted(queues, key=lambda e: -(len(queues[e]) - cursor[e]))
    while len(picked) < total:
        progressed = False
        for eid in order:
            if len(picked) >= total:
                break
            if cursor[eid] < len(queues[eid]):
                picked.append(queues[eid][cursor[eid]])
                cursor[eid] += 1
                progressed = True
        if not progressed:
            break
    return picked[:total]


def _lines(batch: list[dict[str, Any]]) -> str:
    return '\n'.join(f"[{i}|{it['platform']}|{it['day']}] {re.sub(r'\s+', ' ', it['text'])}"
                     for i, it in enumerate(batch))


async def label(items: list[dict[str, Any]], description: str, *, batch: int = BATCH,
                concurrency: int = CONCURRENCY) -> int:
    """给每条打情感 + 立场；返回没能解析的条数。"""
    sem = asyncio.Semaphore(concurrency)
    system = PROMPT.format(description=description)
    unparsed = 0

    async def run(start: int, chunk: list[dict[str, Any]]) -> None:
        nonlocal unparsed
        async with sem:
            raw = await _llm(system, _lines(chunk))
        seen = set()
        for row in raw.get('items') or []:
            idx = str(row.get('i', '')).strip()
            if not idx.isdigit() or int(idx) >= len(chunk) or int(idx) in seen:
                continue
            sentiment = str(row.get('sentiment') or '').strip()
            stance = str(row.get('stance') or '').strip()
            if sentiment not in SENTIMENTS or stance not in STANCES:
                continue
            seen.add(int(idx))
            chunk[int(idx)].update({'sentiment': sentiment, 'stance': stance})
        unparsed += len(chunk) - len(seen)

    jobs = [(s, items[s:s + batch]) for s in range(0, len(items), batch)]
    results = await asyncio.gather(*(run(s, c) for s, c in jobs), return_exceptions=True)
    for (s, c), res in zip(jobs, results):
        if isinstance(res, Exception):
            print(f'[sentiment] batch {s} failed: {type(res).__name__}: {res}', file=sys.stderr)
            unparsed += len(c)
    return unparsed


def aggregate(items: list[dict[str, Any]], catalog: dict[str, Any]) -> dict[str, Any]:
    labels = {ev['id']: ev['label'] for ev in catalog['events']}
    by_event: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        if it.get('sentiment'):
            groups[it['event']].append(it)
    for eid, group in groups.items():
        quotes: dict[str, list[dict[str, Any]]] = {}
        for stance in STANCES:
            top = sorted((g for g in group if g['stance'] == stance), key=lambda g: -g['heat'])[:2]
            if top:
                quotes[stance] = [{'text': g['text'], 'ref': g['ref'], 'platform': g['platform'],
                                   'heat': g['heat']} for g in top]
        by_event[eid] = {
            'label': labels.get(eid, '未归入事件'),
            'n': len(group),
            'sentiment': dict(Counter(g['sentiment'] for g in group)),
            'stance': dict(Counter(g['stance'] for g in group)),
            'quotes': quotes,
        }
    labelled = [it for it in items if it.get('sentiment')]
    return {'by_event': by_event,
            'overall': {'n': len(labelled),
                        'sentiment': dict(Counter(it['sentiment'] for it in labelled)),
                        'stance': dict(Counter(it['stance'] for it in labelled))}}


async def run(store: CorpusStore, topic: str, description: str, total: int, per_event: int,
              use_llm: bool = True) -> dict[str, Any]:
    catalog = load_catalog(topic)
    population = _population(store, topic)
    picked = sample(population, event_of_refs(catalog), total, per_event)
    unparsed = await label(picked, description) if use_llm else 0
    result = {
        'topic': topic,
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'method': {'population': len(population), 'sampled': len(picked), 'per_event_floor': per_event,
                   'unit': '主帖 + 评论 + 引用（keep）；新闻不打情感', 'scorer': 'LLM 逐条打情感 + 立场',
                   'unparsed': unparsed},
        **aggregate(picked, catalog),
        'items': [{k: it[k] for k in ('ref', 'kind', 'platform', 'day', 'event', 'heat', 'text',
                                      'sentiment', 'stance') if k in it} for it in picked],
    }
    return result


def main() -> None:
    from crawl_demo.ingest import PRESETS

    parser = argparse.ArgumentParser(description='社媒情感 + 立场分析（分层抽样 + LLM 打标）')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    parser.add_argument('--total', type=int, default=5000)
    parser.add_argument('--per-event', type=int, default=20)
    parser.add_argument('--skip-llm', action='store_true', help='只抽样不打标（调试用）')
    args = parser.parse_args()
    load_dotenv()
    description = next((p.get('description') for p in PRESETS.values() if p['topic'] == args.topic), args.topic)
    with CorpusStore(args.db) as store:
        result = asyncio.run(run(store, args.topic, description, args.total, args.per_event,
                                 use_llm=not args.skip_llm))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{args.topic}.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'method': result['method'], 'overall': result['overall'],
                      'events': len(result['by_event']), 'out': str(out)}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
