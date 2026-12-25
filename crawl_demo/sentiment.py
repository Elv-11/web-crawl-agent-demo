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
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo.chain import _llm, check_topic, load_catalog
from crawl_demo.quality import SCORER_VERSION
from crawl_demo.storage import CorpusStore, TimeWindow

OUT_DIR = Path('outputs/sentiment')
SENTIMENTS = ['正面', '负面', '中性']
STANCES = ['支持', '反对', '质疑', '中立', '与目标无关']
_OLD_STANCES = {'支持黄仁勋': '支持', '反对黄仁勋': '反对', '与人物无关': '与目标无关'}
BATCH = 30
CONCURRENCY = 5
TEXT_LIMIT = 300

PROMPT = (
    '你是舆论情感与立场分析器。专题：{description}\n'
    '分析目标：{target}\n'
    '下面每行是一条社媒内容（主帖或评论）：[编号|平台|日期] 文本。\n'
    '对每条判断两件事：\n'
    '1. 情感：对分析目标的情绪，只能是 正面 / 负面 / 中性 之一。\n'
    '2. 立场：针对分析目标，只能是 支持 / 反对 / 质疑 / 中立 / 与目标无关 之一，不附加目标名称。\n'
    '只依据文本本身判断，看不出态度就选中立。\n'
    '只输出 JSON：{{"items":[{{"i":0,"sentiment":"负面","stance":"质疑"}}]}}'
)


def normalize_summary(result: dict[str, Any]) -> dict[str, Any]:
    """兼容历史汇总和混合标签；展示时不带原始抽样明细，不改源数据。"""
    def normalize(group: dict[str, Any]) -> dict[str, Any]:
        out = dict(group)
        counts: Counter[str] = Counter()
        for key, count in group.get('stance', {}).items():
            counts[_OLD_STANCES.get(key, key)] += count
        out['stance'] = dict(counts)
        if 'quotes' in group:
            quotes: dict[str, list] = defaultdict(list)
            for key, rows in group['quotes'].items():
                quotes[_OLD_STANCES.get(key, key)].extend(rows)
            out['quotes'] = dict(quotes)
        return out

    summary = {k: v for k, v in result.items() if k != 'items'}
    if 'overall' in result:
        summary['overall'] = normalize(result['overall'])
    summary['by_event'] = {eid: normalize(group) for eid, group in result.get('by_event', {}).items()}
    return summary


def _population(
    store: CorpusStore,
    topic: str,
    *,
    window: TimeWindow | None = None,
) -> list[dict[str, Any]]:
    """keep 主帖 + keep 评论/引用；每条带 ref（与事件表一致）、热度、文本。"""
    rows: list[dict[str, Any]] = []
    for p in store.conn.execute(
        'SELECT p.post_id, p.platform, p.text, p.full_text, p.post_time, p.like_count, p.reply_count, '
        'p.repost_count, p.quote_count FROM social_posts p JOIN quality_scores q '
        "ON q.target_table = 'social_posts' AND q.target_id = p.id AND q.scorer_version = ? AND q.label = 'keep' "
        'WHERE p.topic = ?', (SCORER_VERSION, topic),
    ):
        rows.append({'ref': f"post:{p['post_id']}", 'kind': 'post', 'platform': p['platform'],
                     'time': p['post_time'], 'day': (p['post_time'] or '')[:10],
                     'text': (p['full_text'] or p['text'] or '')[:TEXT_LIMIT],
                     'heat': (p['like_count'] or 0) + (p['reply_count'] or 0) + (p['repost_count'] or 0)
                             + (p['quote_count'] or 0)})
    for c in store.conn.execute(
        'SELECT c.id, c.platform, c.text, c.post_time, c.like_count FROM interactions c JOIN quality_scores q '
        "ON q.target_table = 'interactions' AND q.target_id = c.id AND q.scorer_version = ? AND q.label = 'keep' "
        "WHERE c.topic = ? AND c.interaction_type IN ('reply', 'quote')", (SCORER_VERSION, topic),
    ):
        rows.append({'ref': f"comment:{c['id']}", 'kind': 'comment', 'platform': c['platform'],
                     'time': c['post_time'], 'day': (c['post_time'] or '')[:10],
                     'text': (c['text'] or '')[:TEXT_LIMIT],
                     'heat': c['like_count'] or 0})
    if window is not None:
        rows = [row for row in rows if window.timestamp(row['time']) is not None]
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
    return '\n'.join(f"[{i}|{it['platform']}|{it['day']}] {' '.join(it['text'].split())}"
                     for i, it in enumerate(batch))


async def label(items: list[dict[str, Any]], description: str, *, batch: int = BATCH,
                concurrency: int = CONCURRENCY, target: str | None = None) -> int:
    """给每条打情感 + 立场；返回没能解析的条数。"""
    sem = asyncio.Semaphore(concurrency)
    system = PROMPT.format(description=description, target=(target or '').strip() or description)

    async def run(chunk: list[dict[str, Any]]) -> None:
        async with sem:
            raw = await _llm(system, _lines(chunk))
        seen = set()
        for row in raw.get('items') or []:
            if not isinstance(row, dict):
                continue
            idx = str(row.get('i', '')).strip()
            if not idx.isdigit() or int(idx) >= len(chunk) or int(idx) in seen:
                continue
            sentiment = str(row.get('sentiment') or '').strip()
            stance = str(row.get('stance') or '').strip()
            stance = _OLD_STANCES.get(stance, stance)
            if sentiment not in SENTIMENTS or stance not in STANCES:
                continue
            seen.add(int(idx))
            chunk[int(idx)].update({'sentiment': sentiment, 'stance': stance})

    jobs = [(s, items[s:s + batch]) for s in range(0, len(items), batch)]
    results = await asyncio.gather(*(run(c) for _, c in jobs), return_exceptions=True)
    for (s, _), res in zip(jobs, results):
        if isinstance(res, Exception):
            print(f'[sentiment] batch {s} failed', file=sys.stderr)
    return sum(not it.get('sentiment') for it in items)


def aggregate(items: list[dict[str, Any]], catalog: dict[str, Any]) -> dict[str, Any]:
    labels = {ev['id']: ev['label'] for ev in catalog['events']}
    by_event: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labelled = [{**it, 'stance': _OLD_STANCES.get(it['stance'], it['stance'])}
                for it in items if it.get('sentiment')]
    for it in labelled:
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
    return {'by_event': by_event,
            'overall': {'n': len(labelled),
                        'sentiment': dict(Counter(it['sentiment'] for it in labelled)),
                        'stance': dict(Counter(it['stance'] for it in labelled))}}


async def run(store: CorpusStore, topic: str, description: str, total: int, per_event: int,
              use_llm: bool = True, *, target: str | None = None,
              catalog: dict[str, Any] | None = None,
              start: str | None = None, end: str | None = None) -> dict[str, Any]:
    if catalog is None:
        catalog = load_catalog(topic)
    check_topic(topic, catalog)
    target = (target or '').strip() or description or topic
    window = TimeWindow(start, end) if start is not None and end is not None else None
    population = _population(store, topic, window=window)
    picked = sample(population, event_of_refs(catalog), total, per_event)
    unparsed = await label(picked, description, target=target) if use_llm else 0
    result = {
        'topic': topic,
        'target': target,
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'method': {'population': len(population), 'sampled': len(picked), 'per_event_floor': per_event,
                   'unit': '主帖 + 评论 + 引用（keep）；新闻不打情感',
                   'scorer': 'LLM 逐条打情感 + 立场' if use_llm else '仅抽样',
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
    parser.add_argument('--target', help='立场分析目标，默认使用专题描述')
    parser.add_argument('--db', default='data/corpus.db')
    parser.add_argument('--total', type=int, default=5000)
    parser.add_argument('--per-event', type=int, default=20)
    parser.add_argument('--skip-llm', action='store_true', help='只抽样不打标（调试用）')
    args = parser.parse_args()
    load_dotenv()
    description = next((p.get('description') for p in PRESETS.values() if p['topic'] == args.topic), args.topic)
    with CorpusStore(args.db) as store:
        result = asyncio.run(run(store, args.topic, description, args.total, args.per_event,
                                 use_llm=not args.skip_llm, target=args.target))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{args.topic}.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'method': result['method'], 'overall': result['overall'],
                      'events': len(result['by_event']), 'out': str(out)}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
