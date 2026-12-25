"""议题发现：把事件聚合成议题，并分级（一级议题 → 二级议题）。

事件是「某个时间点发生的具体事」，议题是「持续被讨论的话题」。事件表给出事件，
这里用 LLM 做三件事：
  1. propose  从头部事件里提出一级议题（名字 + 一句话定义）
  2. assign   把每个事件归到一级议题（最多两个）
  3. split    事件多的一级议题再拆成二级议题，并归属

输出 `outputs/topics/<topic>.json`：`topics[]`（id / label / description / level / parent / events）
和 `event_topic`（事件 → 议题 id 列表）。议题之间的演化边由事件边聚合而来（`topic_edges`）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo.chain import _llm, check_topic, load_catalog

OUT_DIR = Path('outputs/topics')
PROPOSE_EVENTS = 150      # 提出一级议题时看多少个头部队列
ASSIGN_BATCH = 60
MIN_SPLIT = 8             # 事件数达到多少才拆二级议题
MAX_TOPICS_PER_EVENT = 2

PROPOSE_PROMPT = (
    '你是议题归纳器。专题：{description}\n'
    '下面是这个专题里的事件列表：编号|日期|报道量|事件名。\n'
    '请依据事件内容归纳出最多 12 个一级议题，材料较少时不凑数。'
    '议题是持续被讨论的话题，不是具体某一天发生的事。\n'
    '每个议题给：label（中文，不超过 15 字）、description（一句话说明这个议题在讨论什么）、'
    'examples（最多 6 个最能代表它的事件编号）。议题之间尽量不重叠，覆盖全部事件。\n'
    '只输出 JSON：{{"topics":[{{"label":"...","description":"...","examples":[0]}}]}}'
)
ASSIGN_PROMPT = (
    '你是事件归类器。专题：{description}\n'
    '已有议题：\n{topics}\n'
    '下面是一批事件：编号|日期|报道量|事件名。请判断每个事件属于哪些议题，'
    f'每个事件最多给 {MAX_TOPICS_PER_EVENT} 个议题 id；实在归不进去就给空数组。\n'
    '只输出 JSON：{{"assign":[{{"i":0,"topics":["T1"]}}]}}'
)
SPLIT_PROMPT = (
    '你是议题细分器。专题：{description}\n'
    '一级议题「{label}」：{desc}\n'
    '它下面的事件：编号|日期|报道量|事件名。\n'
    '请把它拆成 2~5 个**二级议题**（更细的话题），每个给 label（中文，不超过 15 字）和 description。\n'
    '只输出 JSON：{{"topics":[{{"label":"...","description":"..."}}]}}'
)


def _event_lines(events: list[dict[str, Any]]) -> str:
    return '\n'.join(f"{i}|{e.get('date') or '?'}|{e['doc_count']}|{e['label']}" for i, e in enumerate(events))


def _topic_lines(topics: list[dict[str, Any]]) -> str:
    return '\n'.join(f"{t['id']}|{t['label']}|{t['description']}" for t in topics)


async def propose(description: str, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        raw = await _llm(PROPOSE_PROMPT.format(description=description), _event_lines(events))
    except Exception:
        raise RuntimeError('LLM 一级议题归纳失败') from None
    out = []
    for t in raw.get('topics') or []:
        if not isinstance(t, dict):
            continue
        label = str(t.get('label') or '').strip()
        if label:
            out.append({'label': label, 'description': str(t.get('description') or '').strip(),
                        'examples': [events[int(x)]['id'] if str(x).isdecimal() and int(x) < len(events)
                                     else str(x) for x in t.get('examples') or []]})
    return out


async def assign(description: str, topics: list[dict[str, Any]], events: list[dict[str, Any]],
                 concurrency: int = 4) -> dict[str, list[str]]:
    sem = asyncio.Semaphore(concurrency)
    valid = {t['id'] for t in topics}
    out: dict[str, list[str]] = defaultdict(list)

    async def run(chunk: list[dict[str, Any]]) -> None:
        async with sem:
            raw = await _llm(ASSIGN_PROMPT.format(description=description, topics=_topic_lines(topics)),
                             _event_lines(chunk))
        for row in raw.get('assign') or []:
            idx = str(row.get('i', '')).strip()
            if not idx.isdigit() or int(idx) >= len(chunk):
                continue
            picked = [t for t in (str(x) for x in row.get('topics') or []) if t in valid][:MAX_TOPICS_PER_EVENT]
            if picked:
                out[chunk[int(idx)]['id']] = picked

    chunks = [events[i:i + ASSIGN_BATCH] for i in range(0, len(events), ASSIGN_BATCH)]
    results = await asyncio.gather(*(run(c) for c in chunks), return_exceptions=True)
    for i, res in enumerate(results):
        if isinstance(res, Exception):
            print(f'[topics] assign batch {i} failed', file=sys.stderr)
    return dict(out)


async def split(description: str, parent: dict[str, Any], events: list[dict[str, Any]],
                concurrency: int = 4) -> list[dict[str, Any]]:
    """一级议题 → 二级议题（含归属）。"""
    if len(events) < MIN_SPLIT:
        return []
    raw = await _llm(SPLIT_PROMPT.format(description=description, label=parent['label'],
                                         desc=parent['description']), _event_lines(events))
    subs = [{'label': str(t.get('label') or '').strip(), 'description': str(t.get('description') or '').strip()}
            for t in raw.get('topics') or [] if str(t.get('label') or '').strip()]
    if len(subs) < 2:
        return []
    for n, s in enumerate(subs, 1):
        s['id'] = f"{parent['id']}.{n}"
        s['level'] = parent['level'] + 1
        s['parent'] = parent['id']
    mapping = await assign(description, subs, events, concurrency)
    for s in subs:
        s['events'] = [eid for eid, ts in mapping.items() if s['id'] in ts]
    return [s for s in subs if s['events']]


async def build(topic: str, description: str, limit: int, *, catalog: dict | None = None,
                chain: dict | None = None) -> dict[str, Any]:
    if catalog is None:
        catalog = load_catalog(topic)
    check_topic(topic, catalog, chain)
    events = sorted(catalog['events'], key=lambda e: -e['doc_count'])[:limit]
    head = events[:PROPOSE_EVENTS]
    proposed = await propose(description, head) if head else []
    for n, t in enumerate(proposed, 1):
        t.update({'id': f'T{n}', 'level': 1, 'parent': None})
    mapping = await assign(description, proposed, events) if proposed else {}
    for t in proposed:
        t['events'] = [eid for eid, ts in mapping.items() if t['id'] in ts]
    proposed = [t for t in proposed if t['events']]
    children = await asyncio.gather(*(split(description, t, [e for e in events if e['id'] in t['events']])
                                      for t in proposed), return_exceptions=True)
    topics = list(proposed)
    for i, subs in enumerate(children):
        if isinstance(subs, Exception):
            print(f'[topics] split batch {i} failed', file=sys.stderr)
            continue
        topics.extend(subs)
    for t in topics:
        t['children'] = [s['id'] for s in topics if s.get('parent') == t['id']]
    result = {
        'topic': topic,
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'event_count': len(events),
        'topics': topics,
        'event_topic': {e['id']: mapping.get(e['id'], []) for e in events},
        'unassigned': [e['id'] for e in events if not mapping.get(e['id'])],
    }
    if chain is not None:
        result['topic_edges'] = topic_edges(result, chain)
        result['flow'] = topic_flow(result, chain, catalog)
    return result


def topic_edges(result: dict[str, Any], chain: dict[str, Any]) -> list[dict[str, Any]]:
    """议题之间的演化边：把事件边按「事件所属议题」聚合。"""
    ev_topic = result['event_topic']
    labels = {t['id']: t['label'] for t in result['topics']}
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for e in chain.get('edges', []):
        for a in ev_topic.get(e['from_node'], []):
            for b in ev_topic.get(e['to_node'], []):
                if a == b:
                    continue
                key = (a, b) if e['directed'] else tuple(sorted((a, b)))
                cur = agg.setdefault(key, {'from': key[0], 'to': key[1], 'event_edges': 0, 'co_docs': 0,
                                          'relations': Counter(), 'events': set(), 'directed': False})
                cur['directed'] = cur['directed'] or (e['directed'] and (a, b) == key)
                cur['event_edges'] += 1
                cur['co_docs'] += e.get('co_docs', 0)
                cur['relations'][e['relation']] += 1
                cur['events'].update({e['from_node'], e['to_node']})
    return [{'from': k[0], 'label_from': labels.get(k[0], k[0]), 'to': k[1], 'label_to': labels.get(k[1], k[1]),
             'directed': v['directed'], 'event_edges': v['event_edges'], 'co_docs': v['co_docs'],
             'relations': dict(v['relations']), 'events': sorted(v['events'])}
            for k, v in sorted(agg.items(), key=lambda kv: -kv[1]['co_docs'])]


def _day_number(day: str) -> float:
    try:
        return (datetime.strptime(day[:10], '%Y-%m-%d') - datetime(2026, 1, 1)).days
    except ValueError:
        return 0.0


def topic_flow(result: dict[str, Any], chain: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    """议题演化路径：一级议题当节点，事件边聚合成议题边，再沿最强的有向边走出一条主干路径。"""
    by_id = {t['id']: t for t in result['topics']}
    # 用首篇报道时间而不是大模型推断的事件日期：后者有明显的错（早到 2025 年、晚到时间窗外）
    ev_date = {e['id']: ((e.get('first_doc_time') or e.get('date') or '')[:10]) for e in catalog['events']}
    ev_docs = {e['id']: e['doc_count'] for e in catalog['events']}
    top_of = {eid: {t.split('.')[0] for t in ts} for eid, ts in result['event_topic'].items()}

    nodes = []
    for t in result['topics']:
        if t['level'] != 1:
            continue
        days = sorted(d for d in (ev_date.get(e) for e in t['events']) if d)
        # 话题的「重心时间」：按报道量加权的平均报道日，比首篇/末篇更稳，用来排先后
        num = den = 0.0
        for e in t['events']:
            d = ev_date.get(e)
            if d:
                num += _day_number(d) * ev_docs.get(e, 1)
                den += ev_docs.get(e, 1)
        nodes.append({'id': t['id'], 'label': t['label'], 'description': t['description'],
                      'event_count': len(t['events']), 'doc_sum': sum(ev_docs.get(e, 0) for e in t['events']),
                      'start': days[0] if days else '', 'end': days[-1] if days else '',
                      'center': round(num / den, 1) if den else None,
                      'children': [by_id[c]['label'] for c in t['children'] if c in by_id]})

    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for e in chain.get('edges', []):
        for a in top_of.get(e['from_node'], ()):
            for b in top_of.get(e['to_node'], ()):
                if a == b:
                    continue
                key = (a, b) if e['directed'] else tuple(sorted((a, b)))
                cur = agg.setdefault(key, {'from': key[0], 'to': key[1], 'directed': False, 'event_edges': 0,
                                          'co_docs': 0, 'relations': Counter(), 'events': set()})
                cur['directed'] = cur['directed'] or (e['directed'] and (a, b) == key)
                cur['event_edges'] += 1
                cur['co_docs'] += e.get('co_docs', 0)
                cur['relations'][e['relation']] += 1
                cur['events'].update({e['from_node'], e['to_node']})
    label = {n['id']: n['label'] for n in nodes}
    edges = [{'from': k[0], 'label_from': label[k[0]], 'to': k[1], 'label_to': label[k[1]],
              'directed': v['directed'], 'event_edges': v['event_edges'], 'co_docs': v['co_docs'],
              'relations': dict(v['relations']), 'events': sorted(v['events'])}
             for k, v in sorted(agg.items(), key=lambda kv: -kv[1]['co_docs'])]

    # 主干路径：只走「先开始 → 后开始」的有向边，按「传导 + 递进」条数求权重最大的那条链
    weight: dict[tuple[str, str], int] = {}
    for e in edges:
        if e['directed']:
            weight[(e['from'], e['to'])] = weight.get((e['from'], e['to']), 0) + \
                e['relations'].get('causes', 0) + e['relations'].get('advances', 0)
    start_of = {n['id']: (n['center'] if n['center'] is not None else 1e9) for n in nodes}
    order = sorted(start_of, key=lambda k: start_of[k])
    best: dict[str, tuple[int, list[str]]] = {}
    for b in order:
        cands = [(w + best[a][0], best[a][1] + [b]) for (a, bb), w in weight.items()
                 if bb == b and start_of[a] <= start_of[b] and a in best]
        best[b] = max(cands) if cands else (0, [b])
    path = max(best.values(), key=lambda v: v[0])[1] if best else []
    return {'nodes': nodes, 'edges': edges, 'path': path, 'path_labels': [label[i] for i in path]}


def main() -> None:
    from crawl_demo.ingest import PRESETS

    parser = argparse.ArgumentParser(description='议题发现：事件聚合 + 分级')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--limit', type=int, default=400, help='参与聚合的事件数（按报道量降序）')
    parser.add_argument('--flow-only', action='store_true', help='不重跑 LLM，只用已有议题层重算议题演化路径')
    args = parser.parse_args()
    load_dotenv()
    description = next((p.get('description') for p in PRESETS.values() if p['topic'] == args.topic), args.topic)
    out = OUT_DIR / f'{args.topic}.json'
    result = json.loads(out.read_text(encoding='utf-8')) if args.flow_only and out.exists() \
        else asyncio.run(build(args.topic, description, args.limit))
    chain_path = Path('outputs/chain') / f'{args.topic}.json'
    if chain_path.exists():
        chain = json.loads(chain_path.read_text(encoding='utf-8'))
        result['topic_edges'] = topic_edges(result, chain)
        result['flow'] = topic_flow(result, chain, load_catalog(args.topic))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'out': str(out), 'topics': len(result['topics']),
                      'level1': sum(1 for t in result['topics'] if t['level'] == 1),
                      'level2': sum(1 for t in result['topics'] if t['level'] == 2),
                      'events': result['event_count'], 'unassigned': len(result['unassigned']),
                      'topic_edges': len(result.get('topic_edges', [])),
                      'flow_nodes': len(result.get('flow', {}).get('nodes', [])),
                      'flow_length': len(result.get('flow', {}).get('path', []))}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
