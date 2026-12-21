"""Coverage metrics: quantify whether a topic's corpus is "enough".

Four signals (see AGENTS.md / project memory):
- `daily_cv`: coefficient of variation of docs per day — temporal uniformity.
- `saturation`: cumulative unique event-groups vs document count — do new docs
  still surface new events? (数据饱和)
- `source_independence`: fraction of event-groups covered by >=2 independent sources.
- `event_recall`: fraction of a ground-truth timeline found in the corpus.

Everything is derived at analysis time; nothing is persisted separately.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean, pstdev
from typing import Any

from crawl_demo.storage import CorpusStore

# 专题事件组（无 LLM 时的覆盖/饱和估计，与 chain.py 的 TOPIC_GROUPS 同风格）
TOPIC_GROUPS: list[dict[str, Any]] = [
    {'id': 'affair', 'label': '出轨传闻', 'kw': ['出轨', '绯闻', '婚外情', '外遇', 'affair', 'extramarital', 'mistress']},
    {'id': 'board', 'label': '董事会调查', 'kw': ['board', 'investigation', 'probe', '董事会', '调查']},
    {'id': 'earnings', 'label': '财报延迟', 'kw': ['earnings', 'delay', 'postpone', '财报', '延迟']},
    {'id': 'senate', 'label': '参议院听证', 'kw': ['senate', 'hearing', 'testimony', '参议院', '听证']},
    {'id': 'reinstatement', 'label': '复职', 'kw': ['reinstat', 'return', 'resume', '复职', '$1']},
    {'id': 'chip_ban', 'label': '芯片出口管制', 'kw': ['chip', 'export', 'ban', 'curb', '芯片', '出口管制', 'smuggl']},
]

# 已知事件时间线（ground truth，用于召回；日期为近似，后续再校准）
GROUND_TRUTH: list[dict[str, Any]] = [
    {'label': '出轨传闻曝光', 'kw': ['affair', 'mistress', '出轨', '绯闻'], 'start': '2026-11-20', 'end': '2026-12-01'},
    {'label': '董事会调查', 'kw': ['board', 'investigation', '董事会'], 'start': '2026-11-25', 'end': '2026-12-08'},
    {'label': '财报延迟', 'kw': ['earnings', 'delay', '财报'], 'start': '2026-12-01', 'end': '2026-12-12'},
    {'label': '参议院听证', 'kw': ['senate', 'hearing', '参议院'], 'start': '2026-12-01', 'end': '2026-12-12'},
    {'label': '复职/1美元年薪', 'kw': ['reinstat', 'return', '复职', '$1'], 'start': '2026-12-05', 'end': '2026-12-12'},
    {'label': '芯片转运中国', 'kw': ['chip', 'china', 'export', '芯片'], 'start': '2026-12-05', 'end': '2026-12-12'},
]


def _utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return dt.replace(tzinfo=dt.tzinfo or timezone.utc).astimezone(timezone.utc)
    except ValueError:
        return None


def _has_kw(text: str, keywords: list[str]) -> bool:
    low = (text or '').lower()
    return any(k.lower() in low for k in keywords if k.strip())


def _load_docs(store: CorpusStore, topic: str) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for n in store.conn.execute(
        'SELECT title, content, content_scope, source_name, published_at '
        'FROM news_articles WHERE topic = ?', (topic,),
    ).fetchall():
        body = (n['content'] or '') if n['content_scope'] == 'full_text' else ''
        text = f"{n['title'] or ''}\n{body}".strip()
        docs.append({'kind': 'news', 'text': text, 'source': n['source_name'], 'time': n['published_at']})
    for p in store.conn.execute(
        'SELECT platform, text, post_time FROM social_posts WHERE topic = ?', (topic,),
    ).fetchall():
        docs.append({'kind': 'post', 'text': p['text'] or '', 'source': p['platform'], 'time': p['post_time']})
    return docs


def daily_cv(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-day document counts + coefficient of variation (lower = more uniform)."""
    counts: dict[str, int] = defaultdict(int)
    for d in docs:
        if d['time']:
            counts[d['time'][:10]] += 1
    days = sorted(counts)
    if not days:
        return {'days': 0, 'docs': 0, 'cv': None}
    values = [counts[d] for d in days]
    cv = pstdev(values) / mean(values) if mean(values) else 0.0
    return {
        'days': len(days),
        'docs': sum(values),
        'min_per_day': min(values),
        'max_per_day': max(values),
        'mean_per_day': round(mean(values), 1),
        'cv': round(cv, 3),
    }


def source_independence(docs: list[dict[str, Any]], groups: list[dict[str, Any]]) -> dict[str, Any]:
    """For each event-group, how many independent sources cover it."""
    per_group: dict[str, Any] = {}
    for g in groups:
        sources = {d['source'] for d in docs if _has_kw(d['text'], g['kw'])}
        per_group[g['id']] = {
            'label': g['label'],
            'sources': sorted(sources),
            'source_count': len(sources),
            'independent': len(sources) >= 2,
        }
    covered = [g for g in per_group.values() if g['source_count'] > 0]
    independent = [g for g in covered if g['independent']]
    return {
        'per_group': per_group,
        'covered_groups': len(covered),
        'independent_groups': len(independent),
        'independence_rate': round(len(independent) / len(per_group), 3) if per_group else 0.0,
    }


def saturation(docs: list[dict[str, Any]], groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Walk docs chronologically; track how many event-groups are discovered cumulatively.

    A flattening curve (marginal new groups -> 0) means the event space is covered.
    """
    ordered = sorted(
        [d for d in docs if d['time']],
        key=lambda d: d['time'] or '',
    )
    seen: set[str] = set()
    curve: list[dict[str, Any]] = []
    for idx, d in enumerate(ordered, 1):
        for g in groups:
            if g['id'] not in seen and _has_kw(d['text'], g['kw']):
                seen.add(g['id'])
        if idx == 1 or idx % 500 == 0 or idx == len(ordered):
            curve.append({'docs': idx, 'groups': len(seen)})
    total_groups = len(groups)
    # 边际新增：最后 1/4 的文档里新发现的事件组数
    discovered = {g['id'] for g in groups if any(_has_kw(d['text'], g['kw']) for d in ordered)}
    tail_start = max(0, len(ordered) - len(ordered) // 4)
    tail_new = 0
    tail_seen: set[str] = set()
    for g in groups:
        if any(_has_kw(d['text'], g['kw']) for d in ordered[:tail_start]):
            tail_seen.add(g['id'])
    for g in groups:
        if g['id'] not in tail_seen and any(_has_kw(d['text'], g['kw']) for d in ordered[tail_start:]):
            tail_new += 1
    return {
        'curve': curve,
        'total_groups': total_groups,
        'discovered_groups': len(discovered),
        'tail_new_groups': tail_new,
        'saturated': tail_new == 0,
    }


def event_recall(docs: list[dict[str, Any]], ground_truth: list[dict[str, Any]]) -> dict[str, Any]:
    """Fraction of the ground-truth timeline that the corpus covers."""
    hits: list[dict[str, Any]] = []
    for ev in ground_truth:
        start, end = _utc(ev.get('start')), _utc(ev.get('end'))
        matched = [
            d for d in docs
            if _has_kw(d['text'], ev['kw'])
            and (not d['time'] or (start is None or _utc(d['time']) >= start) and (end is None or _utc(d['time']) < end))
        ]
        hits.append({
            'label': ev['label'],
            'found': len(matched) > 0,
            'doc_count': len(matched),
            'sources': sorted({d['source'] for d in matched}),
        })
    found = [h for h in hits if h['found']]
    return {
        'per_event': hits,
        'found_events': len(found),
        'total_events': len(hits),
        'recall': round(len(found) / len(hits), 3) if hits else 0.0,
    }


def coverage_report(store: CorpusStore, topic: str) -> dict[str, Any]:
    docs = _load_docs(store, topic)
    return {
        'topic': topic,
        'total_docs': len(docs),
        'daily': daily_cv(docs),
        'source_independence': source_independence(docs, TOPIC_GROUPS),
        'saturation': saturation(docs, TOPIC_GROUPS),
        'event_recall': event_recall(docs, GROUND_TRUTH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='量化专题语料的覆盖/饱和/召回')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    args = parser.parse_args()
    with CorpusStore(args.db) as store:
        print(json.dumps(coverage_report(store, args.topic), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
