"""Assemble everything the demo page shows into one JSON file.

Sources (all already on disk, nothing is recomputed here):
  outputs/events/<topic>_catalog.json   event catalog (nodes + long tail)
  outputs/chain/<topic>.json            event graph (typed edges with evidence)
  outputs/sentiment/<topic>.json        sentiment / stance aggregates
  data/corpus.db                        heat series (keep rows only)

Heat definition (design D9): daily counts of `keep` rows per platform — Bluesky posts,
Weibo posts, news articles — plus daily interactions (replies + quotes). The page
normalises each platform to its own peak; absolute volumes are kept for the bar chart.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crawl_demo.chain import load_catalog
from crawl_demo.quality import SCORER_VERSION
from crawl_demo.storage import CorpusStore

OUT_DIR = Path('outputs/demo')
CHAIN_DIR = Path('outputs/chain')
SENTIMENT_DIR = Path('outputs/sentiment')
TOPICS_DIR = Path('outputs/topics')
ENTITIES_DIR = Path('outputs/entities')

# 议题泳道：按事件名里的关键词归类（透明、可改；图谱的 y 轴用它）
LANES: list[tuple[str, list[str]]] = [
    ('丑闻曝光', ['出轨', '婚外情', '曝光', '承认', '致歉', '道歉', '桃色', '不忠', '私德']),
    ('董事会与调查', ['董事会', '调查', '律所', '审计', '合规', '留任', '罢免', '独立董事', '薪酬']),
    ('辞职与复职', ['辞任', '辞职', '复职', '临时CEO', '克雷斯', '继任', '遴选', '猎头', '返岗', '回归']),
    ('国会与听证', ['听证', '国会', '参院', '众院', '议员', '作证', '质询', '外委会', '情报委员会']),
    ('芯片出口管制', ['芯片', '出口', '管制', 'H200', '走私', '转运', '许可证', '商务部', '黑名单', '俄罗斯', '伊朗']),
    ('股价与市场', ['股价', '市值', '财报', '市场', '投资者', '做空', '基金', '清算', '股票']),
    ('政府与政要', ['特朗普', '万斯', '白宫', '马斯克', '卢特尼克', '鲁比奥', '外交部', 'FBI', '司法部', '商务部']),
    ('媒体与舆论', ['媒体', '报道', '记者', '舆论', '请愿', '声援', '批评', '施压', '民调', '社交']),
    ('关联人物与公司', ['黄乐', 'Megaspeed', '家属', '女伴', '供应商', '客户']),
]


def lane_of(label: str) -> str:
    for name, keywords in LANES:
        if any(k.lower() in label.lower() for k in keywords):
            return name
    return '其他'


def heat(store: CorpusStore, topic: str, start: str, end: str) -> dict[str, Any]:
    """每天的 keep 量：Bluesky 主帖 / 微博主帖 / 新闻 / 互动（回复+引用）。"""
    days: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    for row in store.conn.execute(
        'SELECT p.platform, substr(p.post_time, 1, 10) AS day FROM social_posts p JOIN quality_scores q '
        "ON q.target_table = 'social_posts' AND q.target_id = p.id AND q.scorer_version = ? AND q.label = 'keep' "
        'WHERE p.topic = ? AND p.post_time IS NOT NULL', (SCORER_VERSION, topic),
    ):
        if row['day']:
            days[row['day']][row['platform']] += 1
    for row in store.conn.execute(
        'SELECT n.source_type, substr(n.published_at, 1, 10) AS day FROM news_articles n JOIN quality_scores q '
        "ON q.target_table = 'news_articles' AND q.target_id = n.id AND q.scorer_version = ? AND q.label = 'keep' "
        'WHERE n.topic = ? AND n.published_at IS NOT NULL', (SCORER_VERSION, topic),
    ):
        if row['day']:
            days[row['day']]['news'] += 1
    for row in store.conn.execute(
        'SELECT c.platform, substr(c.post_time, 1, 10) AS day FROM interactions c JOIN quality_scores q '
        "ON q.target_table = 'interactions' AND q.target_id = c.id AND q.scorer_version = ? AND q.label = 'keep' "
        "WHERE c.topic = ? AND c.interaction_type IN ('reply', 'quote') AND c.post_time IS NOT NULL",
        (SCORER_VERSION, topic),
    ):
        if row['day']:
            days[row['day']][f"inter_{row['platform']}"] += 1
    axis = sorted(d for d in days if start[:10] <= d < end[:10])
    keys = ['bluesky', 'weibo', 'news', 'inter_bluesky', 'inter_weibo']
    series = {k: [days[d].get(k, 0) for d in axis] for k in keys}
    return {'days': axis, 'series': series,
            'totals': {k: sum(v) for k, v in series.items()},
            'peak': {k: max(v) if v else 0 for k, v in series.items()}}


def corpus_stats(store: CorpusStore, topic: str) -> dict[str, Any]:
    def count(table: str) -> int:
        return store.conn.execute(f'SELECT COUNT(*) FROM {table} WHERE topic = ?', (topic,)).fetchone()[0]

    def keep(table: str) -> int:
        return store.conn.execute(
            'SELECT COUNT(*) FROM quality_scores WHERE topic = ? AND scorer_version = ? '
            'AND target_table = ? AND label = ?', (topic, SCORER_VERSION, table, 'keep')).fetchone()[0]

    stats = {t: {'rows': count(t), 'keep': keep(t)} for t in ('news_articles', 'social_posts', 'interactions')}
    stats['news_full_text'] = store.conn.execute(
        "SELECT COUNT(*) FROM news_articles WHERE topic = ? AND content_scope = 'full_text'", (topic,)).fetchone()[0]
    stats['days_news'] = store.conn.execute(
        'SELECT COUNT(DISTINCT substr(published_at, 1, 10)) FROM news_articles WHERE topic = ? '
        'AND published_at IS NOT NULL', (topic,)).fetchone()[0]
    stats['days_posts'] = store.conn.execute(
        'SELECT COUNT(DISTINCT substr(post_time, 1, 10)) FROM social_posts WHERE topic = ? '
        'AND post_time IS NOT NULL', (topic,)).fetchone()[0]
    stats['media_sources'] = store.conn.execute(
        'SELECT COUNT(DISTINCT source_name) FROM news_articles WHERE topic = ?', (topic,)).fetchone()[0]
    return stats


def build(topic: str, db: str, start: str, end: str, description: str, limit: int) -> dict[str, Any]:
    catalog = load_catalog(topic)
    events = sorted(catalog['events'], key=lambda e: -e['doc_count'])
    head, tail = events[:limit], events[limit:]
    chain_path = CHAIN_DIR / f'{topic}.json'
    chain = json.loads(chain_path.read_text(encoding='utf-8')) if chain_path.exists() else None
    sent_path = SENTIMENT_DIR / f'{topic}.json'
    sentiment = json.loads(sent_path.read_text(encoding='utf-8')) if sent_path.exists() else None
    if sentiment:
        sentiment = {k: v for k, v in sentiment.items() if k != 'items'}
    node_quotes = {n['node_id']: n.get('evidence_quotes', []) for n in (chain or {}).get('nodes', [])}
    topics_path = TOPICS_DIR / f'{topic}.json'
    topics = json.loads(topics_path.read_text(encoding='utf-8')) if topics_path.exists() else None
    by_id = {t['id']: t for t in (topics or {}).get('topics', [])}
    event_topic = (topics or {}).get('event_topic', {})
    ent_path = ENTITIES_DIR / f'{topic}.json'
    entities = json.loads(ent_path.read_text(encoding='utf-8')) if ent_path.exists() else None
    event_entity = (entities or {}).get('event_entity', {})

    def topic_of(eid: str) -> tuple[str, list[dict[str, Any]]]:
        """事件的所属话题：一级议题当泳道，二级议题挂在事件上。"""
        picked = [by_id[t] for t in event_topic.get(eid, []) if t in by_id]
        top = next((t['label'] for t in picked if t['level'] == 1), '未归类')
        return top, [{'id': t['id'], 'label': t['label'], 'level': t['level']} for t in picked]

    with CorpusStore(db) as store:
        events = []
        for e in head:
            lane, picked = topic_of(e['id'])
            events.append({'id': e['id'], 'label': e['label'], 'date': e['date'], 'doc_count': e['doc_count'],
                           'first_doc_time': e['first_doc_time'], 'last_doc_time': e['last_doc_time'],
                           'kinds': e['kinds'], 'lane': lane, 'topics': picked,
                           'entities': event_entity.get(e['id'], []),
                           'quotes': node_quotes.get(e['id'], [])})
        lanes = [t['label'] for t in (topics or {}).get('topics', []) if t['level'] == 1] or \
                [name for name, _ in LANES]
        return {
            'topic': topic,
            'description': description,
            'window': [start, end],
            'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'stats': corpus_stats(store, topic),
            'heat': heat(store, topic, start, end),
            'events': events,
            'tail': [{'id': e['id'], 'label': e['label'], 'date': e['date'], 'doc_count': e['doc_count']}
                     for e in tail],
            'lanes': lanes + ['未归类'],
            'topics': {'topics': (topics or {}).get('topics', []),
                       'topic_edges': (topics or {}).get('topic_edges', []),
                       'flow': (topics or {}).get('flow')} if topics else None,
            'catalog': {'event_count': catalog.get('event_count'),
                        'expand_merged': catalog.get('expand_merged')},
            'entities': entities,
            'chain': chain,
            'sentiment': sentiment,
        }


def main() -> None:
    from crawl_demo.ingest import PRESETS

    parser = argparse.ArgumentParser(description='组装 demo 页面要用的全部数据')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    parser.add_argument('--limit', type=int, default=136, help='事件线用前 N 个事件')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    preset = next((p for p in PRESETS.values() if p['topic'] == args.topic), {})
    start, end = preset.get('start', '2026-09-01T00:00:00Z'), preset.get('end', '2026-12-12T00:00:00Z')
    data = build(args.topic, args.db, start, end, preset.get('description', args.topic), args.limit)
    out = args.out or (OUT_DIR / f'{args.topic}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'out': str(out), 'events': len(data['events']), 'tail': len(data['tail']),
                      'days': len(data['heat']['days']), 'heat_totals': data['heat']['totals'],
                      'chain': bool(data['chain']), 'sentiment': bool(data['sentiment'])},
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
