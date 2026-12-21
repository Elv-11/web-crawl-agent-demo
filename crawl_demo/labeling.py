"""Human check of the garbage filter (design doc §9.6).

export: stratified sample of ~300 rows from the latest quality scores. Strata are
        (table/platform) x (rules label keep/drop); half of the sample goes to `drop`
        (to measure false drops), half to `keep` (to measure leaked garbage), split across
        groups by size with at least `MIN_PER_STRATUM` each.
score:  read the CSV after the `human_garbage` column is filled (1 = garbage, 0 = not) and
        report, per stratum and weighted back to the population:
        - false-drop rate = share of rules-`drop` rows a human says are NOT garbage;
        - leak rate       = share of rules-`keep` rows a human says ARE garbage;
        with Wilson 95% intervals.

Garbage, for the human labeler: no downstream use (evidence / sentiment / spread / topic
turn) would want it — empty, link/mention/emoji only, pure filler ("哈哈哈", "Yep"),
repetition, bot or trending-list templates, an exact copy of an earlier text, or fully
unrelated to the topic (judge comments together with the shown root post). Short opinions
and emotions ("WTF", "活该") are NOT garbage.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from crawl_demo.quality import SCORER_VERSION
from crawl_demo.storage import CorpusStore

OUT_DIR = Path('outputs/labeling')
MIN_PER_STRATUM = 10
FIELDS = ['sample_id', 'stratum', 'target_table', 'target_id', 'platform', 'rules_label', 'reasons',
          'info_score', 'rel_score', 'text', 'context', 'human_garbage', 'note']


def _population(store: CorpusStore, topic: str) -> list[dict[str, Any]]:
    rows = []
    q = ('SELECT q.target_table, q.target_id, q.label, q.reasons, q.info_score, q.rel_score FROM quality_scores q '
         'WHERE q.topic = ? AND q.scorer_version = ?')
    meta: dict[tuple[str, int], dict[str, str]] = {}
    for r in store.conn.execute('SELECT id, source_type, title, content FROM news_articles WHERE topic = ?', (topic,)):
        meta[('news_articles', r['id'])] = {'platform': r['source_type'],
                                            'text': (r['title'] or '') + '\n' + (r['content'] or '')[:400],
                                            'context': ''}
    root_text: dict[tuple[str, str], str] = {}
    for r in store.conn.execute('SELECT id, platform, post_id, post_uri, text, full_text, embed_text '
                                'FROM social_posts WHERE topic = ?', (topic,)):
        text = (r['full_text'] or r['text'] or '') + (f"\n[链接卡片/引用] {r['embed_text']}" if r['embed_text'] else '')
        meta[('social_posts', r['id'])] = {'platform': r['platform'], 'text': text, 'context': ''}
        root_text[(r['platform'], r['post_id'])] = text
        if r['post_uri']:
            root_text[(r['platform'], r['post_uri'])] = text
    for r in store.conn.execute('SELECT article_id, title FROM news_articles WHERE topic = ? AND article_id != ""',
                                (topic,)):
        root_text[('thepaper', r['article_id'])] = r['title'] or ''
    for r in store.conn.execute("SELECT id, platform, post_ref, text FROM interactions WHERE topic = ? "
                                "AND interaction_type IN ('reply', 'quote')", (topic,)):
        meta[('interactions', r['id'])] = {'platform': r['platform'], 'text': r['text'] or '',
                                           'context': root_text.get((r['platform'], r['post_ref']), '')}
    for r in store.conn.execute(q, (topic, SCORER_VERSION)):
        m = meta.get((r['target_table'], r['target_id']))
        if m is None:
            continue
        group = f"{r['target_table']}/{m['platform']}"
        reasons = json.loads(r['reasons'])
        context = m['context'][:300]
        if 'duplicate' in reasons:
            context = '[规则：与更早的一条内容同文，只保留最早那条] ' + context
        rows.append({'stratum': f"{group}/{r['label']}", 'group': group, 'target_table': r['target_table'],
                     'target_id': r['target_id'], 'platform': m['platform'], 'rules_label': r['label'],
                     'reasons': ','.join(reasons), 'info_score': r['info_score'],
                     'rel_score': r['rel_score'], 'text': m['text'][:600], 'context': context})
    return rows


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` across strata proportionally, at least MIN_PER_STRATUM (or the stratum size)."""
    alloc = {s: min(n, MIN_PER_STRATUM) for s, n in sizes.items()}
    left = total - sum(alloc.values())
    pool = {s: n - alloc[s] for s, n in sizes.items() if n > alloc[s]}
    weight = sum(pool.values())
    if left > 0 and weight:
        for s, n in pool.items():
            alloc[s] += min(n, int(left * n / weight))
    return alloc


def export(store: CorpusStore, topic: str, total: int, seed: int) -> tuple[Path, dict[str, Any]]:
    rows = _population(store, topic)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_stratum[r['stratum']].append(r)
    plan: dict[str, int] = {}
    for label in ('drop', 'keep'):
        sizes = {s: len(v) for s, v in by_stratum.items() if s.endswith('/' + label)}
        plan.update(allocate(sizes, total // 2))
    rng = random.Random(seed)
    sample = []
    for stratum in sorted(plan):
        sample.extend(rng.sample(by_stratum[stratum], plan[stratum]))
    rng.shuffle(sample)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f'sample_{SCORER_VERSION}.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i, r in enumerate(sample, 1):
            writer.writerow({**{k: r.get(k, '') for k in FIELDS}, 'sample_id': i, 'human_garbage': '', 'note': ''})
    sizes_all = {s: len(v) for s, v in by_stratum.items()}
    (OUT_DIR / f'strata_{SCORER_VERSION}.json').write_text(
        json.dumps({'population': sizes_all, 'sample': plan}, ensure_ascii=False, indent=1), encoding='utf-8')
    return path, {'rows': len(sample), 'strata': plan}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def score(csv_path: Path) -> dict[str, Any]:
    strata_file = csv_path.parent / csv_path.name.replace('sample_', 'strata_').replace('.csv', '.json')
    population = json.loads(strata_file.read_text(encoding='utf-8'))['population']
    with csv_path.open(encoding='utf-8-sig') as fh:
        rows = [r for r in csv.DictReader(fh) if r['human_garbage'].strip() in ('0', '1')]
    per: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        human_garbage = r['human_garbage'].strip() == '1'
        wrong = (r['rules_label'] == 'drop') != human_garbage
        per[r['stratum']]['n'] += 1
        per[r['stratum']]['wrong'] += int(wrong)
    out: dict[str, Any] = {'labeled': len(rows), 'strata': {}}
    for label, metric in (('drop', 'false_drop_rate'), ('keep', 'leak_rate')):
        num = den = 0.0
        for stratum, c in sorted(per.items()):
            if not stratum.endswith('/' + label):
                continue
            rate = c['wrong'] / c['n']
            out['strata'][stratum] = {'n': c['n'], 'wrong': c['wrong'], metric: round(rate, 3),
                                      'ci95': wilson(c['wrong'], c['n'])}
            weight = population.get(stratum, 0)
            num += rate * weight
            den += weight
        n_total = sum(c['n'] for s, c in per.items() if s.endswith('/' + label))
        k_total = sum(c['wrong'] for s, c in per.items() if s.endswith('/' + label))
        out[metric] = {'weighted': round(num / den, 3) if den else None, 'raw': f'{k_total}/{n_total}',
                       'raw_ci95': wilson(k_total, n_total)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='质量过滤人工标注：导出分层样本 / 计算误杀率与漏网率')
    sub = parser.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('export')
    ex.add_argument('--topic', default='jensen_rumor_geopolitics')
    ex.add_argument('--db', default='data/corpus.db')
    ex.add_argument('--total', type=int, default=300)
    ex.add_argument('--seed', type=int, default=42)
    sc = sub.add_parser('score')
    sc.add_argument('csv', type=Path)
    args = parser.parse_args()
    if args.cmd == 'export':
        with CorpusStore(args.db) as store:
            path, info = export(store, args.topic, args.total, args.seed)
        print(json.dumps({'path': str(path), **info}, ensure_ascii=False, indent=1))
    else:
        print(json.dumps(score(args.csv), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
