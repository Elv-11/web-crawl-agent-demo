"""Is the corpus enough? Random-subset experiments on the event catalog (design doc §9.5).

Every non-garbage doc is a sampling unit; `events.py` tells which canonical events each
doc mentions. From that incidence matrix:

1. Event saturation (rarefaction, Gotelli & Colwell 2001): draw random subsets of
   10%..100% of the docs (`--repeats` each) and count events supported by >= m docs.
   If the curve is flat near 100%, more docs of the same kind would rarely add events.
2. Unseen-event estimate (Chao2, Chao 1987; coverage, Chao & Jost 2012): from events seen
   in exactly one / two docs, estimate how many events the sources hold that we missed.
3. Chain stability: for subsets 20/40/60/80/100% x 3 seeds the LLM picks the key events
   and their transitions; node/edge overlap with the 100% chains, against the noise floor
   of the 100% runs among themselves.
4. Time-order curve: cumulative events by first mention — for showing evolution only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo.chain import _llm_json, _load_docs
from crawl_demo.events import catalog_path
from crawl_demo.storage import CorpusStore

OUT_DIR = Path('outputs/sufficiency')
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
CHAIN_FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
CHAIN_INPUT_EVENTS = 40

CHAIN_PROMPT = (
    '你是事件演化链分析器。专题：{description}\n'
    '下面是从语料中整理出的候选事件：编号|最早被提及日期|提及文档数|事件名|两条原文样例。\n'
    '请选出构成这条事件演化链的 6~12 个关键事件，并给出它们之间的传导关系（哪个事件引出了哪个事件），'
    '只保留真正有因果或引发关系的边，不要全连接。\n'
    '只输出 JSON：{{"nodes":["E0001", ...],"edges":[{{"from":"E0001","to":"E0002"}}]}}'
)


def incidence(store: CorpusStore, topic: str, catalog: dict[str, Any]) -> tuple[list[str], dict[str, set[str]]]:
    docs = [d['ref'] for d in _load_docs(store, topic) if d.get('time')]
    doc_events: dict[str, set[str]] = defaultdict(set)
    for ev in catalog['events']:
        for ref in ev['docs']:
            doc_events[ref].add(ev['id'])
    return docs, doc_events


def events_in(sample: list[str], doc_events: dict[str, set[str]], min_support: int) -> dict[str, int]:
    support: dict[str, int] = defaultdict(int)
    for ref in sample:
        for eid in doc_events.get(ref, ()):
            support[eid] += 1
    return {e: n for e, n in support.items() if n >= min_support}


def rarefaction(docs: list[str], doc_events: dict[str, set[str]], repeats: int,
                min_supports: tuple[int, ...] = (1, 3), seed: int = 0) -> dict[str, Any]:
    rng = random.Random(seed)
    curves: dict[str, list[dict[str, float]]] = {f'm{m}': [] for m in min_supports}
    for frac in FRACTIONS:
        counts: dict[int, list[int]] = {m: [] for m in min_supports}
        for _ in range(1 if frac == 1.0 else repeats):
            sample = rng.sample(docs, round(frac * len(docs)))
            for m in min_supports:
                counts[m].append(len(events_in(sample, doc_events, m)))
        for m in min_supports:
            curves[f'm{m}'].append({'fraction': frac, 'mean': statistics.mean(counts[m]),
                                    'sd': statistics.pstdev(counts[m])})
    return curves


def chao2(docs: list[str], doc_events: dict[str, set[str]]) -> dict[str, float]:
    support = events_in(docs, doc_events, 1)
    t = len(docs)
    s_obs = len(support)
    q1 = sum(1 for n in support.values() if n == 1)
    q2 = sum(1 for n in support.values() if n == 2)
    u = sum(support.values())
    k = (t - 1) / t
    est = s_obs + k * q1 * q1 / (2 * q2) if q2 else s_obs + k * q1 * (q1 - 1) / 2
    coverage = 1 - (q1 / u) * ((t - 1) * q1 / ((t - 1) * q1 + 2 * q2)) if u else 0.0
    return {'docs': t, 'S_obs': s_obs, 'Q1_singletons': q1, 'Q2_doubletons': q2, 'chao2': round(est, 1),
            'completeness': round(s_obs / est, 3) if est else 0.0, 'sample_coverage': round(coverage, 4)}


def topk_stability(docs: list[str], doc_events: dict[str, set[str]], ks: tuple[int, ...] = (12, 20, 40),
                   repeats: int = 30, seed: int = 11) -> dict[str, Any]:
    """Node stability without the LLM: the top-K events by support in a random subset vs the
    top-K of the full corpus (Jaccard). Separates data effects from chain-builder noise."""
    def top(sample: list[str], k: int) -> set[str]:
        support = events_in(sample, doc_events, 1)
        return {e for e, _ in sorted(support.items(), key=lambda kv: (-kv[1], kv[0]))[:k]}
    full = {k: top(docs, k) for k in ks}
    rng = random.Random(seed)
    out: dict[str, Any] = {}
    for frac in CHAIN_FRACTIONS[:-1]:
        js: dict[int, list[float]] = {k: [] for k in ks}
        for _ in range(repeats):
            sample = rng.sample(docs, round(frac * len(docs)))
            for k in ks:
                js[k].append(_jaccard(top(sample, k), full[k]))
        out[f'{int(frac * 100)}%'] = {f'top{k}': round(statistics.mean(v), 3) for k, v in js.items()}
    return out


def time_order_curve(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    firsts = sorted((ev['first_doc_time'] or '')[:10] for ev in catalog['events'] if ev['first_doc_time'])
    curve, total = [], 0
    for day in sorted(set(firsts)):
        total += firsts.count(day)
        curve.append({'day': day, 'cumulative_events': total})
    return curve


def _chain_input(sample: list[str], doc_events: dict[str, set[str]], catalog: dict[str, Any],
                 texts: dict[str, tuple[str, str]], rng: random.Random) -> str:
    support = events_in(sample, doc_events, 1)
    by_id = {ev['id']: ev for ev in catalog['events']}
    sample_set = set(sample)
    lines = []
    for eid, n in sorted(support.items(), key=lambda kv: -kv[1])[:CHAIN_INPUT_EVENTS]:
        ev = by_id[eid]
        refs = sorted(r for r in ev['docs'] if r in sample_set)
        first = min((texts[r][0] for r in refs if r in texts), default='')[:10]
        examples = ' / '.join(texts[r][1][:120] for r in rng.sample(refs, min(2, len(refs))) if r in texts)
        lines.append(f'{eid}|{first}|{n}|{ev["label"]}|{examples}')
    return '\n'.join(lines)


async def chain_runs(store: CorpusStore, topic: str, description: str, docs: list[str],
                     doc_events: dict[str, set[str]], catalog: dict[str, Any], seeds: int) -> list[dict[str, Any]]:
    texts = {d['ref']: (d['time'] or '', d['text'].replace('\n', ' ')) for d in _load_docs(store, topic)}
    jobs = []
    for frac in CHAIN_FRACTIONS:
        for seed in range(seeds):
            rng = random.Random(1000 + seed)
            sample = docs if frac == 1.0 else rng.sample(docs, round(frac * len(docs)))
            jobs.append((frac, seed, _chain_input(sample, doc_events, catalog, texts, rng)))
    sem = asyncio.Semaphore(5)

    async def one(frac: float, seed: int, user: str) -> dict[str, Any]:
        async with sem:
            for attempt in range(3):
                try:
                    raw = await _llm_json(CHAIN_PROMPT.format(description=description), user)
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 2:
                        print(f'[sufficiency] chain run failed: {exc}', file=sys.stderr)
                        raw = {}
        nodes = sorted({str(n) for n in raw.get('nodes') or []})
        edges = sorted({(str(e.get('from')), str(e.get('to'))) for e in raw.get('edges') or []
                        if e.get('from') in nodes and e.get('to') in nodes and e.get('from') != e.get('to')})
        return {'fraction': frac, 'seed': seed, 'nodes': nodes, 'edges': [list(e) for e in edges]}

    return list(await asyncio.gather(*(one(*j) for j in jobs)))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def chain_stability(runs: list[dict[str, Any]]) -> dict[str, Any]:
    full = [r for r in runs if r['fraction'] == 1.0]
    out: dict[str, Any] = {}
    noise = [(_jaccard(set(a['nodes']), set(b['nodes'])), _jaccard({tuple(e) for e in a['edges']},
                                                                   {tuple(e) for e in b['edges']}))
             for a, b in combinations(full, 2)]
    out['noise_floor'] = {'node_jaccard': round(statistics.mean(n for n, _ in noise), 3) if noise else None,
                          'edge_jaccard': round(statistics.mean(e for _, e in noise), 3) if noise else None}
    full_nodes = set().union(*(set(r['nodes']) for r in full)) if full else set()
    for frac in CHAIN_FRACTIONS[:-1]:
        sub = [r for r in runs if r['fraction'] == frac]
        node_j = [_jaccard(set(s['nodes']), set(f['nodes'])) for s in sub for f in full]
        edge_j = [_jaccard({tuple(e) for e in s['edges']}, {tuple(e) for e in f['edges']}) for s in sub for f in full]
        recall = [len(set(s['nodes']) & full_nodes) / len(full_nodes) if full_nodes else 0 for s in sub]
        out[f'{int(frac * 100)}%'] = {'node_jaccard_vs_full': round(statistics.mean(node_j), 3),
                                      'edge_jaccard_vs_full': round(statistics.mean(edge_j), 3),
                                      'full_node_recall': round(statistics.mean(recall), 3)}
    return out


def _svg_panel(title: str, series: list[tuple[str, str, list[tuple[float, float]]]], x_labels: list[str],
               y_max: float, x0: int, y0: int, w: int = 420, h: int = 240) -> str:
    """One line chart; series = (name, colour, [(x in 0..1, y)])."""
    out = [f'<text x="{x0}" y="{y0 - 12}" font-size="14" font-weight="bold">{title}</text>',
           f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>']
    for i in range(5):
        y = y0 + h - h * i / 4
        out.append(f'<text x="{x0 - 6}" y="{y + 4}" font-size="10" text-anchor="end">{y_max * i / 4:g}</text>')
        out.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + w}" y2="{y}" stroke="#eee"/>')
    for i, label in enumerate(x_labels):
        x = x0 + w * i / max(len(x_labels) - 1, 1)
        out.append(f'<text x="{x}" y="{y0 + h + 14}" font-size="10" text-anchor="middle">{label}</text>')
    for k, (name, colour, pts) in enumerate(series):
        path = ' '.join(f'{x0 + w * px:.1f},{y0 + h - h * py / y_max:.1f}' for px, py in pts)
        out.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2"/>')
        out.append(f'<text x="{x0 + 8}" y="{y0 + 16 + 14 * k}" font-size="11" fill="{colour}">{name}</text>')
    return '\n'.join(out)


def write_svg(result: dict[str, Any], path: Path) -> None:
    rare = result['rarefaction']
    fr = [p['fraction'] for p in rare['m1']]
    xs = [f'{int(f * 100)}%' for f in fr]
    n_events = rare['m1'][-1]['mean']
    major = result['major_events']['found_at']
    stab = result.get('topk_stability', {})
    timeline = result['time_order']
    days = [t['day'] for t in timeline]
    panels = [
        _svg_panel('随机子集的事件数（饱和曲线）', [
            ('至少 1 篇提及', '#1f77b4', [(p['fraction'], p['mean']) for p in rare['m1']]),
            ('至少 3 篇提及', '#ff7f0e', [(p['fraction'], p['mean']) for p in rare['m3']]),
        ], xs, n_events, 60, 50),
        _svg_panel('主要事件（全量 ≥10 篇）找回率 / 前 K 事件重合度', [
            ('主要事件找回率', '#2ca02c', [(0.0, 0.0)] + [(int(k[:-1]) / 100, v) for k, v in major.items()]),
            ('前 20 事件 Jaccard', '#d62728', [(int(k[:-1]) / 100, v['top20']) for k, v in stab.items()] + [(1.0, 1.0)]),
            ('前 40 事件 Jaccard', '#9467bd', [(int(k[:-1]) / 100, v['top40']) for k, v in stab.items()] + [(1.0, 1.0)]),
        ], ['0%', '25%', '50%', '75%', '100%'], 1.0, 560, 50),
        _svg_panel('按时间顺序累计的事件数（只用于展示演化）', [
            ('累计事件', '#1f77b4', [(i / max(len(days) - 1, 1), t['cumulative_events']) for i, t in enumerate(timeline)]),
        ], [days[0], days[len(days) // 2], days[-1]] if days else [], n_events, 60, 360, w=920),
    ]
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="660" font-family="sans-serif">'
                    '<rect width="100%" height="100%" fill="white"/>' + '\n'.join(panels) + '</svg>', encoding='utf-8')


def main() -> None:
    from crawl_demo.ingest import PRESETS

    parser = argparse.ArgumentParser(description='随机子集实验：事件饱和 + 未见事件估计 + 链稳定性')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--chain-seeds', type=int, default=3)
    parser.add_argument('--skip-chain', action='store_true')
    parser.add_argument('--keep-chain', action='store_true', help='复用上次输出里的 chain_runs，不再调 LLM')
    args = parser.parse_args()
    load_dotenv()
    description = next((p.get('description') for p in PRESETS.values() if p['topic'] == args.topic), args.topic)
    catalog = json.loads(catalog_path(args.topic).read_text(encoding='utf-8'))
    with CorpusStore(args.db) as store:
        docs, doc_events = incidence(store, args.topic, catalog)
        result: dict[str, Any] = {
            'topic': args.topic, 'docs': len(docs), 'docs_with_events': sum(1 for d in docs if doc_events.get(d)),
            'events': catalog['event_count'],
            'rarefaction': rarefaction(docs, doc_events, args.repeats),
            'chao2': chao2(docs, doc_events),
            'topk_stability': topk_stability(docs, doc_events, repeats=min(args.repeats, 10)),
            'time_order': time_order_curve(catalog),
        }
        major = {ev['id'] for ev in catalog['events'] if ev['doc_count'] >= 10}
        rng = random.Random(7)
        result['major_events'] = {'count': len(major), 'found_at': {
            f'{int(f * 100)}%': round(statistics.mean(
                len(major & set(events_in(rng.sample(docs, round(f * len(docs))), doc_events, 1))) / len(major)
                for _ in range(args.repeats)), 3) if major else None
            for f in (0.1, 0.2, 0.4)}}
        previous = OUT_DIR / f'{args.topic}.json'
        if args.keep_chain and previous.exists():
            runs = json.loads(previous.read_text(encoding='utf-8'))['chain_runs']
            result['chain_runs'] = runs
            result['chain_stability'] = chain_stability(runs)
        elif not args.skip_chain:
            runs = asyncio.run(chain_runs(store, args.topic, description, docs, doc_events, catalog, args.chain_seeds))
            result['chain_runs'] = runs
            result['chain_stability'] = chain_stability(runs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{args.topic}.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    write_svg(result, OUT_DIR / f'{args.topic}.svg')
    brief = {k: v for k, v in result.items() if k not in ('time_order', 'chain_runs')}
    print(json.dumps(brief, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
