"""实体抽取：每个事件里出现了哪些人物、机构、政策文件、产品技术。

输入是事件表里头部的事件（默认和图谱一样取前 136 个），每个事件带上它的原句当上下文，
让 LLM 列出事件里明确出现的实体和它在事件里的角色。同一实体跨事件自动合并。

输出 `outputs/entities/<topic>.json`：
  entities      合并后的实体（id / name / type / event_count / events / aliases）
  event_entity  事件 → 实体列表（含角色）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo.chain import LEGACY_TOPICS, _llm, check_topic, load_catalog

OUT_DIR = Path('outputs/entities')
BATCH = 30
CONCURRENCY = 4
MAX_PER_EVENT = 6
TYPES = ['人物', '机构', '政策文件', '产品技术']

# 旧专题人工确认的固定别名；新专题只使用调用方提供的显式别名。
AliasGroups = Sequence[tuple[str, str, Sequence[str]]]
ALIAS_GROUPS: list[tuple[str, str, list[str]]] = [
    ('人物', '霍华德·卢特尼克', ['卢特尼克']),
    ('人物', '科莱特·克雷斯', ['克雷斯']),
    ('机构', '美国国会', ['国会']),
    ('机构', '中国外交部', ['外交部']),
    ('机构', '美国联邦调查局', ['FBI']),
    ('机构', '美国国会参议院银行委员会', ['美国参议院银行委员会']),
    ('机构', '英伟达', ['英伟达公司']),
    ('机构', '迈络思', ['Mellanox']),
    ('机构', '国家安全与出口管制委员会', ['国家安全与出口管制监督委员会']),
    ('产品技术', 'AI芯片', ['芯片', '英伟达芯片']),
    ('产品技术', 'AI服务器', ['服务器']),
]

PROMPT = (
    '你是实体抽取器。专题：{description}\n'
    '下面每行是一个事件：编号|日期|报道量|事件名|一句原文。\n'
    '请列出这个事件里**明确出现**的实体，每个实体给：\n'
    'name（规范中文全称；人物用最常用的名字；机构写全称）\n'
    'type（只能是 人物 / 机构 / 政策文件 / 产品技术 之一）\n'
    'role（这个实体在事件里扮演什么角色，不超过 12 字）\n'
    f'每个事件最多 {MAX_PER_EVENT} 个实体；不确定就不列，不要凭常识补。\n'
    '只输出 JSON：{{"items":[{{"i":0,"entities":[{{"name":"...","type":"人物","role":"..."}}]}}]}}'
)


def _norm(name: str) -> str:
    return re.sub(r'[\s·・.,，。、()（）「」"\'《》]', '', name.strip()).lower()


def _lines(batch: list[dict[str, Any]]) -> str:
    out = []
    for i, e in enumerate(batch):
        quote = (e.get('quote') or '').replace('\n', ' ')[:120]
        out.append(f"{i}|{e.get('date') or '?'}|{e['doc_count']}|{e['label']}|{quote}")
    return '\n'.join(out)


async def extract(events: list[dict[str, Any]], description: str, *, batch: int = BATCH,
                  concurrency: int = CONCURRENCY) -> dict[str, list[dict[str, str]]]:
    sem = asyncio.Semaphore(concurrency)
    system = PROMPT.format(description=description)
    out: dict[str, list[dict[str, str]]] = defaultdict(list)

    async def run(chunk: list[dict[str, Any]]) -> None:
        async with sem:
            raw = await _llm(system, _lines(chunk))
        for row in raw.get('items') or []:
            idx = str(row.get('i', '')).strip()
            if not idx.isdigit() or int(idx) >= len(chunk):
                continue
            seen = set()
            for ent in row.get('entities') or []:
                name = str(ent.get('name') or '').strip()
                typ = str(ent.get('type') or '').strip()
                if not name or typ not in TYPES or _norm(name) in seen:
                    continue
                seen.add(_norm(name))
                out[chunk[int(idx)]['id']].append({'name': name, 'type': typ,
                                                   'role': str(ent.get('role') or '').strip()[:12]})

    chunks = [events[i:i + batch] for i in range(0, len(events), batch)]
    results = await asyncio.gather(*(run(c) for c in chunks), return_exceptions=True)
    for i, res in enumerate(results):
        if isinstance(res, Exception):
            print(f'[entities] batch {i} failed', file=sys.stderr)
    return dict(out)


def _alias_map(entries: list[tuple[str, str]], alias_groups: AliasGroups = ()) -> dict[tuple[str, str], str]:
    """把同类型、同实体的名字归到一个规范名；返回 (type, 规范化名) -> 规范显示名。"""
    keys = sorted({(typ, _norm(name)) for typ, name in entries if name and typ})
    display = {(typ, _norm(name)): name for typ, name in entries if name and typ}
    parent = {k: k for k in keys}

    def find(k: tuple[str, str]) -> tuple[str, str]:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 显式别名组：取规范名作为组名
    for typ, canonical, aliases in alias_groups:
        base = (typ, _norm(canonical))
        # 可能只抽到简称，规范名并不在原始条目里。
        parent.setdefault(base, base)
        for alias in [canonical, *aliases]:
            k = (typ, _norm(alias))
            if k in parent:
                union(base, k)

    # 人物：全名里包含简称（如「霍华德·卢特尼克」/「卢特尼克」）时保守合并；
    # 机构不这样做，避免把「中国」和「中国外交部」并到一起。
    persons = [k for k in keys if k[0] == '人物']
    for i, a in enumerate(persons):
        na = a[1]
        if len(na) < 2:
            continue
        for b in persons[i + 1:]:
            nb = b[1]
            if len(nb) < 2:
                continue
            if nb.endswith(na) or na.endswith(nb):
                union(a, b)

    groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)
    explicit = {(typ, _norm(alias)): canonical for typ, canonical, aliases in alias_groups
                for alias in [canonical, *aliases]}
    out: dict[tuple[str, str], str] = {}
    for members in groups.values():
        # 规范名：显式组优先，其次取最长的写法（人物全名 / 机构全称）
        names = sorted(display[m] for m in members)
        canonical = next((explicit[m] for m in members if m in explicit), None)
        if canonical is None:
            canonical = max(names, key=len)
        for m in members:
            out[m] = canonical
    return out


def merge(events: list[dict[str, Any]], event_entity: dict[str, list[dict[str, str]]], *,
          alias_groups: AliasGroups = ()) -> list[dict[str, Any]]:
    """同一实体跨事件合并：先按别名表归到规范名，再按（类型 + 规范名）归一。"""
    entries = [(ent['type'], ent['name']) for evs in event_entity.values() for ent in evs]
    amap = _alias_map(entries, alias_groups)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for e in events:
        for ent in event_entity.get(e['id'], []):
            canonical = amap[(ent['type'], _norm(ent['name']))]
            key = (ent['type'], _norm(canonical))
            g = groups.setdefault(key, {'name': canonical, 'type': ent['type'], 'events': [], 'aliases': set(),
                                        'roles': Counter()})
            g['events'].append(e['id'])
            g['aliases'].add(ent['name'])
            if ent.get('role'):
                g['roles'][ent['role']] += 1
    out = []
    for g in sorted(groups.values(), key=lambda g: (-len(g['events']), g['name'])):
        out.append({'id': f"X{len(out) + 1:03d}", 'name': g['name'], 'type': g['type'],
                    'event_count': len(set(g['events'])), 'events': sorted(set(g['events'])),
                    'aliases': sorted(a for a in g['aliases'] if a != g['name'])[:8],
                    'roles': [r for r, _ in g['roles'].most_common(3)]})
    return out


def remap(result: dict[str, Any], *, alias_groups: AliasGroups | None = None) -> dict[str, Any]:
    """不重跑抽取，只用现有 event_entity 按新的别名规则重算实体表和 id。"""
    if alias_groups is None:
        # 旧版离线 remap 没有记录别名配置。新产物显式记录配置，包括空列表。
        alias_groups = result.get('alias_groups', ALIAS_GROUPS)
    old = {x['id']: x for x in result.get('entities', [])}
    raw: dict[str, list[dict[str, str]]] = {}
    for eid, items in result.get('event_entity', {}).items():
        rows = []
        for it in items:
            base = old.get(it.get('id')) or {}
            typ = it.get('type') or base.get('type')
            name = it.get('name') or base.get('name')
            if typ and name:
                rows.append({'name': name, 'type': typ, 'role': it.get('role', '')})
        raw[eid] = rows
    entries = [(ent['type'], ent['name']) for rows in raw.values() for ent in rows]
    amap = _alias_map(entries, alias_groups)
    events = [{'id': eid} for eid in raw]
    entities = merge(events, raw, alias_groups=alias_groups)
    by_key = {(x['type'], _norm(x['name'])): x['id'] for x in entities}
    event_entity = {}
    for eid, rows in raw.items():
        seen = set()
        out = []
        for ent in rows:
            canonical = amap[(ent['type'], _norm(ent['name']))]
            key = (ent['type'], _norm(canonical))
            if key in seen:
                continue
            seen.add(key)
            out.append({'id': by_key[key], 'name': canonical, 'type': ent['type'],
                        'role': ent.get('role', '')})
        event_entity[eid] = out
    result = dict(result)
    result['alias_groups'] = list(alias_groups)
    result['entities'] = entities
    result['event_entity'] = event_entity
    return result


async def build(topic: str, description: str, limit: int, quotes: dict[str, str], *,
                catalog: dict[str, Any] | None = None,
                alias_groups: AliasGroups | None = None) -> dict[str, Any]:
    if catalog is None:
        catalog = load_catalog(topic)
    check_topic(topic, catalog)
    if alias_groups is None:
        alias_groups = ALIAS_GROUPS if topic in LEGACY_TOPICS else ()
    events = [{**e, 'quote': quotes.get(e['id'], '')}
              for e in sorted(catalog['events'], key=lambda e: -e['doc_count'])[:limit]]
    event_entity = await extract(events, description)
    return remap({
        'topic': topic,
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'event_count': len(events),
        'event_entity': {e['id']: event_entity.get(e['id'], []) for e in events},
        'unparsed_events': [e['id'] for e in events if not event_entity.get(e['id'])],
    }, alias_groups=alias_groups)


def main() -> None:
    from crawl_demo.ingest import PRESETS

    parser = argparse.ArgumentParser(description='实体抽取：每个事件里的人物 / 机构 / 政策文件 / 产品技术')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--limit', type=int, default=136)
    parser.add_argument('--merge-only', action='store_true', help='不重新调用 LLM，只按别名规则合并已有实体')
    args = parser.parse_args()
    load_dotenv()
    description = next((p.get('description') for p in PRESETS.values() if p['topic'] == args.topic), args.topic)
    out = OUT_DIR / f'{args.topic}.json'
    if args.merge_only:
        result = remap(json.loads(out.read_text(encoding='utf-8')))
    else:
        chain_path = Path('outputs/chain') / f'{args.topic}.json'
        quotes: dict[str, str] = {}
        if chain_path.exists():
            for n in json.loads(chain_path.read_text(encoding='utf-8'))['nodes']:
                if n.get('evidence_quotes'):
                    quotes[n['node_id']] = n['evidence_quotes'][0]['text']
        result = asyncio.run(build(args.topic, description, args.limit, quotes))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'out': str(out), 'entities': len(result['entities']),
                      'by_type': dict(Counter(x['type'] for x in result['entities'])),
                      'events_without_entity': len(result['unparsed_events'])}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
