"""Event graph: nodes from the event catalog, typed edges from rules + LLM.

Nodes are the catalog's top events (`crawl_demo.events`), so they are stable and
carry their own supporting documents. Edges are built for every pair of events
that the catalog says are mentioned in the same document:

1. evidence   verbatim sentences from the shared documents (never invented);
2. rules      causal / negation trigger words, same-storyline + time order, time proximity;
3. LLM        relation type + direction for every candidate pair, fixed input, temperature 0;
4. merge      rule and LLM agreeing -> confident edge; disagreeing -> low-confidence edge
              flagged `conflict`; LLM saying "no relation" -> no edge.

Relation types: 引发 causes / 推进 advances / 并发 concurrent / 矛盾 contradicts.
Direction must be supported by evidence; when it cannot be established the edge is
undirected rather than ordered by time. A pair without a supporting sentence never
becomes an edge.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from contextvars import ContextVar
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import httpx

from dotenv import load_dotenv

from crawl_demo.evidence import EvidenceQuote
from crawl_demo.quality import dropped_ids
from crawl_demo.storage import CorpusStore
from crawl_demo.transmission import (
    RELATION_LABELS,
    ChainCoverage,
    TimelineBucket,
    TransmissionChain,
    TransmissionEdge,
    TransmissionNode,
)

CATALOG_DIR = Path('outputs/events')
OUT_DIR = Path('outputs/chain')

CONCURRENT_DAYS = 14          # 并发：两个事件的时间差上限
PAIR_MAX_DOCS = 5             # 每对事件最多看几篇共现文档
ADVANCE_SIM = 0.25            # 推进：两个事件 label 的 2-gram Jaccard 下限（同一主线）
DUPLICATE_SIM = 0.40          # 疑似同一事件：label 相似度下限
DUPLICATE_DAYS = 10           # 疑似同一事件：日期相差上限
LLM_BATCH = 30
LLM_CONCURRENCY = 4

_SENT_SPLIT = re.compile(r'(?<=[。！？!?])\s*|(?<=\.)\s+|\n+')
_CJK = re.compile(r'[^一-鿿]')
_LATIN = re.compile(r'[a-z0-9]{3,}')

# 仅旧专题默认排除这些词；调用方传空列表可明确关闭。
LEGACY_TOPICS = frozenset({'jensen_rumor_geopolitics', 'jensen_benchmark'})
GENERIC_TERMS = ['黄仁勋', '英伟达', '辉达', '黄乐', 'nvidia', 'jensen', 'huang', 'nvda', 'ceo', '英伟']

CAUSAL_TRIGGERS = [
    '引发', '导致', '促使', '触发', '造成', '致使', '回应', '随后', '继而', '由此', '为此', '因此', '于是',
    'following', 'in response to', 'in the wake of', 'after', 'amid', 'sparked', 'prompted', 'led to',
    'resulted in', 'triggered', 'because of', 'due to',
]
NEGATION_TRIGGERS = [
    '否认', '辟谣', '反驳', '驳斥', '不属实', '不实', '称未', '并未', '未听取', '没有听取',
    'denies', 'denied', 'rejects', 'rejected', 'contradicts', 'refutes', 'refuted', 'not true', 'false',
    'no evidence', 'disputes',
]

RELATION_PROMPT = (
    '你是事件关系判定器。专题：{description}\n'
    '下面每组是两个事件，以及它们被同一批文档提到的证据句。请判断这两个事件之间的关系，'
    '只能从下面五种里选一个：\n'
    '传导：A 是 B 的直接原因或触发条件，B 是对 A 的回应\n'
    '递进：同一主线上，B 是 A 的下一步或升级\n'
    '并行：同期发生、被一起讨论，但没有因果证据\n'
    '对撞：两个事件的说法或结论相互冲突\n'
    '无关系：证据不支持它们之间有上述任何一种关系\n'
    '再判方向：A->B、B->A 或 无向。方向必须由证据支撑；判不出就选「无向」，不要按时间先后硬排。\n'
    '再从给出的证据句里挑一句最能支撑你判断的，原文照抄放进 quote。\n'
    '先写理由再下结论。只输出 JSON：'
    '{{"relations":[{{"i":0,"reason":"...","relation":"传导","direction":"A->B","quote":"原文照抄"}}]}}'
)


# ---------------------------------------------------------------------------
# LLM 调用
# ---------------------------------------------------------------------------

_in_llm_request = ContextVar('in_llm_request', default=False)


async def _llm_json(system: str, user: str, timeout: float | None = None) -> dict[str, Any]:
    """共享请求边界：保留计量，不向调用方或 HTTP 日志暴露请求信息。"""
    token = _in_llm_request.set(True)
    # HTTPX 的 INFO 含完整地址，httpcore 的 DEBUG 含连接和代理详情。
    loggers = [logging.getLogger(name) for name in (
        'httpx', 'httpcore.connection', 'httpcore.http11', 'httpcore.http2',
        'httpcore.proxy', 'httpcore.http_proxy', 'httpcore.socks_proxy',
    )]

    def outside_request(record: logging.LogRecord) -> bool:
        return not _in_llm_request.get()

    for logger in loggers:
        logger.addFilter(outside_request)
    try:
        result = await _request_llm(system, user, timeout)
        if not isinstance(result, dict):
            raise ValueError
        return result
    except Exception:
        raise RuntimeError('LLM 请求失败或响应无效') from None
    finally:
        for logger in loggers:
            logger.removeFilter(outside_request)
        _in_llm_request.reset(token)


async def _request_llm(system: str, user: str, timeout: float | None) -> dict[str, Any]:
    key = os.getenv('LLM_API_KEY')
    model = os.getenv('LLM_MODEL')
    base = os.getenv('LLM_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    if not (key and model):
        raise RuntimeError('LLM not configured (LLM_API_KEY / LLM_MODEL)')
    timeout = timeout or float(os.getenv('LLM_TIMEOUT', '240'))
    # 社媒采集要设 HTTPS_PROXY，内网 LLM 走它会连不上，所以不读环境代理；需要代理时显式设 LLM_PROXY
    from crawl_demo.benchmark_io import record_llm

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False,
                                 proxy=os.getenv('LLM_PROXY') or None) as client:
        request = client.build_request('POST',
            f'{base}/chat/completions',
            headers={'Authorization': f'Bearer {key}'},
            json={
                'model': model,
                'temperature': 0,
                'response_format': {'type': 'json_object'},
                'messages': [
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': user},
                ],
            },
        )
        try:
            resp = await client.send(request)
        except httpx.HTTPError as exc:
            record_llm(model, type(exc).__name__)
            raise
        if not resp.is_success:
            record_llm(model, resp.status_code)
            resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            record_llm(model, 'invalid_response_json')
            raise
        record_llm(model, resp.status_code, data.get('usage'))
        content = data['choices'][0]['message']['content']
    content = content.strip()
    if content.startswith('```'):
        content = re.sub(r'^```(?:json)?\s*', '', content)
        content = re.sub(r'\s*```$', '', content)
    return json.loads(content)


async def _llm(system: str, user: str, tries: int = 5, timeout: float = 120) -> dict[str, Any]:
    delay = 5.0
    for attempt in range(tries):
        try:
            return await _llm_json(system, user, timeout=timeout)
        except Exception:  # retry transient gateway errors
            if attempt == tries - 1:
                raise RuntimeError('LLM 调用失败，重试已耗尽') from None
            print(f'[chain] LLM retry {attempt + 1}/{tries - 1}', file=sys.stderr)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise AssertionError


# ---------------------------------------------------------------------------
# 语料加载 / 句子
# ---------------------------------------------------------------------------

def _utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return dt.replace(tzinfo=dt.tzinfo or timezone.utc).astimezone(timezone.utc)


def _load_docs(store: CorpusStore, topic: str, *, start: str | None = None,
               end: str | None = None) -> list[dict[str, Any]]:
    from crawl_demo.ingest import PRESETS

    preset = next((p for p in PRESETS.values() if p['topic'] == topic), {})
    start, end = start or preset.get('start'), end or preset.get('end')
    lower, upper = (_utc(start) if start else None), (_utc(end) if end else None)
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError('start must be before end')
    docs: list[dict[str, Any]] = []
    dropped = dropped_ids(store, topic)
    news = store.conn.execute(
        'SELECT id, title, content, content_scope, source_name, published_at '
        'FROM news_articles WHERE topic = ?', (topic,),
    ).fetchall()
    for n in news:
        if n['id'] in dropped['news_articles']:
            continue
        body = (n['content'] or '') if n['content_scope'] == 'full_text' else ''
        title = n['title'] or ''
        docs.append({'kind': 'news', 'text': title + '\n' + body if body else title,
                     'evidence_text': body, 'title': title, 'source': n['source_name'], 'time': n['published_at'],
                     'ref': f"news:{n['id']}"})
    posts = store.conn.execute(
        'SELECT id, post_id, platform, author, text, full_text, embed_text, post_time '
        'FROM social_posts WHERE topic = ?', (topic,),
    ).fetchall()
    for p in posts:
        if p['id'] in dropped['social_posts']:
            continue
        text = p['full_text'] or p['text'] or ''
        if p['embed_text']:
            text += '\n' + p['embed_text']
        docs.append({'kind': 'post', 'text': text, 'time': p['post_time'],
                     'source': p['platform'], 'author': p['author'],
                     'ref': f"post:{p['post_id']}"})
    comments = store.conn.execute(
        'SELECT id, text, post_time FROM interactions '
        "WHERE topic = ? AND interaction_type IN ('reply', 'quote')", (topic,),
    ).fetchall()
    for c in comments:
        if c['id'] in dropped['interactions']:
            continue
        docs.append({'kind': 'comment', 'text': c['text'] or '', 'time': c['post_time'],
                     'ref': f"comment:{c['id']}"})
    filtered = []
    for doc in docs:
        try:
            stamp = _utc(doc['time']) if doc['time'] else None
        except ValueError:
            stamp = None
        if stamp is None and (lower or upper):
            continue
        if stamp is not None:
            if (lower and stamp < lower) or (upper and stamp >= upper):
                continue
            doc['time'] = stamp.isoformat(timespec='microseconds').replace('+00:00', 'Z')
        else:
            doc['time'] = None
        filtered.append(doc)
    return filtered


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or '') if s.strip()]


def _has_kw(text: str, keywords: list[str]) -> bool:
    low = (text or '').lower()
    return any(k.lower() in low for k in keywords if k.strip())


def _matching_sentences(text: str, keywords: list[str]) -> list[str]:
    return [s for s in _split_sentences(text) if _has_kw(s, keywords)]


def _extract_quotes(docs: list[dict[str, Any]], keywords: list[str],
                    limit: int = 3) -> list[EvidenceQuote]:
    quotes: list[EvidenceQuote] = []
    for d in docs:
        for s in _matching_sentences(d.get('evidence_text', d['text']), keywords):
            if len(quotes) >= limit:
                return quotes
            excerpt = s[:500]
            if not _has_kw(excerpt, keywords) or any(q.text == excerpt for q in quotes):
                continue
            quotes.append(EvidenceQuote(text=excerpt, location=d['ref']))
    return quotes


def _extract_edge_quotes(docs: list[dict[str, Any]], kw_a: list[str],
                         kw_b: list[str], limit: int = 2) -> list[EvidenceQuote]:
    """定位双侧共现原句；共现本身不证明方向或因果。"""
    quotes: list[EvidenceQuote] = []
    for d in docs:
        for s in _split_sentences(d.get('evidence_text', d['text'])):
            excerpt = s[:500]
            if (_has_kw(excerpt, kw_a) and _has_kw(excerpt, kw_b)
                    and not any(q.text == excerpt for q in quotes)):
                quotes.append(EvidenceQuote(text=excerpt, location=d['ref']))
                if len(quotes) >= limit:
                    return quotes
    return quotes


# ---------------------------------------------------------------------------
# 事件表 → 节点
# ---------------------------------------------------------------------------

def catalog_path(topic: str) -> Path:
    return CATALOG_DIR / f'{topic}_catalog.json'


def load_catalog(topic: str) -> dict[str, Any]:
    path = catalog_path(topic)
    if not path.exists():
        raise FileNotFoundError(f'no event catalog for {topic!r}: run `python -m crawl_demo.events --topic {topic}`')
    return json.loads(path.read_text(encoding='utf-8'))


def check_topic(topic: str, *artifacts: dict[str, Any] | None) -> None:
    """旧产物可缺 topic；显式标为其他专题的产物不能按相同事件编号混用。"""
    if any(a is not None and a.get('topic', topic) != topic for a in artifacts):
        raise ValueError('分析产物与当前专题不一致')


def select_events(catalog: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    """头部事件（按提到它的文档数降序）。"""
    return sorted(catalog['events'], key=lambda e: -e['doc_count'])[:limit]


def _terms(text: str) -> set[str]:
    low = text.lower()
    cjk = _CJK.sub('', low)
    return {cjk[i:i + 2] for i in range(len(cjk) - 1)} | set(_LATIN.findall(low))


def event_terms(event: dict[str, Any], ignored: frozenset[str] = frozenset()) -> set[str]:
    """事件名和别名里的 2-gram / 英文词，去掉本次专题的泛词。"""
    terms: set[str] = set()
    for text in [event['label'], *event.get('aliases', [])]:
        terms |= _terms(text)
    return terms - ignored


def _hits(sentence_terms: set[str], terms: set[str]) -> int:
    return len(sentence_terms & terms)


def _mentions(sentence_terms: set[str], terms: set[str]) -> bool:
    """至少命中一个区分词。文档已由事件表判定提到该事件，这里只负责定位句子。"""
    return bool(sentence_terms & terms)


def label_terms(event: dict[str, Any], ignored: frozenset[str] = frozenset()) -> set[str]:
    return _terms(event['label']) - ignored


_KIND_RANK = {'news': 0, 'post': 1, 'comment': 2}


def _rank_refs(refs: set[str] | list[str], limit: int) -> list[str]:
    return sorted(refs, key=lambda r: (_KIND_RANK.get(r.split(':', 1)[0], 9), r))[:limit]


def build_nodes(events: list[dict[str, Any]], docs_by_ref: dict[str, dict[str, Any]], *,
                ignored: frozenset[str] = frozenset()) -> list[TransmissionNode]:
    nodes: list[TransmissionNode] = []
    for ev in events:
        terms = event_terms(ev, ignored)
        quotes: list[EvidenceQuote] = []
        for ref in _rank_refs(ev['docs'], PAIR_MAX_DOCS):
            doc = docs_by_ref.get(ref)
            if not doc:
                continue
            for s in _split_sentences(doc.get('evidence_text') or doc['text']):
                if len(quotes) >= 3:
                    break
                excerpt = s[:500]
                if _mentions(_terms(s), terms) and not any(q.text == excerpt for q in quotes):
                    quotes.append(EvidenceQuote(text=excerpt, location=ref))
        nodes.append(TransmissionNode(
            node_id=ev['id'],
            node_type='event',
            label=ev['label'],
            summary=f"{ev['doc_count']} 篇文档提及",
            evidence_quotes=quotes,
            news_refs=[int(r.split(':', 1)[1]) for r in ev['docs'] if r.startswith('news:')][:20],
            post_refs=[r.split(':', 1)[1] for r in ev['docs'] if r.startswith('post:')][:20],
            first_seen_at=ev.get('first_doc_time'),
            last_seen_at=ev.get('last_doc_time'),
            event_date=ev.get('date') or None,
            doc_count=ev['doc_count'],
            aliases=list(ev.get('aliases') or [])[:10],
        ))
    return nodes


# ---------------------------------------------------------------------------
# 候选对 + 佐证
# ---------------------------------------------------------------------------

def _event_day(ev: dict[str, Any]) -> str:
    return (ev.get('date') or (ev.get('first_doc_time') or '')[:10]) or ''


def _days_apart(a: str, b: str) -> int | None:
    try:
        da = datetime.strptime(a[:10], '%Y-%m-%d')
        db = datetime.strptime(b[:10], '%Y-%m-%d')
    except (ValueError, TypeError):
        return None
    return abs((da - db).days)


def _label_sim(a: dict[str, Any], b: dict[str, Any], ignored: frozenset[str] = frozenset()) -> float:
    """只用规范事件名（不用各种说法）算相似度：说法太多会把 Jaccard 稀释掉。"""
    ta, tb = label_terms(a, ignored), label_terms(b, ignored)
    return len(ta & tb) / max(len(ta | tb), 1)


def duplicate_candidates(events: list[dict[str, Any]], *,
                         ignored: frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    """疑似同一事件（事件表没归并干净）：边照建，但打上标记并单独列出，待人工确认。"""
    out: list[dict[str, Any]] = []
    for i, j in combinations(range(len(events)), 2):
        a, b = events[i], events[j]
        sim = _label_sim(a, b, ignored)
        days = _days_apart(_event_day(a), _event_day(b))
        if sim >= DUPLICATE_SIM and days is not None and days <= DUPLICATE_DAYS:
            out.append({'a': a['id'], 'b': b['id'], 'label_a': a['label'], 'label_b': b['label'],
                        'sim': round(sim, 2), 'days_apart': days})
    return out


def candidate_pairs(events: list[dict[str, Any]], docs_by_ref: dict[str, dict[str, Any]],
                    max_docs: int = PAIR_MAX_DOCS, *, ignored: frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    """事件表说「同一篇文档提到两个事件」的对；佐证句逐字取自语料。"""
    doc_sets = [set(e['docs']) for e in events]
    pairs: list[dict[str, Any]] = []
    for i, j in combinations(range(len(events)), 2):
        shared = doc_sets[i] & doc_sets[j]
        if not shared:
            continue
        a, b = events[i], events[j]
        ta, tb = event_terms(a, ignored), event_terms(b, ignored)
        same_candidates: list[tuple[int, str, str]] = []
        best_a: tuple[int, str, str] | None = None
        best_b: tuple[int, str, str] | None = None
        for ref in _rank_refs(shared, max_docs):
            doc = docs_by_ref.get(ref)
            if not doc:
                continue
            for s in _split_sentences(doc.get('evidence_text') or doc['text']):
                st = _terms(s)
                ha, hb = _hits(st, ta), _hits(st, tb)
                if ha and hb:
                    low = s.lower()
                    bonus = 2 * bool(next((t for t in CAUSAL_TRIGGERS if t in low), None)) \
                        + 2 * bool(next((t for t in NEGATION_TRIGGERS if t in low), None))
                    same_candidates.append((ha + hb + bonus, s[:500], ref))
                if ha and (best_a is None or ha > best_a[0]):
                    best_a = (ha, s[:500], ref)
                if hb and (best_b is None or hb > best_b[0]):
                    best_b = (hb, s[:500], ref)
        sim = _label_sim(a, b, ignored)
        days = _days_apart(_event_day(a), _event_day(b))
        pair_is_duplicate = sim >= DUPLICATE_SIM and days is not None and days <= DUPLICATE_DAYS
        quotes: list[EvidenceQuote] = []
        same_sentence = False
        if same_candidates:
            quotes = [EvidenceQuote(text=t, location=r) for _, t, r in same_candidates[:2]]
            same_sentence = True
        elif best_a and best_b and best_a[2] == best_b[2]:
            quotes = [EvidenceQuote(text=best_a[1], location=best_a[2]),
                      EvidenceQuote(text=best_b[1], location=best_b[2])]
        if not quotes:
            continue  # 无佐证不建边
        pairs.append({
            'i': i, 'j': j, 'a': a, 'b': b, 'co_docs': len(shared),
            'quotes': quotes, 'same_sentence': same_sentence, 'shared_refs': _rank_refs(shared, max_docs),
            'day_a': _event_day(a), 'day_b': _event_day(b),
            'days_apart': _days_apart(_event_day(a), _event_day(b)),
            'label_sim': sim,
            'possible_duplicate': pair_is_duplicate,
        })
    return pairs


# ---------------------------------------------------------------------------
# 规则判定
# ---------------------------------------------------------------------------

def _first_pos(low: str, terms: set[str]) -> int | None:
    positions = [low.find(t) for t in terms if t in low]
    return min(positions) if positions else None


def rule_relation(pair: dict[str, Any], *, ignored: frozenset[str] = frozenset()) -> dict[str, Any] | None:
    """规则能判的就判，判不了返回 None 交给 LLM。方向判不出时不给方向。"""
    text = ' '.join(q.text for q in pair['quotes'])
    low = text.lower()
    a, b = pair['a'], pair['b']

    negation = next((t for t in NEGATION_TRIGGERS if t in low), None)
    if negation:
        return {'relation': 'contradicts', 'direction': None, 'trigger': negation,
                'basis': f'否定/反驳词「{negation}」+ 共现句'}

    trigger = next((t for t in CAUSAL_TRIGGERS if t in low), None) if pair['same_sentence'] else None
    if trigger:
        pos_t = low.find(trigger)
        pos_a = _first_pos(low, event_terms(a, ignored))
        pos_b = _first_pos(low, event_terms(b, ignored))
        direction = None
        if None not in (pos_a, pos_b, pos_t):
            if pos_a < pos_t < pos_b:
                direction = 'A->B'
            elif pos_b < pos_t < pos_a:
                direction = 'B->A'
        return {'relation': 'causes', 'direction': direction, 'trigger': trigger,
                'basis': f'因果/回应触发词「{trigger}」+ 共现句'
                         + ('（方向按句中先后）' if direction else '（方向判不出）')}

    sim = _label_sim(a, b, ignored)
    if pair['same_sentence'] and sim >= ADVANCE_SIM and pair['day_a'] and pair['day_b'] \
            and pair['day_a'] != pair['day_b']:
        direction = 'A->B' if pair['day_a'] < pair['day_b'] else 'B->A'
        return {'relation': 'advances', 'direction': direction, 'trigger': None,
                'basis': f'同一主线（label 相似度 {sim:.2f}）+ 时间先后 + 同句共现'}

    if pair['days_apart'] is not None and pair['days_apart'] <= CONCURRENT_DAYS:
        return {'relation': 'concurrent', 'direction': None, 'trigger': None,
                'basis': f'时间接近（相差 {pair["days_apart"]} 天）+ '
                         + ('同句共现' if pair['same_sentence'] else '同文档提及')}
    return None


# ---------------------------------------------------------------------------
# LLM 判定
# ---------------------------------------------------------------------------

_RELATION_CODES: dict[str, str | None] = {v: k for k, v in RELATION_LABELS.items()}
_RELATION_CODES.update({'引发': 'causes', '推进': 'advances', '并发': 'concurrent', '矛盾': 'contradicts'})  # 旧名字仍认
_RELATION_CODES['无关系'] = 'none'


def _pair_lines(batch: list[dict[str, Any]]) -> str:
    lines = []
    for n, p in enumerate(batch):
        lines.append(f"{n}|A：{p['a']['label']}（{p['day_a'] or '日期不详'}，{p['a']['doc_count']} 篇）")
        lines.append(f"   B：{p['b']['label']}（{p['day_b'] or '日期不详'}，{p['b']['doc_count']} 篇）")
        lines.append(f"   共现文档 {p['co_docs']} 篇；证据：")
        for q in p['quotes']:
            lines.append(f"   - 「{q.text}」（{q.location}）")
    return '\n'.join(lines)


def _verify_quote(quote: str, pair: dict[str, Any], docs_by_ref: dict[str, dict[str, Any]]) -> str | None:
    """LLM 挑的佐证句必须能在共现文档里逐字找到，否则不用。"""
    text = re.sub(r'\s+', '', quote or '')
    if len(text) < 8:
        return None
    for ref in pair.get('shared_refs') or []:
        doc = docs_by_ref.get(ref)
        if not doc:
            continue
        body = re.sub(r'\s+', '', doc.get('evidence_text') or doc['text'])
        if text in body:
            return quote.strip()
    return None


async def llm_relations(pairs: list[dict[str, Any]], description: str, *,
                        docs_by_ref: dict[str, dict[str, Any]] | None = None,
                        batch: int = LLM_BATCH, concurrency: int = LLM_CONCURRENCY) -> dict[int, dict[str, Any]]:
    """每对都判：关系类型 + 方向 + 理由 + 佐证句（逐字校验）。返回 {pair 下标: 判定}。"""
    sem = asyncio.Semaphore(concurrency)
    system = RELATION_PROMPT.format(description=description)
    out: dict[int, dict[str, Any]] = {}

    async def run(start: int, chunk: list[dict[str, Any]]) -> None:
        async with sem:
            raw = await _llm(system, _pair_lines(chunk))
        for item in raw.get('relations') or []:
            if not isinstance(item, dict):
                continue
            idx = str(item.get('i', '')).strip()
            if not idx.isdigit() or int(idx) >= len(chunk):
                continue
            raw_rel = str(item.get('relation') or '').strip()
            if raw_rel not in _RELATION_CODES:
                continue
            direction = str(item.get('direction') or '').strip()
            quote = str(item.get('quote') or '')
            verified = _verify_quote(quote, chunk[int(idx)], docs_by_ref or {}) if quote else None
            out[start + int(idx)] = {
                'relation': _RELATION_CODES.get(raw_rel),
                'direction': direction if direction in ('A->B', 'B->A') else None,
                'reason': str(item.get('reason') or '')[:200],
                'quote': verified,
            }

    jobs = [(s, pairs[s:s + batch]) for s in range(0, len(pairs), batch)]
    results = await asyncio.gather(*(run(s, c) for s, c in jobs), return_exceptions=True)
    for (s, _), res in zip(jobs, results):
        if isinstance(res, Exception):
            print(f'[chain] relation batch {s} failed', file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# 合并成边
# ---------------------------------------------------------------------------

def merge_edges(pairs: list[dict[str, Any]], rules: list[dict[str, Any] | None],
                llm: dict[int, dict[str, Any]], *, concurrent_cap: int,
                require_llm: bool = False) -> list[TransmissionEdge]:
    """规则 + LLM -> 边。并发边按共现文档数排序，每个节点最多留 `concurrent_cap` 条。"""
    candidates: list[dict[str, Any]] = []
    for n, (pair, rule) in enumerate(zip(pairs, rules)):
        judge = llm.get(n)
        if require_llm and not judge:
            continue
        if judge and judge['relation'] == 'none':
            continue
        r_rel = rule['relation'] if rule else None
        l_rel = judge['relation'] if judge else None
        relation = l_rel or r_rel
        if relation is None:
            continue
        rule_positive = bool(rule) and r_rel != 'concurrent'  # 规则的「并发」只是没信号时的兜底
        direction = None
        if relation in ('causes', 'advances'):
            direction = (judge or rule or {}).get('direction')
        conflict = bool(rule_positive and judge and (r_rel != l_rel
                                                      or (rule.get('direction') or None) != (judge.get('direction') or None)))
        if conflict:
            confidence = 'low'
        elif rule_positive and judge:
            confidence = 'high' if rule.get('trigger') else 'medium'
        else:
            confidence = 'medium'
        basis_parts = []
        if rule:
            basis_parts.append(f'规则：{rule["basis"]}')
        if judge:
            basis_parts.append(f'LLM：{judge["reason"]}' if judge.get('reason') else f'LLM：{RELATION_LABELS[relation]}')
        if conflict:
            basis_parts.append(f'分歧：规则={RELATION_LABELS.get(r_rel, r_rel)} / LLM={RELATION_LABELS.get(l_rel, l_rel)}')
        quotes = list(pair['quotes'])
        if judge and judge.get('quote'):
            picked = judge['quote']
            quotes = [EvidenceQuote(text=picked, location=quotes[0].location)] + \
                     [q for q in quotes if q.text != picked][:1]
        candidates.append({
            'pair': pair, 'relation': relation, 'direction': direction, 'conflict': conflict,
            'confidence': confidence, 'basis': '；'.join(basis_parts)[:300],
            'rule_relation': r_rel, 'llm_relation': l_rel, 'quotes': quotes,
        })

    # 并发边限流：按共现文档数降序，每个节点最多 concurrent_cap 条
    kept: list[dict[str, Any]] = []
    used: Counter[str] = Counter()
    for c in sorted(candidates, key=lambda c: (c['relation'] != 'concurrent', -c['pair']['co_docs'])):
        if c['relation'] == 'concurrent':
            a_id, b_id = c['pair']['a']['id'], c['pair']['b']['id']
            if used[a_id] >= concurrent_cap or used[b_id] >= concurrent_cap:
                continue
            used[a_id] += 1
            used[b_id] += 1
        kept.append(c)

    edges: list[TransmissionEdge] = []
    for n, c in enumerate(sorted(kept, key=lambda c: -c['pair']['co_docs']), 1):
        pair = c['pair']
        a_id, b_id = pair['a']['id'], pair['b']['id']
        directed = c['relation'] in ('causes', 'advances') and c['direction'] is not None
        if directed and c['direction'] == 'B->A':
            a_id, b_id = b_id, a_id
        elif not directed and (pair['day_b'], pair['b']['id']) < (pair['day_a'], pair['a']['id']):
            a_id, b_id = b_id, a_id
        edges.append(TransmissionEdge(
            edge_id=f'e{n}',
            relation=c['relation'],
            from_node=a_id,
            to_node=b_id,
            directed=directed,
            basis=c['basis'],
            evidence_quotes=c['quotes'],
            confidence=c['confidence'],
            rule_relation=c['rule_relation'],
            llm_relation=c['llm_relation'],
            conflict=c['conflict'],
            co_docs=pair['co_docs'],
            possible_duplicate=pair.get('possible_duplicate', False),
            raw_refs=[q.location for q in c['quotes']],
        ))
    return edges


# ---------------------------------------------------------------------------
# 组装
# ---------------------------------------------------------------------------

def _dump_pairs(topic: str, pairs: list[dict[str, Any]], rules: list[dict[str, Any] | None],
                llm: dict[int, dict[str, Any]]) -> None:
    """候选对 + 规则判定 + LLM 判定落盘：改合并策略时不用重跑 LLM。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [{'a': p['a']['id'], 'label_a': p['a']['label'], 'b': p['b']['id'], 'label_b': p['b']['label'],
             'co_docs': p['co_docs'], 'same_sentence': p['same_sentence'], 'days_apart': p['days_apart'],
             'quotes': [{'text': q.text, 'location': q.location} for q in p['quotes']],
             'shared_refs': p.get('shared_refs', []),
             'rule': rules[n], 'llm': llm.get(n)} for n, p in enumerate(pairs)]
    (OUT_DIR / f'{topic}_pairs.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')


def _timeline(nodes: list[TransmissionNode], edges: list[TransmissionEdge]) -> list[TimelineBucket]:
    day_of = {n.node_id: (n.event_date or (n.first_seen_at or '')[:10]) for n in nodes}
    buckets: dict[str, dict[str, list[str]]] = defaultdict(lambda: {'events': [], 'edges': []})
    for n in nodes:
        day = day_of[n.node_id]
        if day:
            buckets[day]['events'].append(n.node_id)
    for e in edges:
        day = day_of.get(e.to_node) or day_of.get(e.from_node) or ''
        if day:
            buckets[day]['edges'].append(e.edge_id)
    return [TimelineBucket(time=day, events=sorted(v['events']), edges=sorted(v['edges']))
            for day, v in sorted(buckets.items())]


async def build_chain(store: CorpusStore, topic: str, *, limit: int = 136, concurrent_cap: int = 6,
                      use_llm: bool = True, catalog: dict[str, Any] | None = None,
                      description: str | None = None, start: str | None = None,
                      end: str | None = None, dump_pairs: bool = True,
                      generic_terms: Iterable[str] | None = None) -> TransmissionChain:
    """事件表前 `limit` 个事件当节点，规则 + LLM 判关系。"""
    if catalog is None:
        catalog = load_catalog(topic)
    check_topic(topic, catalog)
    if generic_terms is None:
        generic_terms = GENERIC_TERMS if topic in LEGACY_TOPICS else ()
    if isinstance(generic_terms, str):
        generic_terms = [generic_terms]
    ignored = frozenset(token for word in generic_terms for token in _terms(word))
    events = select_events(catalog, limit)
    docs_by_ref = {d['ref']: d for d in _load_docs(store, topic, start=start, end=end)}
    nodes = build_nodes(events, docs_by_ref, ignored=ignored)
    pairs = candidate_pairs(events, docs_by_ref, ignored=ignored)
    rules = [rule_relation(p, ignored=ignored) for p in pairs]
    llm: dict[int, dict[str, Any]] = {}
    if use_llm and pairs:
        from crawl_demo.ingest import PRESETS
        desc = description or next((p.get('description') for p in PRESETS.values() if p['topic'] == topic), topic)
        try:
            llm = await llm_relations(pairs, desc, docs_by_ref=docs_by_ref)
        except Exception:
            raise RuntimeError('LLM 关系判定失败') from None
        if not llm:
            raise RuntimeError('LLM 关系判定全部失败：不产出只有规则的边')
    edges = merge_edges(pairs, rules, llm, concurrent_cap=concurrent_cap, require_llm=use_llm)
    if dump_pairs:
        _dump_pairs(topic, pairs, rules, llm)
    return TransmissionChain(
        topic=topic,
        nodes=nodes,
        edges=edges,
        timeline=_timeline(nodes, edges),
        coverage=ChainCoverage(
            node_count=len(nodes),
            edge_count=len(edges),
            relation_counts=dict(Counter(e.relation for e in edges)),
            conflict_count=sum(e.conflict for e in edges),
        ),
        duplicate_candidates=duplicate_candidates(events, ignored=ignored),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='从事件表构建事件关系图（规则 + LLM）')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    parser.add_argument('--limit', type=int, default=136, help='取事件表前 N 个事件当节点')
    parser.add_argument('--concurrent-cap', type=int, default=6, help='每个节点最多保留几条并发边')
    parser.add_argument('--skip-llm', action='store_true', help='只用规则判定（调试用）')
    parser.add_argument('--start', help='UTC 起点（含），默认取专题 preset')
    parser.add_argument('--end', help='UTC 终点（不含），默认取专题 preset')
    parser.add_argument('--out', type=Path, help='输出 JSON 路径，默认 outputs/chain/<topic>.json')
    args = parser.parse_args()

    async def run() -> None:
        load_dotenv()
        with CorpusStore(args.db) as store:
            chain = await build_chain(store, args.topic, limit=args.limit, concurrent_cap=args.concurrent_cap,
                                      use_llm=not args.skip_llm, start=args.start, end=args.end)
        out = args.out or (OUT_DIR / f'{args.topic}.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(chain.model_dump(mode='json'), ensure_ascii=False, indent=1), encoding='utf-8')
        print(json.dumps({'nodes': chain.coverage.node_count, 'edges': chain.coverage.edge_count,
                          'relations': chain.coverage.relation_counts,
                          'conflicts': chain.coverage.conflict_count, 'out': str(out)},
                         ensure_ascii=False, indent=1))

    asyncio.run(run())


if __name__ == '__main__':
    main()
