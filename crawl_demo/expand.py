"""Fully automatic multi-round query expansion (design doc §9.2).

Input is only a one-sentence topic description and a UTC window.

round 1: the LLM writes the first queries (Chinese -> ThePaper + Weibo, English -> Guardian +
         Google News + Bluesky) and the quality-filter term list (`outputs/profiles/<topic>.json`,
         read by `quality.load_profile`).
each round: collect -> quality score -> the LLM reads this round's new relevant docs and lists
         events not seen before -> merge -> the LLM labels each event with whether it is related to
         the ORIGINAL topic (a label, not a filter) -> every event contributes queries for the next
         round. Hop depth is recorded but not gated: v1 explores freely and does not defend against
         topic drift.
stop:    a round's new relevant docs < `MIN_GAIN` of all relevant docs before it, or no event
         passes the gates, or no unused query is left (`MAX_ROUNDS` is only a safety cap).

"relevant doc" = news article or social post, rules label `keep` (non-garbage, rel >= 0.3).
Every query is logged with the event it came from, its hop, the LLM's reason and its yield
(`outputs/logs/expand_<topic>.jsonl`); state is saved after each phase so a run can resume.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo import quality
from crawl_demo.chain import _llm_json
from crawl_demo.events import _chunks, _doc_line
from crawl_demo.ingest import ingest_topic
from crawl_demo.storage import CorpusStore

MAX_HOP = None               # 跳数只做标注，不做闸门（第一版放开探索，不防漂移）
MIN_GAIN = 0.05
MAX_ROUNDS = 8
MAX_QUERIES_PER_LANG = 8
DISCOVER_DOCS = 600
DISCOVER_CONCURRENCY = int(os.getenv('EXPAND_DISCOVER_CONCURRENCY', '2'))
GATE_BATCH = 30
LLM_TRIES = int(os.getenv('EXPAND_LLM_TRIES', '6'))
EVENT_WINDOW_DAYS = (3, 14)
STATE_DIR = Path('outputs/expand')
LOG_DIR = Path('outputs/logs')
PLAN_TIMEOUT = float(os.getenv('EXPAND_PLAN_TIMEOUT', '180'))

PLAN_PROMPT = (
    '你是新闻舆情采集规划员。给定专题描述和时间窗，输出两样东西。\n'
    '1. queries：第一轮搜索词。lang=zh 的给澎湃新闻和微博，lang=en 的给 Guardian、Google News、Bluesky，'
    '各 5～8 个。搜索是关键词匹配（要求词全部出现），不是语义搜索：每个搜索词 2～4 个关键词，'
    '要覆盖专题的各个侧面（人物、事件本身、后续进展），又不能宽到召回大量无关内容（不要单独用「芯片」「AI」这类泛词）。'
    '每个词附 reason（覆盖哪个侧面）。\n'
    '2. profile：规则打分用的词表，判断一段文字是否与专题相关。\n'
    '   anchors：专题核心人物/机构的各种叫法（中文、英文、繁体、昵称、股票代码）；\n'
    '   events：专题内事件和动作的关键词（中英文都要；英文词末尾加 * 表示前缀匹配，如 investigat*）；\n'
    '   subtopics：本身就足以说明属于本专题的短语（即使不出现核心人物/机构，如「对华芯片出口管制」）。\n'
    '只输出 JSON：{"queries":[{"q":"...","lang":"zh","reason":"..."}],'
    '"profile":{"anchors":[],"events":[],"subtopics":[]}}'
)

DISCOVER_PROMPT = (
    '你是专题事件发现器。专题：{description}\n'
    '已知事件（id|层级|名称）：\n{known}\n'
    '下面每行是本轮新采到的一篇文档：[编号|日期|类型] 文本。请找出文档里出现、但**不在已知事件中**的'
    '**具体事件**（有明确主体和动作、发生在某个时间点，例如某人表态、某机构启动调查、某项政策出台、某次听证），'
    '不要观点、情绪、泛泛的话题。\n'
    '每个事件给：label（中文，主体+动作，不超过 25 字）、date（YYYY-MM-DD，推断不出留空）、'
    'parent（直接引出它的已知事件 id；如果它直接属于专题本身，填 "T"）、docs（支撑文档编号，最多 5 个）、'
    'queries（为找到更多该事件报道的搜索词，zh 中文 1～2 个、en 英文 1～2 个，每个 2～4 个关键词，关键词全部出现才匹配）、'
    'reason（为什么它是新事件、为什么搜这些词）。没有新事件就返回空列表。\n'
    '只输出 JSON：{{"events":[{{"label":"...","date":"...","parent":"T","docs":[1],'
    '"queries":{{"zh":["..."],"en":["..."]}},"reason":"..."}}]}}'
)

MERGE_PROMPT = (
    '你是事件归并器。专题：{description}\n'
    '已知事件（id|名称）：\n{known}\n'
    '下面每行是一个候选新事件：编号|日期|名称。请把指同一件真实发生的事的候选归为一组；'
    '如果某组和某个已知事件是同一件事，填 duplicate_of=该已知事件 id，否则填 null。'
    '每个编号必须且只能出现在一个组里。\n'
    '只输出 JSON：{{"groups":[{{"members":[0,2],"label":"...","duplicate_of":null}}]}}'
)

GATE_PROMPT = (
    '原专题：{description}\n'
    '请逐个判断下面的候选事件是否与**原专题直接相关**：它本身是原专题故事线的一部分，或是原专题中事件的'
    '直接原因或直接后果，一般读者会认为报道它就是在报道这个专题。'
    '只是同一行业、同一人物或同一公司的其他动态，或者要经过别的事件才能联系上原专题的，判为不相关。'
    '只依据原专题判断，不要因为它和别的候选事件相关就判相关。\n'
    '先写理由再下结论，结论只能是 true 或 false。\n'
    '只输出 JSON：{{"judgements":[{{"i":0,"reason":"...","related":false}}]}}'
)


def as_bool(value: Any) -> bool:
    """Strict verdict parsing: `bool("false")` is True, so strings must be read explicitly."""
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().lower() in {'true', 'yes', '是', '相关'}


def norm_query(q: str) -> str:
    return re.sub(r'\s+', ' ', q.strip().lower())


async def _llm(system: str, user: str, tries: int = LLM_TRIES, timeout: float = 90) -> dict[str, Any]:
    """Retry with exponential backoff: the oneapi gateway intermittently times out on long inputs."""
    delay = 5.0
    for attempt in range(tries):
        try:
            return await _llm_json(system, user, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - retry transient LLM/JSON errors
            if attempt == tries - 1:
                raise
            print(f'[expand] LLM retry {attempt + 1}/{tries - 1}: {type(exc).__name__}: {exc}', file=sys.stderr)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise AssertionError


def clean_profile(raw: dict[str, Any]) -> dict[str, list[str]]:
    profile = {}
    for key in ('anchors', 'events', 'subtopics'):
        terms = [str(t).strip() for t in raw.get(key) or [] if str(t).strip()]
        profile[key] = list(dict.fromkeys(t for t in terms if len(t.rstrip('*')) >= 2))
    if not profile['anchors'] or not profile['events']:
        raise ValueError(f'LLM profile lacks anchors/events: {raw}')
    return profile


def select_queries(candidates: list[dict[str, Any]], used: set[str], cap: int = MAX_QUERIES_PER_LANG) -> list[dict[str, Any]]:
    """Unused queries in order, at most `cap` per language."""
    out, per_lang, seen = [], defaultdict(int), set(used)
    for c in candidates:
        key = norm_query(c['q'])
        if not key or key in seen or c['lang'] not in ('zh', 'en') or per_lang[c['lang']] >= cap:
            continue
        seen.add(key)
        per_lang[c['lang']] += 1
        out.append(c)
    return out


def order_for_queries(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Under-covered first: events our queries already find in many docs gain little from more
    queries, while those mentioned by only a few docs are where the queries are weak. Events
    seen in a single doc go last (often extraction noise)."""
    return sorted(events, key=lambda e: (len(e['docs']) < 2, len(e['docs'])))


def round_robin(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Query candidates taking each event's k-th query before anyone's (k+1)-th, per language."""
    out = []
    depth = max((len(e['queries'][lang]) for e in events for lang in ('zh', 'en')), default=0)
    for k in range(depth):
        for e in events:
            for lang in ('zh', 'en'):
                if k < len(e['queries'][lang]):
                    out.append({'q': e['queries'][lang][k], 'lang': lang, 'event': e['id'], 'event_label': e['label'],
                                'hop': e['hop'], 'date': e['date'], 'reason': e['reason']})
    return out


def query_window(date: str, start: str, end: str) -> tuple[str, str]:
    """[date - 3d, date + 14d) clipped to the topic window; the whole window if the date is unknown."""
    try:
        day = datetime.strptime(date[:10], '%Y-%m-%d').replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return start, end
    lo = max(day - timedelta(days=EVENT_WINDOW_DAYS[0]), datetime.fromisoformat(start.replace('Z', '+00:00')))
    hi = min(day + timedelta(days=EVENT_WINDOW_DAYS[1]), datetime.fromisoformat(end.replace('Z', '+00:00')))
    if lo >= hi:
        return start, end
    fmt = '%Y-%m-%dT%H:%M:%SZ'
    return lo.strftime(fmt), hi.strftime(fmt)


def hop_of(parent: str, events: dict[str, dict[str, Any]]) -> int | None:
    if parent in ('T', '', None):
        return 1
    if parent in events:
        return events[parent]['hop'] + 1
    return None


def round_gain(new_relevant: int, before: int) -> float | None:
    return None if before == 0 else new_relevant / before


class Expander:
    def __init__(self, store: CorpusStore, topic: str, description: str, start: str, end: str) -> None:
        self.store, self.topic, self.description, self.start, self.end = store, topic, description, start, end
        self.dir = STATE_DIR / topic
        self.state_path = self.dir / 'state.json'
        self.log_path = LOG_DIR / f'expand_{topic}.jsonl'
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding='utf-8'))
        else:
            self.state = {'topic': topic, 'description': description, 'start': start, 'end': end,
                          'round': 1, 'phase': 'plan', 'events': {}, 'used_queries': [], 'pending': [],
                          'rounds': [], 'stop': None}

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding='utf-8')

    def log(self, record: dict[str, Any]) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps({'ts': time.strftime('%Y-%m-%dT%H:%M:%S'), 'topic': self.topic, **record},
                                ensure_ascii=False) + '\n')

    async def plan(self) -> None:
        raw = await _llm(PLAN_PROMPT, f'专题：{self.description}\n时间窗：{self.start} 至 {self.end}')
        profile = clean_profile(raw.get('profile') or {})
        quality.PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        (quality.PROFILE_DIR / f'{self.topic}.json').write_text(
            json.dumps(profile, ensure_ascii=False, indent=1), encoding='utf-8')
        candidates = [{'q': str(q.get('q') or ''), 'lang': q.get('lang'), 'reason': q.get('reason') or '',
                       'event': 'T', 'hop': 0} for q in raw.get('queries') or []]
        self.state['pending'] = select_queries(candidates, set())
        self.log({'phase': 'plan', 'profile_sizes': {k: len(v) for k, v in profile.items()},
                  'queries': self.state['pending']})
        self.state['phase'] = 'collect'

    async def collect(self) -> None:
        r = self.state['round']
        pending = self.state['pending']
        groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        for q in pending:
            groups[(q['lang'], *query_window(q.get('date', ''), self.start, self.end))].append(q['q'])
        sources = {'zh': (['thepaper'], 'weibo'), 'en': (['guardian', 'google_news'], 'bluesky')}
        for (lang, lo, hi), queries in sorted(groups.items()):
            t0 = time.monotonic()
            summary = await ingest_topic(
                self.store, topic=self.topic, queries=queries, start=lo, end=hi, sources=sources[lang][0],
                max_articles_per_query=1000, max_comment_articles=25, max_replies_per_article=80,
                round_no=r, social_platform=sources[lang][1], max_social_posts=100000,
            )
            self.log({'phase': 'collect', 'round': r, 'lang': lang, 'window': [lo, hi], 'queries': queries,
                      'elapsed_s': round(time.monotonic() - t0), 'summary': summary})
            print(f'[expand] round {r} {lang} [{lo[:10]}, {hi[:10]}): {len(queries)} queries, '
                  f'news +{summary["news_inserted"]}, social +{summary["social_inserted"]}, '
                  f'errors {len(summary["errors"])}', flush=True)
        self.state['used_queries'] += [norm_query(q['q']) for q in pending]
        self.state['phase'] = 'score'

    def score(self) -> dict[str, Any]:
        rows = quality.score_topic(self.store, self.topic, getattr(self, 'profile', None))
        self.store.upsert_quality_scores(self.topic, quality.SCORER_VERSION, rows)
        r = self.state['round']
        keep = {(row['target_table'], row['target_id']) for row in rows if row['label'] == 'keep'}
        per_query: dict[str, dict[str, int]] = defaultdict(lambda: {'new': 0, 'new_relevant': 0})
        relevant_before = relevant_now = 0
        for table in ('news_articles', 'social_posts'):
            for row in self.store.conn.execute(
                f'SELECT id, round_no, matched_query FROM {table} WHERE topic = ?', (self.topic,)):
                rel = (table, row['id']) in keep
                if row['round_no'] < r:
                    relevant_before += rel
                elif row['round_no'] == r:
                    relevant_now += rel
                    stats = per_query[norm_query(row['matched_query'])]
                    stats['new'] += 1
                    stats['new_relevant'] += rel
        gain = round_gain(relevant_now, relevant_before)
        for q in self.state['pending']:
            stats = per_query.get(norm_query(q['q']), {'new': 0, 'new_relevant': 0})
            self.log({'phase': 'query_yield', 'round': r, **q, **stats})
        summary = {'round': r, 'queries': len(self.state['pending']), 'relevant_before': relevant_before,
                   'new_relevant': relevant_now, 'gain': None if gain is None else round(gain, 4)}
        self.state['rounds'].append(summary)
        self.log({'phase': 'round', **summary})
        print(f'[expand] round {r}: new relevant {relevant_now}, before {relevant_before}, gain {summary["gain"]}',
              flush=True)
        if gain is not None and gain < MIN_GAIN:
            self.state['stop'] = f'gain {gain:.3f} < {MIN_GAIN}'
        self.state['phase'] = 'discover'
        return summary

    def _round_docs(self) -> list[dict[str, Any]]:
        """This round's new relevant docs, spread over days (round-robin), most relevant first."""
        r = self.state['round']
        scores = {(row['target_table'], row['target_id']): row['rel_score'] for row in self.store.conn.execute(
            "SELECT target_table, target_id, rel_score FROM quality_scores WHERE topic = ? AND scorer_version = ? "
            "AND label = 'keep'", (self.topic, quality.SCORER_VERSION))}
        by_day: dict[str, list[tuple[float, int, dict[str, Any]]]] = defaultdict(list)
        for n in self.store.conn.execute(
            'SELECT id, title, content, content_scope, published_at FROM news_articles WHERE topic = ? AND round_no = ?',
            (self.topic, r)):
            rel = scores.get(('news_articles', n['id']))
            if rel is None:
                continue
            body = (n['content'] or '') if n['content_scope'] == 'full_text' else ''
            doc = {'kind': 'news', 'title': n['title'] or '', 'evidence_text': body, 'time': n['published_at'],
                   'ref': f"news:{n['id']}"}
            by_day[(n['published_at'] or '')[:10]].append((rel, 0, doc))
        for p in self.store.conn.execute(
            'SELECT id, post_id, text, full_text, embed_text, post_time, reply_count, repost_count, quote_count '
            'FROM social_posts WHERE topic = ? AND round_no = ?', (self.topic, r)):
            rel = scores.get(('social_posts', p['id']))
            if rel is None:
                continue
            text = (p['full_text'] or p['text'] or '') + ('\n' + p['embed_text'] if p['embed_text'] else '')
            heat = (p['reply_count'] or 0) + (p['repost_count'] or 0) + (p['quote_count'] or 0)
            doc = {'kind': 'post', 'text': text, 'time': p['post_time'], 'ref': f"post:{p['post_id']}"}
            by_day[(p['post_time'] or '')[:10]].append((rel, heat, doc))
        queues = [sorted(v, key=lambda x: (-x[0], -x[1])) for _, v in sorted(by_day.items())]
        picked: list[dict[str, Any]] = []
        depth = 0
        while len(picked) < DISCOVER_DOCS and any(depth < len(q) for q in queues):
            for q in queues:
                if depth < len(q) and len(picked) < DISCOVER_DOCS:
                    picked.append(q[depth][2])
            depth += 1
        return sorted(picked, key=lambda d: d['time'] or '')

    def _known_lines(self, with_hop: bool) -> str:
        events = self.state['events']
        if not events:
            return '（无）'
        return '\n'.join(f"{eid}|{e['hop']}|{e['label']}" if with_hop else f"{eid}|{e['label']}"
                         for eid, e in events.items())

    async def discover(self) -> list[dict[str, Any]]:
        docs = self._round_docs()
        chunks = _chunks(docs)
        system = DISCOVER_PROMPT.format(description=self.description, known=self._known_lines(True))
        sem = asyncio.Semaphore(max(1, DISCOVER_CONCURRENCY))

        async def _one(chunk: list[dict[str, Any]]) -> dict[str, Any]:
            async with sem:
                return await _llm(system, '\n'.join(_doc_line(i, d) for i, d in enumerate(chunk)), timeout=360)

        results = await asyncio.gather(*(_one(c) for c in chunks), return_exceptions=True)
        failed = sum(isinstance(res, Exception) for res in results)
        if chunks and failed * 2 > len(chunks):
            raise RuntimeError(f'discover: {failed}/{len(chunks)} LLM calls failed ({results[0]!r}); rerun to resume')
        candidates = []
        for chunk, res in zip(chunks, results):
            if isinstance(res, Exception):
                self.log({'phase': 'discover_error', 'round': self.state['round'], 'error': repr(res)[:300]})
                continue
            for ev in res.get('events') or []:
                label = str(ev.get('label') or '').strip()
                if not label:
                    continue
                refs = [chunk[i]['ref'] for i in ev.get('docs') or [] if isinstance(i, int) and 0 <= i < len(chunk)]
                snippet = next((_doc_line(0, chunk[i]).split('] ', 1)[-1][:200]
                                for i in ev.get('docs') or [] if isinstance(i, int) and 0 <= i < len(chunk)), '')
                queries = ev.get('queries') or {}
                candidates.append({'label': label, 'date': str(ev.get('date') or '')[:10],
                                   'parent': str(ev.get('parent') or 'T'), 'docs': refs, 'snippet': snippet,
                                   'queries': {lang: [str(q) for q in queries.get(lang) or []][:2] for lang in ('zh', 'en')},
                                   'reason': str(ev.get('reason') or '')})
        self.log({'phase': 'discover', 'round': self.state['round'], 'docs_read': len(docs), 'chunks': len(chunks),
                  'candidates': len(candidates)})
        self.state['candidates'] = candidates  # survive a crash in merge/gate without re-reading 600 docs
        self.save()
        return candidates

    async def merge(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        system = MERGE_PROMPT.format(description=self.description, known=self._known_lines(False))
        try:
            raw = await _llm(system, '\n'.join(f"{i}|{c['date']}|{c['label']}" for i, c in enumerate(candidates)))
        except Exception as exc:  # noqa: BLE001 - never lose a round's candidates to a flaky gateway
            self.log({'phase': 'merge_fallback', 'round': self.state['round'],
                      'candidates': len(candidates), 'error': repr(exc)[:300]})
            raw = {}
        merged, seen = [], set()
        for g in raw.get('groups') or []:
            members = [i for i in g.get('members') or [] if isinstance(i, int) and 0 <= i < len(candidates)
                       and i not in seen]
            if not members:
                continue
            seen.update(members)
            dup = g.get('duplicate_of')
            group = [candidates[i] for i in members]
            if dup and str(dup) in self.state['events']:
                self.state['events'][str(dup)]['doc_count'] += sum(len(c['docs']) for c in group)
                continue
            hops = [h for h in (hop_of(c['parent'], self.state['events']) for c in group) if h is not None]
            merged.append({
                'label': str(g.get('label') or group[0]['label']), 'date': group[0]['date'],
                'parent': min(group, key=lambda c: hop_of(c['parent'], self.state['events']) or 99)['parent'],
                'hop': min(hops) if hops else None, 'docs': sorted({d for c in group for d in c['docs']}),
                'snippet': group[0]['snippet'], 'reason': group[0]['reason'],
                'queries': {lang: list(dict.fromkeys(q for c in group for q in c['queries'][lang])) for lang in ('zh', 'en')},
            })
        for i, c in enumerate(candidates):  # members the LLM left out stay as their own event
            if i not in seen:
                merged.append({**c, 'hop': hop_of(c['parent'], self.state['events'])})
        return merged

    async def gate(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not events:
            return []
        system = GATE_PROMPT.format(description=self.description)
        verdict: dict[int, dict[str, Any]] = {}
        for start in range(0, len(events), GATE_BATCH):
            batch = events[start:start + GATE_BATCH]
            lines = [f"{i}|{e['date']}|{e['label']}|例：{e['snippet']}" for i, e in enumerate(batch)]
            raw = await _llm(system, '\n'.join(lines))
            for j in raw.get('judgements') or []:
                if isinstance(j, dict) and str(j.get('i', '')).strip().isdigit() and int(j['i']) < len(batch):
                    verdict[start + int(j['i'])] = j
        passed = []
        for i, e in enumerate(events):
            j = verdict.get(i, {})
            related = as_bool(j.get('related'))
            e.update({'related': related, 'gate_reason': str(j.get('reason') or 'no judgement')})
            self.log({'phase': 'gate', 'round': self.state['round'], 'label': e['label'], 'date': e['date'],
                      'parent': e['parent'], 'hop': e['hop'], 'related': related,
                      'related_raw': j.get('related'),
                      'gate_reason': e['gate_reason'], 'support_docs': len(e['docs'])})
            passed.append(e)   # 第一版不拦：相关性只标注，跳数只记录
        return passed

    def register(self, passed: list[dict[str, Any]]) -> None:
        events = self.state['events']
        for e in order_for_queries(passed):
            e['id'] = f'R{self.state["round"]}E{len(events) + 1:03d}'
            events[e['id']] = {'label': e['label'], 'date': e['date'], 'parent': e['parent'], 'hop': e['hop'],
                               'round': self.state['round'], 'doc_count': len(e['docs']), 'reason': e['reason'],
                               'gate_reason': e['gate_reason'], 'queries': e['queries']}
        self.state['pending'] = select_queries(round_robin(order_for_queries(passed)), set(self.state['used_queries']))

    async def run(self) -> dict[str, Any]:
        while not self.state['stop']:
            phase = self.state['phase']
            if phase == 'plan':
                await self.plan()
            elif phase == 'collect':
                await self.collect()
            elif phase == 'score':
                self.score()
            elif phase == 'discover':
                if self.state['stop']:
                    break
                if self.state.get('candidates'):
                    print(f'[expand] resuming with {len(self.state["candidates"])} cached candidates', flush=True)
                    candidates = self.state['candidates']
                else:
                    candidates = await self.discover()
                merged = await self.merge(candidates)
                passed = await self.gate(merged)
                self.register(passed)
                self.state.pop('candidates', None)
                self.log({'phase': 'next', 'round': self.state['round'], 'candidates': len(candidates),
                          'merged': len(merged), 'passed': len(passed), 'next_queries': self.state['pending']})
                print(f'[expand] round {self.state["round"]}: candidates {len(candidates)}, merged {len(merged)}, '
                      f'passed {len(passed)}, next queries {len(self.state["pending"])}', flush=True)
                if not merged:
                    self.state['stop'] = 'no new event found'
                elif not self.state['pending']:
                    self.state['stop'] = 'no unused query left'
                elif self.state['round'] >= MAX_ROUNDS:
                    self.state['stop'] = f'safety cap {MAX_ROUNDS} rounds'
                else:
                    self.state['round'] += 1
                    self.state['phase'] = 'collect'
            self.save()
        self.log({'phase': 'stop', 'round': self.state['round'], 'reason': self.state['stop']})
        self.save()
        return {'stop': self.state['stop'], 'rounds': self.state['rounds'], 'events': len(self.state['events'])}


async def _main(args: argparse.Namespace) -> None:
    load_dotenv()
    with CorpusStore(args.db) as store:
        result = await Expander(store, args.topic, args.description, args.start, args.end).run()
    print(json.dumps(result, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description='搜索词全自动多轮扩展（专题描述 → 多轮采集 → 停止）')
    parser.add_argument('--topic', required=True)
    parser.add_argument('--description', required=True)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--db', default='data/corpus.db')
    asyncio.run(_main(parser.parse_args()))


if __name__ == '__main__':
    main()
