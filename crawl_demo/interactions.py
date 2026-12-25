"""Interaction collection with a quantity/quality trade-off (design doc §9.4).

Which posts (only non-garbage posts of the latest quality scorer, platform-reported
replies + quotes > 0):
  A. daily floor: per platform and UTC day, the `--daily-k` posts with most replies + quotes;
  B. global top-up: the rest ranked by rel_score x (replies + quotes), fetched in batches of
     `--batch` posts; stop when a batch adds fewer than `--min-gain` x (valid comments so far).
  C. per-event top-up: `collect_for_posts` takes an explicit post list (used after the chain
     exists, for events with too few commented posts).

How much per post (adaptive paging): keep paging while the page is still worth it; stop when
  - fewer than `PAGE_MIN_VALID` of the page are new non-garbage comments, or
  - from page 3 on, fewer than `PAGE_MIN_NEW_TOKENS` of the page's word pairs are new to this
    thread (lexical saturation, cf. N-Cor), or
  - the API has no more pages (Bluesky returns at most 200 top-level replies per thread;
    Weibo hot comments end after ~15 pages).

A post is done once a `collect_interactions_v2` run is logged for it, so reruns resume.
Per-post details (pages, stop reason, counts) go to `outputs/logs/interactions_v2.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo import social_mcp
from crawl_demo.benchmark_io import BudgetSpent
from crawl_demo.quality import SCORER_VERSION, clean_text, dedup_key, info_score
from crawl_demo.storage import CorpusStore, TimeWindow

TOOL = 'collect_interactions_v2'
PAGE_MIN_VALID = 0.2
PAGE_MIN_NEW_TOKENS = 0.6
MAX_PAGES = 50
WEIBO_DELAY = 1.0
LOG_PATH = Path('outputs/logs/interactions_v2.jsonl')


def _tokens(text: str) -> set[str]:
    clean = clean_text(text).lower()
    cjk = re.findall(r'[\u4e00-\u9fff]', clean)
    return {a + b for a, b in zip(cjk, cjk[1:])} | set(re.findall(r'[a-z]{3,}', clean))


class Tracker:
    """Counts valid (non-garbage, not seen before) comments across the whole run.

    `known` holds the interaction ids stored before this run. Those are left out of a page's
    validity check: a first page fetched by an earlier crawl says nothing about whether the
    later pages are worth fetching.
    """

    def __init__(self, store: CorpusStore, topic: str, platform: str, window: TimeWindow | None = None) -> None:
        self.window = window
        self.seen: set[str] = set()
        self.known: set[tuple[str, str]] = set()
        for r in store.conn.execute(
            'SELECT interaction_type, interaction_id, text, post_time FROM interactions WHERE topic = ? AND platform = ?',
            (topic, platform),
        ):
            if window and not window.timestamp(r['post_time']):
                continue
            self.known.add((r['interaction_type'], r['interaction_id']))
            if r['interaction_type'] in ('reply', 'quote') and info_score(r['text'])[0] > 0:
                self.seen.add(dedup_key(r['text']) or r['text'])

    def eligible(self, items: list[dict]) -> list[dict]:
        if not self.window:
            return items
        return [{**item, 'post_time': stamp} for item in items
                if (stamp := self.window.timestamp(item.get('post_time')))]

    def fresh(self, kind: str, items: list[dict], id_key: str) -> int:
        """How many items on a page were not stored before this run."""
        return sum(1 for it in items if (kind, str(it.get(id_key) or '')) not in self.known)

    def page(self, texts: list[str], thread_tokens: set[str]) -> tuple[int, float]:
        """Return (# valid new comments, share of new word pairs) and update state."""
        valid = 0
        new_tok = all_tok = 0
        for text in texts:
            if info_score(text)[0] > 0:
                key = dedup_key(text) or text
                if key not in self.seen:
                    self.seen.add(key)
                    valid += 1
            toks = _tokens(text)
            all_tok += len(toks)
            new_tok += len(toks - thread_tokens)
            thread_tokens |= toks
        return valid, (new_tok / all_tok if all_tok else 0.0)


def _stop(page_no: int, n: int, fresh: int, valid: int, new_tok: float) -> str | None:
    """`n` items on the page, `fresh` of them not stored before this run, `valid` new non-garbage."""
    if n == 0:
        return 'empty_page'
    if fresh and valid / fresh < PAGE_MIN_VALID:
        return 'few_valid'
    if fresh and page_no >= 3 and new_tok < PAGE_MIN_NEW_TOKENS:
        return 'lexical_saturation'
    if page_no >= MAX_PAGES:
        return 'max_pages'
    return None


async def _page(fetch, *args) -> dict:
    """A failed page must not discard earlier pages or the other interaction type."""
    try:
        return await fetch(*args)
    except BudgetSpent:
        raise
    except Exception:
        return {'ok': False, 'status': 0}


async def _bluesky_post(client, token: str, uri: str, tracker: Tracker) -> tuple[dict, dict]:
    payload: dict[str, list] = {'replies': [], 'quotes': []}
    info: dict[str, Any] = {}
    thread = await _page(social_mcp.bluesky_thread_replies, client, token, uri)
    if not thread['ok']:
        info['thread_error'] = thread['status']
    payload['replies'] = thread.get('replies', [])
    valid, _ = tracker.page([r['text'] for r in tracker.eligible(payload['replies'])], set())
    depth1 = sum(1 for r in payload['replies'] if r.get('depth', 1) == 1)
    info.update(replies=len(payload['replies']), replies_valid=valid,
                reply_stop='api_cap_200' if depth1 >= 200 else 'thread_complete')
    cursor, page_no, quote_tokens = None, 0, set()
    while True:
        page_no += 1
        res = await _page(social_mcp.bluesky_quotes_page, client, token, uri, cursor)
        if not res['ok']:
            info['quote_stop'] = f"http_{res['status']}"
            break
        payload['quotes'].extend(res['quotes'])
        quotes = tracker.eligible(res['quotes'])
        v, nt = tracker.page([q['text'] for q in quotes], quote_tokens)
        info['quotes_valid'] = info.get('quotes_valid', 0) + v
        fresh = tracker.fresh('quote', quotes, 'post_id')
        # A nonempty page outside the window can still have a useful next page.
        reason = _stop(page_no, len(res['quotes']), fresh, v, nt)
        cursor = res['cursor']
        if reason or not cursor:
            info['quote_stop'] = reason or 'no_more'
            break
    info.update(quotes=len(payload['quotes']), quote_pages=page_no)
    return payload, info


async def _weibo_post(client, headers: dict, mid: str, tracker: Tracker) -> tuple[dict, dict]:
    payload: dict[str, list] = {'replies': [], 'quotes': [], 'reposted_by': []}
    info: dict[str, Any] = {'replies_valid': 0, 'quotes_valid': 0}
    max_id = max_id_type = 0
    page_no, thread_tokens = 0, set()
    while True:
        page_no += 1
        res = await _page(social_mcp.weibo_comments_page, client, headers, mid, max_id, max_id_type)
        await asyncio.sleep(WEIBO_DELAY)
        if not res['ok']:
            info['reply_stop'] = f"http_{res['status']}"
            break
        payload['replies'].extend(res['replies'])
        replies = tracker.eligible(res['replies'])
        v, nt = tracker.page([r['text'] for r in replies], thread_tokens)
        info['replies_valid'] += v
        fresh = tracker.fresh('reply', replies, 'comment_id')
        reason = _stop(page_no, len(res['replies']), fresh, v, nt)
        if reason or not res['max_id']:
            info['reply_stop'] = reason or 'no_more'
            break
        max_id, max_id_type = res['max_id'], res['max_id_type']
    info.update(replies=len(payload['replies']), reply_pages=page_no)
    page_no, quote_tokens = 0, set()
    while True:
        page_no += 1
        res = await _page(social_mcp.weibo_reposts_page, client, headers, mid, page_no)
        await asyncio.sleep(WEIBO_DELAY)
        if not res['ok']:
            info['quote_stop'] = f"http_{res['status']}"
            break
        payload['quotes'].extend(res['quotes'])
        payload['reposted_by'].extend(res['reposted_by'])
        quotes = tracker.eligible(res['quotes'])
        v, nt = tracker.page([q['text'] for q in quotes], quote_tokens)
        info['quotes_valid'] += v
        # 转发页大多是不带字的转发，有效率按整页条数算
        fresh = tracker.fresh('repost', res['reposted_by'], 'post_id')
        # Windowed runs discard undated reposters. On retry use the stored
        # quote IDs to get past a page already processed before a failure.
        if tracker.window and res['quotes'] and not tracker.fresh('quote', quotes, 'post_id'):
            fresh = 0
        reason = _stop(page_no, len(res['reposted_by']), fresh, v, nt)
        if reason or page_no >= (res['max_page'] or 0):
            info['quote_stop'] = reason or 'no_more'
            break
    info.update(quotes=len(payload['quotes']), quote_pages=page_no)
    return payload, info


def candidates(store: CorpusStore, topic: str, platform: str, *, include_dropped: bool = False,
               window: TimeWindow | None = None) -> list[dict[str, Any]]:
    done = set()
    for run in store.conn.execute(
        "SELECT query, window_start, window_end FROM crawl_runs "
        "WHERE topic = ? AND tool = ? AND source = ? AND status = 'completed'",
        (topic, TOOL, platform),
    ):
        # Legacy unbounded runs cover any window, but not vice versa.
        if run['window_start'] is None and run['window_end'] is None:
            done.add(run['query'])
        elif window and run['window_start'] and run['window_end']:
            previous = TimeWindow(run['window_start'], run['window_end'])
            if previous.start <= window.start and previous.end >= window.end:
                done.add(run['query'])
    rows = store.conn.execute(
        'SELECT p.id, p.post_id, p.post_uri, p.post_time, p.reply_count + p.quote_count AS heat, q.rel_score '
        'FROM social_posts p JOIN quality_scores q ON q.target_table = "social_posts" AND q.target_id = p.id '
        "AND q.scorer_version = ? AND (q.label = 'keep' OR ?) "
        'WHERE p.topic = ? AND p.platform = ? AND p.reply_count + p.quote_count > 0',
        (SCORER_VERSION, include_dropped, topic, platform),
    ).fetchall()
    out = []
    for r in rows:
        ref = r['post_uri'] if platform == 'bluesky' else r['post_id']
        stamp = window.timestamp(r['post_time']) if window else r['post_time']
        if window and not stamp:
            continue
        out.append({**dict(r), 'ref': ref, 'day': (stamp or '')[:10], 'done': ref in done})
    return out


def plan(posts: list[dict[str, Any]], daily_k: int) -> tuple[list[dict], list[dict]]:
    by_day: dict[str, list[dict]] = defaultdict(list)
    for p in posts:
        by_day[p['day']].append(p)
    floor = [p for day in sorted(by_day) for p in sorted(by_day[day], key=lambda x: -x['heat'])[:daily_k]]
    chosen = {p['id'] for p in floor}
    rest = sorted((p for p in posts if p['id'] not in chosen), key=lambda x: -(x['rel_score'] * x['heat']))
    return floor, rest


class FailureLimit(RuntimeError):
    pass


class Collector:
    def __init__(self, store: CorpusStore, topic: str, platform: str, *, window: TimeWindow | None = None) -> None:
        self.store, self.topic, self.platform = store, topic, platform
        self.window = window
        self.tracker = Tracker(store, topic, platform, window)
        self.stats = Counter(attempted=0, fetched=0, excluded=0, inserted=0, duplicates=0,
                             empty=0, failed=0, partial=0, reply_errors=0, quote_errors=0, capped=0)
        self.client = None
        self.token = ''
        self.headers: dict[str, str] = {}
        self.failures = 0

    async def __aenter__(self) -> 'Collector':
        if self.platform == 'bluesky':
            self.client = social_mcp._client(use_proxy=True)
            try:
                self.token = await social_mcp._session(self.client) or ''
                if not self.token:
                    raise SystemExit('Bluesky session failed: load .env.social and set HTTPS_PROXY')
            except BaseException:
                await self.client.aclose()
                raise
        else:
            cookie = os.getenv('WEIBO_COOKIE', '').strip()
            if not cookie:
                raise SystemExit('set WEIBO_COOKIE')
            self.client = social_mcp._client(use_proxy=False)
            self.headers = {'User-Agent': social_mcp.DEFAULT_UA, 'Referer': 'https://m.weibo.cn/',
                            'Cookie': cookie, 'X-Requested-With': 'XMLHttpRequest'}
        return self

    async def __aexit__(self, *exc) -> None:
        await self.client.aclose()

    async def collect(self, post: dict[str, Any], phase: str) -> int:
        """Fetch one post; return the number of valid new comments it added."""
        before = len(self.tracker.seen)
        t0 = time.monotonic()
        if self.platform == 'bluesky':
            payload, info = await _bluesky_post(self.client, self.token, post['ref'], self.tracker)
        else:
            payload, info = await _weibo_post(self.client, self.headers, post['ref'], self.tracker)
        reply_error = 'thread_error' in info or str(info.get('reply_stop')).startswith('http_')
        quote_error = str(info.get('quote_stop')).startswith('http_')
        failed = reply_error or quote_error
        capped = any(info.get(key) in ('api_cap_200', 'max_pages') for key in ('reply_stop', 'quote_stop'))
        fetched = len(payload['replies']) + len(payload['quotes'])
        if self.window:
            # Never infer a reply, quote or repost time from its root post.
            payload = {key: self.tracker.eligible(items) for key, items in payload.items()}
        eligible = len(payload['replies']) + len(payload['quotes'])
        ins, dup = self.store.upsert_interactions(self.topic, self.platform, post['ref'], payload)
        self.stats.update(attempted=1, fetched=fetched, excluded=fetched - eligible, inserted=ins, duplicates=dup,
                          reply_errors=int(reply_error), quote_errors=int(quote_error), capped=int(capped))
        if failed or capped:
            self.stats['partial' if eligible or capped else 'failed'] += 1
        elif not eligible:
            self.stats['empty'] += 1
        error = {'reply_error': reply_error, 'quote_error': quote_error} if self.window else info
        self.store.log_run(
            topic=self.topic, round_no=1, tool=TOOL, query=post['ref'], source=self.platform,
            window_start=self.window.start.isoformat() if self.window else None,
            window_end=self.window.end.isoformat() if self.window else None,
            status='failed' if failed else 'completed', fetched_count=fetched, inserted_count=ins,
            duplicate_count=dup, elapsed_ms=int((time.monotonic() - t0) * 1000),
            error=json.dumps(error, ensure_ascii=False)[:300] if failed else None,
        )
        gained = len(self.tracker.seen) - before
        if not self.window:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps({'platform': self.platform, 'ref': post['ref'], 'phase': phase, 'day': post['day'],
                                     'heat': post['heat'], 'rel': post['rel_score'], 'inserted': ins,
                                     'valid_new': gained, 'failed': failed, **info}, ensure_ascii=False) + '\n')
        self.failures = self.failures + 1 if failed else 0
        if self.failures >= 5:
            raise FailureLimit(f'{self.platform}: 5 consecutive failed posts (rate limited?); rerun to resume')
        return gained


async def run(store: CorpusStore, topic: str, platform: str, daily_k: int, batch: int, min_gain: float,
              *, window: TimeWindow | None = None) -> dict:
    posts = candidates(store, topic, platform, window=window)
    missing_ref = sum(not p['ref'] for p in posts)
    if window:
        posts = [p for p in posts if p['ref']]
    floor, rest = plan(posts, daily_k)
    summary = {'platform': platform, 'candidates': len(posts), 'floor_posts': len(floor), 'missing_ref': missing_ref,
               'done_before': sum(p['done'] for p in posts),
               'floor_done_before': sum(p['done'] for p in floor)}
    col = Collector(store, topic, platform, window=window)
    if window and all(p['done'] for p in posts):
        return {**summary, **col.stats}
    try:
        await _run_plan(col, floor, rest, batch, min_gain, summary)
    except (sqlite3.Error, BudgetSpent):
        raise
    except FailureLimit:
        if not window:
            raise
        summary['topup_stop'] = 'consecutive_failures'
    except (SystemExit, Exception) as exc:
        if not window:
            raise
        # Keep counts for posts committed before a session or response failure.
        summary['aborted'] = 'auth' if isinstance(exc, (SystemExit, PermissionError)) else 'request'
    return {**summary, **col.stats}


async def _run_plan(col: Collector, floor: list, rest: list, batch: int, min_gain: float, summary: dict) -> None:
    platform = col.platform
    async with col:
        for i, post in enumerate(p for p in floor if not p['done']):
            await col.collect(post, 'daily_floor')
            if not col.window and (i + 1) % 25 == 0:
                print(f'[{platform}] floor {i + 1}, valid comments so far {len(col.tracker.seen)}', flush=True)
        topup_posts, batches, stop = 0, [], 'candidates_exhausted'
        for start in range(0, len(rest), batch):
            chunk = rest[start:start + batch]
            base = len(col.tracker.seen)
            gained = 0
            for post in chunk:
                if not post['done']:
                    gained += await col.collect(post, 'global_topup')
                    topup_posts += 1
            ratio = gained / base if base else 1.0
            batches.append({'batch': len(batches) + 1, 'posts': len(chunk), 'valid_new': gained,
                            'base': base, 'gain': round(ratio, 4)})
            if not col.window:
                print(f'[{platform}] top-up batch {len(batches)}: +{gained} valid on base {base} ({ratio:.1%})', flush=True)
            if all(p['done'] for p in chunk):
                continue
            if ratio < min_gain:
                stop = f'gain<{min_gain:.0%}'
                break
        summary.update(topup_posts=topup_posts, topup_batches=batches, topup_stop=stop,
                       valid_comments_total=len(col.tracker.seen))


async def collect_for_posts(store: CorpusStore, topic: str, platform: str, refs: list[str], phase: str,
                            force: bool = False) -> int:
    """Per-event top-up (§9.4 step C): fetch an explicit list of posts not yet done (or all, with `force`)."""
    by_ref = {p['ref']: p for p in candidates(store, topic, platform)}
    gained = 0
    async with Collector(store, topic, platform) as col:
        for ref in refs:
            post = by_ref.get(ref)
            if post and (force or not post['done']):
                gained += await col.collect(post, phase)
    return gained


def report(store: CorpusStore, topic: str, platform: str) -> dict[str, Any]:
    """Collection summary for one platform. Stop reasons and pages come from the latest log entry per
    post; stored / non-garbage counts come from the database and the latest quality scores."""
    entries: dict[str, dict[str, Any]] = {}
    for line in LOG_PATH.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        if e.get('platform') == platform:
            entries[e['ref']] = e
    col = 'post_uri' if platform == 'bluesky' else 'post_id'
    reported = {r['ref']: r for r in store.conn.execute(
        f'SELECT {col} AS ref, reply_count, quote_count FROM social_posts WHERE topic = ? AND platform = ?',
        (topic, platform))}
    stored: dict[str, Counter[str]] = defaultdict(Counter)
    for r in store.conn.execute(
        "SELECT i.post_ref, i.interaction_type, q.label FROM interactions i LEFT JOIN quality_scores q "
        "ON q.target_table = 'interactions' AND q.target_id = i.id AND q.scorer_version = ? "
        "WHERE i.topic = ? AND i.platform = ? AND i.interaction_type IN ('reply', 'quote')",
        (SCORER_VERSION, topic, platform)):
        if r['post_ref'] in entries:
            stored[r['post_ref']][r['interaction_type']] += 1
            stored[r['post_ref']][f"{r['interaction_type']}_keep"] += r['label'] == 'keep'
    stops: dict[str, Counter[str]] = {'reply_stop': Counter(), 'quote_stop': Counter()}
    phases: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    pages: dict[str, list[int]] = defaultdict(list)
    ratios: list[float] = []
    for ref, e in entries.items():
        for key in stops:
            stops[key][e.get(key, 'missing')] += 1
        phases[e['phase']] += 1
        totals['failed'] += bool(e.get('failed'))
        for key in ('reply', 'reply_keep', 'quote', 'quote_keep'):
            totals[key] += stored[ref][key]
        for key in ('reply_pages', 'quote_pages'):
            if key in e:
                pages[key].append(e[key])
        r = reported.get(ref)
        if r is not None:
            totals['reported_replies'] += r['reply_count'] or 0
            totals['reported_quotes'] += r['quote_count'] or 0
            if r['reply_count']:
                ratios.append(min(stored[ref]['reply'] / r['reply_count'], 1.0))
    ratios.sort()
    return {
        'platform': platform, 'posts': len(entries), 'failed': totals['failed'],
        'stored_replies': totals['reply'], 'stored_quotes': totals['quote'],
        'reported_replies': totals['reported_replies'], 'reported_quotes': totals['reported_quotes'],
        'keep_share_replies': round(totals['reply_keep'] / max(totals['reply'], 1), 3),
        'keep_share_quotes': round(totals['quote_keep'] / max(totals['quote'], 1), 3),
        'stored_vs_reported_replies': round(totals['reply'] / max(totals['reported_replies'], 1), 3),
        'median_post_reply_coverage': round(ratios[len(ratios) // 2], 3) if ratios else None,
        'posts_reply_coverage_ge_90pct': round(sum(x >= 0.9 for x in ratios) / max(len(ratios), 1), 3),
        'stops': {k: dict(v.most_common()) for k, v in stops.items()},
        'pages': {k: {'mean': round(sum(v) / len(v), 2), 'max': max(v)} for k, v in pages.items()},
        'posts_by_phase': dict(phases),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='按 §9.4 组合方案采集互动（每天保底 + 全局补充 + 自适应翻页）')
    parser.add_argument('--platform', choices=['bluesky', 'weibo'], required=True)
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    parser.add_argument('--daily-k', type=int, default=5)
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--min-gain', type=float, default=0.05)
    parser.add_argument('--plan-only', action='store_true', help='只打印挑帖计划，不发请求')
    parser.add_argument('--report', action='store_true', help='汇总采集日志：停止原因、页数、实采/平台显示数')
    parser.add_argument('--redo', type=Path, help='JSON {platform: [ref, ...]}：这些帖子即使已采过也重采')
    args = parser.parse_args()
    load_dotenv()
    with CorpusStore(args.db) as store:
        if args.report:
            print(json.dumps(report(store, args.topic, args.platform), ensure_ascii=False, indent=1))
            return
        if args.redo:
            refs = json.loads(args.redo.read_text(encoding='utf-8')).get(args.platform, [])
            gained = asyncio.run(collect_for_posts(store, args.topic, args.platform, refs, 'redo', force=True))
            print(json.dumps({'platform': args.platform, 'redo_posts': len(refs), 'valid_new': gained}))
            return
        if args.plan_only:
            posts = candidates(store, args.topic, args.platform)
            floor, rest = plan(posts, args.daily_k)
            heat = sum(p['heat'] for p in posts) or 1
            print(json.dumps({'candidates': len(posts), 'days': len({p['day'] for p in posts}),
                              'floor_posts': len(floor), 'floor_heat_share': round(sum(p['heat'] for p in floor) / heat, 3),
                              'rest': len(rest), 'done': sum(p['done'] for p in posts)}, ensure_ascii=False))
            return
        summary = asyncio.run(run(store, args.topic, args.platform, args.daily_k, args.batch, args.min_gain))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
