"""Enrich an existing topic corpus; the caller owns configuration and logging."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable

from crawl_demo import backfill, interactions, quality
from crawl_demo.benchmark_io import BudgetSpent
from crawl_demo.storage import CorpusStore, TimeWindow


def _score(store: CorpusStore, topic: str, profile: dict) -> int:
    # Duplicates can cross the post/quote boundary, so rescore the whole topic.
    rows = quality.score_topic(store, topic, profile)
    return store.upsert_quality_scores(topic, quality.SCORER_VERSION, rows)


def _summarize(stats: dict, *, is_backfill: bool) -> dict:
    """Only return counts and local reason codes, never exception or response text."""
    if is_backfill:
        keys = ('candidates', 'filled', 'empty', 'failed', 'missing')
        obtained = stats.get('filled', 0)
        issues = [('请求失败', stats.get('failed')), ('未返回对应主帖', stats.get('missing'))]
        idle = '无需回补'
        empty = '未取得可回补文本'
    else:
        keys = ('candidates', 'done_before', 'missing_ref', 'attempted', 'fetched', 'excluded',
                'inserted', 'duplicates', 'empty', 'failed', 'partial', 'reply_errors', 'quote_errors', 'capped')
        obtained = stats.get('fetched', 0) - stats.get('excluded', 0)
        issues = [('缺少主帖标识', stats.get('missing_ref')), ('回复失败', stats.get('reply_errors')),
                  ('引用失败', stats.get('quote_errors')), ('达到分页上限', stats.get('capped'))]
        idle = '已采集' if stats.get('done_before') else '窗内无符合条件的主帖'
        empty = '时间窗外或时间不明' if stats.get('excluded') else '接口返回空互动'
    counts = {key: stats.get(key, 0) for key in keys}
    reasons = [f'{name} {count}' for name, count in issues if count]
    if stats.get('aborted'):
        reasons.append('授权或会话不可用' if stats['aborted'] == 'auth' else '请求或响应处理失败')
    if stats.get('topup_stop') == 'consecutive_failures':
        reasons.append('连续失败，已暂停')
    if reasons:
        status = 'partial' if obtained or stats.get('empty') or stats.get('partial') else 'failed'
        reason = '，'.join(reasons)
    elif not stats.get('candidates' if is_backfill else 'attempted'):
        status = 'skipped' if is_backfill or stats.get('done_before') else 'empty'
        reason = idle
    elif not obtained:
        status, reason = 'empty', empty
    else:
        status, reason = 'completed', ''
    return {**counts, 'status': status, 'reason': reason}


async def _collect(task: Awaitable[dict], platform: str, warnings: list[str], *, is_backfill: bool) -> dict:
    try:
        stats = await task
    except (sqlite3.Error, BudgetSpent):
        raise
    except (SystemExit, Exception) as exc:
        # Legacy CLI helpers use SystemExit for missing credentials.
        stats = {'aborted': 'auth' if isinstance(exc, (SystemExit, PermissionError)) else 'request'}
    summary = _summarize(stats, is_backfill=is_backfill)
    if summary['status'] in ('failed', 'partial', 'empty'):
        label = '回补' if is_backfill else '互动'
        warnings.append(f"{platform} {label} {summary['status']}：{summary['reason']}")
    return summary


async def enrich(store: CorpusStore, topic: str, platforms: list[str], profile: dict, *,
                 start: str, end: str) -> dict:
    """Backfill, score, collect and rescore. Only collect within UTC [start, end).

    Interaction fetched/excluded count replies and quotes; inserted/duplicates
    count database rows. A failed page leaves that post resumable.
    """
    window = TimeWindow(start, end)
    selected = list(dict.fromkeys(platforms))
    if any(p not in ('weibo', 'bluesky') for p in selected):
        raise ValueError('only weibo and bluesky are supported')
    if not profile:
        raise ValueError('a quality profile is required')

    warnings: list[str] = []
    fills, threads = {}, {}
    for platform in selected:
        if platform == 'weibo':
            task = backfill.backfill_weibo(store, topic, delay=0.4, window=window)
        else:
            task = backfill.backfill_bluesky(store, topic, after_id=0, concurrency=4, window=window)
        fills[platform] = await _collect(task, platform, warnings, is_backfill=True)

    scored = _score(store, topic, profile)
    for platform in selected:
        task = interactions.run(store, topic, platform, daily_k=5, batch=20, min_gain=0.05, window=window)
        threads[platform] = await _collect(task, platform, warnings, is_backfill=False)
    if any(s['inserted'] for s in threads.values()):
        scored = _score(store, topic, profile)
    return {'backfill': fills, 'interactions': threads, 'warnings': warnings,
            'quality': {'version': quality.SCORER_VERSION, 'scored': scored}}
