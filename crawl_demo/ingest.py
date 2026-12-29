"""Stable, incremental batch ingestion into local SQLite (`data/corpus.db`).

Usage:
  .venv/bin/python -m crawl_demo.ingest --preset jensen
  .venv/bin/python -m crawl_demo.ingest --preset huawei
  .venv/bin/python -m crawl_demo.ingest --stats
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Awaitable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from crawl_demo.benchmark_io import BudgetSpent
from crawl_demo.news_search_mcp import DEFAULT_SOURCES, collect_topic_news
from crawl_demo.social_mcp import collect_post_interactions, collect_social_posts
from crawl_demo.storage import CorpusStore
from crawl_demo.weibo_search import progress

PRESETS: dict[str, dict[str, Any]] = {
    'jensen': {
        'topic': 'jensen_rumor_geopolitics',
        'description': '黄仁勋（英伟达 CEO）出轨传闻，及其引发的董事会调查、辞职与复职、国会听证、对华芯片出口管制等后续事件',
        'queries': [
            '黄仁勋 出轨',
            '黄仁勋 传闻',
            '黄仁勋 回应',
            '黄仁勋 芯片',
            '英伟达 出口管制',
            '黄仁勋 中美博弈',
            '芯片 禁令',
            'Nvidia China chip ban',
            'Jensen Huang affair',
            'Jensen Huang export curbs',
            'Jensen Huang Senate hearing',
            'Nvidia board investigation',
            'Nvidia chip export China',
        ],
        'start': '2026-09-01T00:00:00Z',
        'end': '2026-12-12T00:00:00Z',
        'sources': ['thepaper', 'google_news', 'guardian'],
        'max_articles_per_query': 40,
        'max_comment_articles': 25,
        'max_replies_per_article': 80,
    },
    'huawei': {
        'topic': 'huawei_auto',
        'description': '华为汽车业务（鸿蒙智行、问界、尊界等）的新车、销量与智能驾驶动态',
        'queries': [
            '华为汽车',
            '鸿蒙智行',
            '问界 赛力斯',
            '华为 尊界',
            '问界 M8',
            '华为 智能驾驶',
        ],
        'start': '2026-06-01T00:00:00Z',
        'end': '2026-12-10T00:00:00Z',
        'sources': ['thepaper', 'google_news'],
        'max_articles_per_query': 40,
        'max_comment_articles': 25,
        'max_replies_per_article': 80,
    },
}


_SOURCES = {'thepaper', 'google_news', 'guardian', 'bluesky', 'weibo', 'thepaper_comments'}
_ERROR_CODES = {'UNAUTHORIZED', 'UPSTREAM_ERROR', 'INVALID_ARGUMENT', 'CLIENT_ERROR',
                'RATE_LIMITED', 'BUDGET_EXHAUSTED',
                'PAGE_FAILED', 'REPEATED_PAGE', 'PAGE_LIMIT', 'TRUNCATED', 'PARTIAL', 'FAILED'}


async def _collect(request: Awaitable[dict], sources: list[str], field: str) -> tuple[dict, str, list[str]]:
    """Normalize MCP results at the audit boundary; never copy free-form messages."""
    try:
        result = await request
    except BudgetSpent:
        raise
    except Exception:
        result = {'ok': False, 'error': {'code': 'UPSTREAM_ERROR'}}
    data = result.get('data') or {}
    error = result.get('error') or {}
    limitations = data.get('limitations') or error.get('limitations') or []
    truncated = data.get('truncated') or data.get('status') == 'truncated'
    if not result.get('ok') or data.get('status') == 'failed' or not isinstance(data.get(field), list):
        status = 'failed'
    elif limitations or data.get('status') == 'partial' or truncated:
        status = 'partial'
    else:
        return data, 'completed', []

    fallback = 'TRUNCATED' if truncated else status.upper()
    issues = []
    for reason in limitations or [error.get('code')]:
        source, _, code = (reason if isinstance(reason, str) else '').rpartition(':')
        if code not in _ERROR_CODES:
            code = fallback
        for name in ([source] if source in sources else sources):
            issue = f"{name if name in _SOURCES else 'unknown'}:{code}"
            if issue not in issues:
                issues.append(issue)
    return data, status, issues


class WindowWriter:
    """Commit posts and their resume marker together, scoped to one search batch."""

    def __init__(self, store, topic, round_no, batch):
        self.store = store
        self.scope = (topic, round_no, json.dumps(batch, ensure_ascii=False))
        self.inserted = self.duplicates = 0

    def load(self, key):
        row = self.store.conn.execute(
            'SELECT status, post_ids FROM weibo_windows WHERE topic=? AND round_no=? AND batch=? '
            'AND entry=? AND query=? AND window_start=? AND window_end=?',
            self.scope + key).fetchone()
        if row and row[0] in ('completed', 'split', 'PAGE_LIMIT'):
            return row[0], json.loads(row[1])
        return None

    def save(self, key, status, posts, pages):
        topic, round_no, _ = self.scope
        with self.store.conn as conn:
            ins, dup = self.store.upsert_social_posts(topic, posts, round_no, commit=False)
            conn.execute('INSERT OR REPLACE INTO weibo_windows VALUES (?,?,?,?,?,?,?,?,?,?)',
                         self.scope + key + (status, pages, json.dumps([p['post_id'] for p in posts])))
        self.inserted += ins
        self.duplicates += dup


async def ingest_topic(
    store: CorpusStore,
    *,
    topic: str,
    queries: list[str],
    start: str | None = None,
    end: str | None = None,
    sources: list[str] | None = None,
    allowed_domains: list[str] | None = None,
    max_articles_per_query: int = 20,
    max_comment_articles: int = 25,
    max_replies_per_article: int = 50,
    round_no: int = 1,
    social_platform: str | None = None,
    social_only: bool = False,
    max_social_posts: int = 100,
    strict_collection: bool = False,
) -> dict[str, Any]:
    """In strict mode search_errors identifies incomplete searches, not optional enrichment."""
    selected = DEFAULT_SOURCES if sources is None else sources
    active_sources = [] if social_only else [s.strip().lower() for s in selected if s.strip()]
    summary: dict[str, Any] = {
        'topic': topic,
        'round_no': round_no,
        'news_fetched': 0,
        'news_inserted': 0,
        'news_duplicates': 0,
        'news_reprints': 0,
        'comments_articles_processed': 0,
        'comments_inserted': 0,
        'comments_duplicates': 0,
        'social_inserted': 0,
        'errors': [],
        'search_errors': [],
    }

    def report(issues: list[str], *, search: bool = True) -> str | None:
        summary['errors'].extend(issues)
        if strict_collection and search:
            summary['search_errors'].extend(issues)
        return '; '.join(issues) or None

    # 1. Incremental news ingestion per query (isolated so one query failure doesn't drop others)
    for idx, query in enumerate(queries if active_sources else []):
        if idx > 0:
            await asyncio.sleep(0.3)
        t0 = time.monotonic()
        data, status, issues = await _collect(collect_topic_news(
            task_id=f'{topic}-r{round_no}-q{idx + 1}',
            queries=[query],
            start=start,
            end=end,
            max_articles=max_articles_per_query,
            sources=active_sources,
            allowed_domains=allowed_domains,
            fetch_full_text=True,
        ), active_sources, 'items')
        elapsed = int((time.monotonic() - t0) * 1000)
        items = data['items'] if status != 'failed' else []
        ins, dup, reprints = (0, 0, 0)
        if items:
            ins, dup, reprints = store.upsert_news(topic, items, round_no=round_no, upgrade_body=True)
        summary['news_fetched'] += len(items)
        summary['news_inserted'] += ins
        summary['news_duplicates'] += dup
        summary['news_reprints'] += reprints
        store.log_run(
            topic=topic, round_no=round_no, tool='collect_topic_news',
            query=query, source=','.join(s if s in _SOURCES else 'unknown' for s in active_sources),
            window_start=start, window_end=end, status=status, error=report(issues),
            fetched_count=len(items), inserted_count=ins + reprints, duplicate_count=dup,
            elapsed_ms=elapsed,
        )

    # 2. Fetch comments for ThePaper articles that have comments and haven't been fetched yet
    pending = []
    if 'thepaper' in active_sources and max_comment_articles > 0 and max_replies_per_article > 0:
        pending = store.pending_thepaper_articles_for_comments(topic, limit=max_comment_articles)
    for idx, art in enumerate(pending):
        if idx > 0:
            await asyncio.sleep(0.25)
        cont_id = art['article_id']
        t0 = time.monotonic()
        data, status, issues = await _collect(collect_post_interactions(
            task_id=f'{topic}-r{round_no}-c{idx + 1}',
            platform='thepaper',
            post_ref=cont_id,
            max_replies=max_replies_per_article,
        ), ['thepaper_comments'], 'replies')
        elapsed = int((time.monotonic() - t0) * 1000)
        ins, dup = 0, 0
        if status != 'failed':
            ins, dup = store.upsert_interactions(topic, 'thepaper', cont_id, data)
            summary['comments_articles_processed'] += 1
        summary['comments_inserted'] += ins
        summary['comments_duplicates'] += dup
        store.log_run(
            topic=topic, round_no=round_no, tool='collect_post_interactions',
            query=cont_id, source='thepaper',
            window_start=start, window_end=end, status=status, error=report(issues, search=False),
            fetched_count=int(data.get('reply_count') or 0),
            inserted_count=ins, duplicate_count=dup, elapsed_ms=elapsed,
        )

    # 3. Optional social platform ingestion (bluesky / weibo)
    # MCP accepts at most eight queries per batch. Never silently discard later queries.
    if not social_platform:
        return summary
    for offset in range(0, len(queries), 8):
        batch = queries[offset:offset + 8]
        t0 = time.monotonic()
        writer = WindowWriter(store, topic, round_no, [batch, start, end, max_social_posts])
        request = collect_social_posts(
            task_id=f'{topic}-r{round_no}-soc{offset // 8 + 1}',
            platform=social_platform,
            queries=batch,
            start=start,
            end=end,
            max_posts=max_social_posts,
            # 互动按 §9.4 的挑帖规则单独采：python -m crawl_demo.interactions
            include_interactions=False,
            synthetic=False,
        )
        token = progress.set(writer if social_platform == 'weibo' else None)
        try:
            data, status, issues = await _collect(request, [social_platform], 'posts')
        finally:
            progress.reset(token)
        elapsed = int((time.monotonic() - t0) * 1000)
        posts = data['posts'] if status != 'failed' else []
        ins, dup = writer.inserted, writer.duplicates
        coverage = data.get('coverage', [])
        if posts and not coverage:
            # Mobile Weibo and Bluesky return posts instead of committing windows.
            ins, dup = store.upsert_social_posts(topic, posts, round_no=round_no)
        summary['social_inserted'] += ins
        for window in coverage:
            counts = summary.setdefault('weibo_windows', {})
            label = window['status']
            counts[label] = counts.get(label, 0) + 1
        for post in posts:
            inter = post.get('interactions')
            if isinstance(inter, dict):
                ref = post.get('post_uri') or post.get('post_id') or ''
                c_ins, c_dup = store.upsert_interactions(topic, social_platform, ref, inter)
                summary['comments_inserted'] += c_ins
                summary['comments_duplicates'] += c_dup
        store.log_run(
            topic=topic, round_no=round_no, tool='collect_social_posts',
            query=','.join(batch), source=social_platform if social_platform in _SOURCES else 'unknown',
            window_start=start, window_end=end, status=status,
            error=report(issues, search=not (coverage and issues == ['weibo:PAGE_LIMIT'])),
            fetched_count=ins + dup, inserted_count=ins, duplicate_count=dup,
            elapsed_ms=elapsed,
        )
        if {'weibo:UNAUTHORIZED', 'weibo:RATE_LIMITED', 'weibo:BUDGET_EXHAUSTED'}.intersection(issues):
            break

    return summary


async def _run_cli(args: argparse.Namespace) -> int:
    load_dotenv()
    with CorpusStore(args.db) as store:
        if args.stats:
            print(json.dumps(store.stats(args.topic), ensure_ascii=False, indent=2))
            return 0
        if args.export_dir:
            if not args.topic:
                raise SystemExit('--export-dir requires --topic')
            paths = store.export_jsonl(args.topic, args.export_dir)
            print(json.dumps(paths, ensure_ascii=False, indent=2))
            return 0

        if args.preset:
            cfg = dict(PRESETS[args.preset])
            topic = args.topic or cfg['topic']
            queries = args.queries or cfg['queries']
            start = args.start or cfg['start']
            end = args.end or cfg['end']
            sources = args.sources or cfg['sources']
            max_per_q = args.max_articles or cfg['max_articles_per_query']
            max_c_art = cfg['max_comment_articles']
            max_rep = cfg['max_replies_per_article']
        else:
            if not args.topic or not args.queries:
                raise SystemExit('Specify --preset or both --topic and --queries')
            topic = args.topic
            queries = args.queries
            start = args.start
            end = args.end
            sources = args.sources or ['thepaper', 'google_news']
            max_per_q = args.max_articles or 20
            max_c_art = 25
            max_rep = 50

        res = await ingest_topic(
            store,
            topic=topic,
            queries=queries,
            start=start,
            end=end,
            sources=sources,
            allowed_domains=args.domains,
            max_articles_per_query=max_per_q,
            max_comment_articles=max_c_art,
            max_replies_per_article=max_rep,
            round_no=args.round,
            social_platform=args.social_platform,
            social_only=args.social_only,
            max_social_posts=args.max_social_posts,
        )
        output = {'ingest_summary': res, 'db_stats': store.stats(topic)}
        print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description='增量批量采集并落库到 SQLite')
    parser.add_argument('--db', type=Path, default=Path('data/corpus.db'))
    parser.add_argument('--preset', choices=list(PRESETS.keys()))
    parser.add_argument('--topic', help='专题名称')
    parser.add_argument('--queries', nargs='+', help='自定义查询词列表')
    parser.add_argument('--start', help='UTC 起始时间，如 2026-09-01T00:00:00Z')
    parser.add_argument('--end', help='UTC 结束时间，如 2026-12-10T00:00:00Z')
    parser.add_argument('--sources', nargs='+', choices=['thepaper', 'google_news', 'guardian'])
    parser.add_argument('--domains', nargs='+', help='Google News 限定域名列表')
    parser.add_argument('--max-articles', type=int, help='每个查询词最多采集篇数')
    parser.add_argument('--round', type=int, default=1, help='采集轮次编号')
    parser.add_argument('--social-platform', choices=['bluesky', 'weibo'], help='同步采集的社交平台')
    parser.add_argument('--social-only', action='store_true', help='仅采集社交平台，跳过新闻')
    parser.add_argument('--max-social-posts', type=int, default=100000, help='社媒每批安全上限（Bluesky 每一天翻页到耗尽，不打每日配额）')
    parser.add_argument('--stats', action='store_true', help='仅查看数据库统计')
    parser.add_argument('--export-dir', type=Path, help='导出某专题 JSONL 到指定目录')
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == '__main__':
    main()
