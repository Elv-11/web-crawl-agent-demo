"""Self-contained news search MCP server (keyword + time window + explicit sources).

Exposes `collect_topic_news` following `docs/news_mcp_protocol.md` so the agent
can run deterministic keyword/time-bounded searches without waiting on external
crawl services.

Supported sources:
- `thepaper`: ThePaper (澎湃新闻) search API + full-text extraction via __NEXT_DATA__.
- `google_news`: Google News RSS with optional `after:`/`before:` time filters
  and `site:` domain allow-lists for targeted outlets (e.g. reuters.com, bloomberg.com).
- `guardian`: The Guardian Open Platform content API (keyword + date range +
  `show-fields=bodyText` full text). Needs a free developer key in `GUARDIAN_API_KEY`.
"""

from __future__ import annotations

import asyncio
import email.utils
import html
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP('news-search-mcp')

DEFAULT_SOURCES = ['thepaper', 'google_news']
GUARDIAN_SEARCH_URL = 'https://content.guardianapis.com/search'
DEFAULT_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
        'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
    )
}
_HTML_TAG_RE = re.compile(r'<[^>]+>')
_NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S
)
_CJK_RE = re.compile(r'[\u4e00-\u9fff]')


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _strip_html(raw: str | None) -> str:
    if not raw:
        return ''
    text = html.unescape(_HTML_TAG_RE.sub(' ', raw))
    return re.sub(r'\s+', ' ', text).strip()


def _in_window(dt: datetime | None, start: datetime | None, end: datetime | None) -> bool:
    if dt is None:
        return start is None and end is None
    if start is not None and dt < start:
        return False
    if end is not None and dt >= end:
        return False
    return True


def _url_key(url: str) -> str:
    return (url or '').split('#')[0].rstrip('/').lower()


def _http_client() -> httpx.AsyncClient:
    from crawl_demo.benchmark_io import client
    proxy = os.getenv('NEWS_HTTPS_PROXY') or os.getenv('HTTPS_PROXY') or None
    verify = os.getenv('NEWS_VERIFY_TLS', '1') not in ('0', 'false', 'False')
    return client(
        timeout=15.0,
        follow_redirects=True,
        headers=DEFAULT_HEADERS,
        proxy=proxy,
        verify=verify,
    )


def _error(code: str, message: str, retryable: bool = False) -> dict[str, Any]:
    return {
        'schema_version': '0.1',
        'ok': False,
        'data': None,
        'error': {'code': code, 'message': message, 'retryable': retryable},
    }


async def _fetch_thepaper_detail(client: httpx.AsyncClient, cont_id: str) -> str:
    url = f'https://www.thepaper.cn/newsDetail_forward_{cont_id}'
    resp = await client.get(url)
    resp.raise_for_status()
    match = _NEXT_DATA_RE.search(resp.text)
    if not match:
        return ''
    payload = json.loads(match.group(1))
    detail = (
        payload.get('props', {})
        .get('pageProps', {})
        .get('detailData', {})
        .get('contentDetail', {})
    )
    return _strip_html(detail.get('content', ''))


async def _search_thepaper(
    client: httpx.AsyncClient,
    query: str,
    start: datetime | None,
    end: datetime | None,
    limit: int,
    fetch_full_text: bool,
) -> tuple[list[dict[str, Any]], int, str | None]:
    from crawl_demo.benchmark_io import observe

    items: list[dict[str, Any]] = []
    candidates = 0
    seen_ids: set[str] = set()
    order_type = 1 if (start or end) else 3

    page = 1
    while True:
        if len(items) >= limit:
            break
        if page > 1:
            await asyncio.sleep(0.25)
        try:
            resp = await client.post(
                'https://api.thepaper.cn/search/web/news',
                json={
                    'word': query,
                    'orderType': order_type,
                    'pageNum': page,
                    'pageSize': 20,
                    'searchType': 1,
                },
            )
            resp.raise_for_status()
            body = resp.json()
            raw_list = (body.get('data') or {}).get('list') or []
        except (httpx.HTTPError, ValueError) as exc:
            if page == 1:
                return [], 0, f'thepaper({query}): {exc}'
            break

        if not raw_list:
            break

        older_than_start = 0
        for row in raw_list:
            candidates += 1
            cont_id = str(row.get('contId') or '').strip()
            observe(resp, f'thepaper:{cont_id}' if cont_id else '', str(row.get('summary') or ''))
            if not cont_id or cont_id in seen_ids:
                continue
            seen_ids.add(cont_id)
            pub_ms = row.get('pubTimeLong')
            pub_dt = (
                datetime.fromtimestamp(int(pub_ms) / 1000, tz=timezone.utc)
                if pub_ms
                else None
            )
            if start is not None and pub_dt is not None and pub_dt < start:
                older_than_start += 1
                continue
            if not _in_window(pub_dt, start, end):
                continue
            title = _strip_html(row.get('name'))
            summary = _strip_html(row.get('summary'))
            article_url = f'https://www.thepaper.cn/newsDetail_forward_{cont_id}'
            content = summary
            scope = 'snippet'
            if fetch_full_text:
                try:
                    await asyncio.sleep(0.45)
                    full = await _fetch_thepaper_detail(client, cont_id)
                    if full:
                        content = full
                        scope = 'full_text'
                except (httpx.HTTPError, ValueError):
                    pass
            truncated = len(content) > 20000
            interaction_raw = row.get('interactionNum')
            comment_count = int(interaction_raw) if str(interaction_raw or '').isdigit() else 0
            items.append({
                'article_id': cont_id,
                'title': title,
                'content': content[:20000],
                'article_url': article_url,
                'source_name': '澎湃新闻',
                'source_type': 'thepaper',
                'published_at': _iso(pub_dt) if pub_dt else None,
                'collected_at': _iso(_now_utc()),
                'content_scope': scope,
                'truncated': truncated,
                'comment_count': comment_count,
                'matched_query': query,
            })
            if len(items) >= limit:
                break

        # When sorted newest-first, stop paging once the whole page is older than `start`
        if order_type == 1 and start is not None and older_than_start >= len(raw_list):
            break
        page += 1

    return items, candidates, None


async def _search_google_news(
    client: httpx.AsyncClient,
    query: str,
    start: datetime | None,
    end: datetime | None,
    limit: int,
    allowed_domains: list[str] | None,
) -> tuple[list[dict[str, Any]], int, str | None]:
    from crawl_demo.benchmark_io import observe

    parts = [query]
    if allowed_domains:
        site_expr = ' OR '.join(f'site:{d.strip()}' for d in allowed_domains if d.strip())
        if site_expr:
            parts.append(f'({site_expr})')
    if start is not None:
        parts.append(f'after:{start.strftime("%Y-%m-%d")}')
    if end is not None:
        # Google News `before:` is exclusive on date; pad +1 day then filter strictly by UTC timestamp
        parts.append(f'before:{(end + timedelta(days=1)).strftime("%Y-%m-%d")}')
    q_expr = ' '.join(parts)

    is_zh = bool(_CJK_RE.search(query))
    params = (
        {'q': q_expr, 'hl': 'zh-CN', 'gl': 'CN', 'ceid': 'CN:zh-Hans'}
        if is_zh
        else {'q': q_expr, 'hl': 'en-US', 'gl': 'US', 'ceid': 'US:en'}
    )
    try:
        resp = await client.get('https://news.google.com/rss/search', params=params)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except (httpx.HTTPError, ET.ParseError) as exc:
        return [], 0, f'google_news({query}): {exc}'

    items: list[dict[str, Any]] = []
    candidates = 0
    for node in root.findall('./channel/item'):
        candidates += 1
        raw_title = (node.findtext('title') or '').strip()
        link = (node.findtext('link') or '').strip()
        observe(resp, _url_key(link) if link else '', raw_title)
        pub_raw = (node.findtext('pubDate') or '').strip()
        desc = _strip_html(node.findtext('description'))
        source_el = node.find('source')
        source_name = (source_el.text or '').strip() if source_el is not None else 'Google News'

        pub_dt: datetime | None = None
        if pub_raw:
            try:
                pub_dt = email.utils.parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
            except (TypeError, ValueError):
                pub_dt = None
        if not _in_window(pub_dt, start, end):
            continue

        # Strip trailing " - SourceName" from Google News titles if present
        title = raw_title
        suffix = f' - {source_name}'
        if source_name and title.endswith(suffix):
            title = title[: -len(suffix)].strip()

        content = desc if desc and desc != raw_title else title
        items.append({
            'title': title,
            'content': content[:20000],
            'article_url': link,
            'source_name': source_name,
            'source_type': 'google_news',
            'published_at': _iso(pub_dt) if pub_dt else None,
            'collected_at': _iso(_now_utc()),
            'content_scope': 'snippet',
            'truncated': False,
            'matched_query': query,
        })
        if len(items) >= limit:
            break
    return items, candidates, None


def _guardian_query(query: str) -> str:
    """Guardian ORs bare words (measured: 'Nvidia board investigation' 3629 hits vs 84 with AND);
    Bluesky and Google News AND them, so require every word unless operators/quotes are given."""
    if re.search(r'\b(?:AND|OR|NOT)\b|"', query):
        return query
    return ' AND '.join(query.split())


async def _search_guardian(
    client: httpx.AsyncClient,
    query: str,
    start: datetime | None,
    end: datetime | None,
    limit: int,
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Guardian Open Platform content search; `show-fields=bodyText` returns plain full text."""
    from crawl_demo.benchmark_io import observe

    key = os.getenv('GUARDIAN_API_KEY', '').strip()
    if not key:
        return [], 0, 'guardian: set GUARDIAN_API_KEY (free developer key) to enable this source'

    params: dict[str, Any] = {
        'q': _guardian_query(query),
        'api-key': key,
        'show-fields': 'headline,byline,wordcount,bodyText',
        'page-size': min(max(limit, 1), 200),
        # newest-first buries on-topic articles (measured: ~10% vs ~90% title hits with relevance).
        'order-by': 'relevance',
    }
    # Guardian dates are day-granular and `to-date` is inclusive, so step back one second
    # to keep our half-open [start, end) window from pulling in the whole end day.
    if start is not None:
        params['from-date'] = start.strftime('%Y-%m-%d')
    if end is not None:
        params['to-date'] = (end - timedelta(seconds=1)).strftime('%Y-%m-%d')

    items: list[dict[str, Any]] = []
    candidates = 0
    seen_ids: set[str] = set()

    page = 1
    while True:
        if len(items) >= limit:
            break
        if page > 1:
            await asyncio.sleep(0.3)
        try:
            resp = await client.get(GUARDIAN_SEARCH_URL, params={**params, 'page': page})
            resp.raise_for_status()
            body = resp.json().get('response') or {}
        except (httpx.HTTPError, ValueError) as exc:
            if page == 1:
                return [], 0, f'guardian({query}): {exc}'
            break

        raw_list = body.get('results') or []
        if not raw_list:
            break

        for row in raw_list:
            candidates += 1
            aid = str(row.get('id') or '').strip()
            url = str(row.get('webUrl') or '').strip()
            observe(resp, f'guardian:{aid}' if aid else '', str((row.get('fields') or {}).get('bodyText') or ''))
            if not aid or not url or aid in seen_ids:
                continue
            seen_ids.add(aid)
            pub_dt = _parse_iso(row.get('webPublicationDate'))
            if not _in_window(pub_dt, start, end):
                continue
            fields = row.get('fields') or {}
            content = _strip_html(fields.get('bodyText'))
            items.append({
                'article_id': aid,
                'title': _strip_html(row.get('webTitle') or fields.get('headline')),
                'content': content[:20000],
                'article_url': url,
                'source_name': 'The Guardian',
                'source_type': 'guardian',
                'published_at': _iso(pub_dt) if pub_dt else None,
                'collected_at': _iso(_now_utc()),
                'content_scope': 'full_text' if content else 'snippet',
                'truncated': len(content) > 20000,
                'comment_count': 0,
                'matched_query': query,
            })
            if len(items) >= limit:
                break

        if page >= int(body.get('pages') or 1):
            break
        page += 1

    return items, candidates, None


@mcp.tool()
async def collect_topic_news(
    task_id: str,
    queries: list[str],
    start: str | None = None,
    end: str | None = None,
    max_articles: int = 20,
    sources: list[str] | None = None,
    allowed_domains: list[str] | None = None,
    fetch_full_text: bool = True,
) -> dict[str, Any]:
    """Collect news articles by keywords, UTC time window, and explicit sources."""
    started = time.monotonic()
    clean_queries = [q.strip() for q in queries if q and q.strip()]
    if not clean_queries or len(clean_queries) > 8:
        return _error('INVALID_ARGUMENT', 'queries must contain 1 to 8 non-empty strings')
    if not 1 <= max_articles <= 100000:
        return _error('INVALID_ARGUMENT', 'max_articles must be between 1 and 100000')

    try:
        start_dt = _parse_iso(start)
        end_dt = _parse_iso(end)
    except ValueError as exc:
        return _error('INVALID_ARGUMENT', f'invalid ISO-8601 timestamp: {exc}')
    if start_dt and end_dt and start_dt >= end_dt:
        return _error('INVALID_ARGUMENT', 'start must be before end')

    active_sources = [s.strip().lower() for s in (sources or DEFAULT_SOURCES) if s and s.strip()]
    unknown = [s for s in active_sources if s not in ('thepaper', 'google_news', 'guardian')]
    if unknown:
        return _error('INVALID_ARGUMENT', f'unsupported sources: {unknown}')

    # 跑满：不做 per-(query,source) 配额，各源翻页到耗尽；max_articles 只作全局安全上限。
    per_bucket = 100000
    limitations: list[str] = []
    raw_items: list[dict[str, Any]] = []
    candidate_count = 0

    async with _http_client() as client:
        tasks = []
        for q in clean_queries:
            if 'thepaper' in active_sources:
                tasks.append(_search_thepaper(client, q, start_dt, end_dt, per_bucket, fetch_full_text))
            if 'google_news' in active_sources:
                tasks.append(_search_google_news(client, q, start_dt, end_dt, per_bucket, allowed_domains))
            if 'guardian' in active_sources:
                tasks.append(_search_guardian(client, q, start_dt, end_dt, per_bucket))
        results = await asyncio.gather(*tasks)

    # Interleave results across (query, source) buckets so no single source starves others
    buckets: list[list[dict[str, Any]]] = []
    for items, cands, err in results:
        candidate_count += cands
        if items:
            buckets.append(items)
        if err:
            limitations.append(err)

    raw_items: list[dict[str, Any]] = []
    max_len = max((len(b) for b in buckets), default=0)
    for idx in range(max_len):
        for bucket in buckets:
            if idx < len(bucket):
                raw_items.append(bucket[idx])

    # Deduplicate by normalized URL only. Identical full-text bodies under a
    # different URL (reprints) pass through and are linked by the storage layer.
    seen_urls: set[str] = set()
    accepted: list[dict[str, Any]] = []
    duplicate_count = 0
    for item in raw_items:
        ukey = _url_key(item['article_url'])
        if ukey in seen_urls:
            duplicate_count += 1
            continue
        seen_urls.add(ukey)
        accepted.append(item)
        if len(accepted) >= max_articles:
            break

    # Sort newest first when published_at is available
    accepted.sort(key=lambda x: x.get('published_at') or '', reverse=True)
    status = 'completed' if accepted and not limitations else ('partial' if accepted else 'failed')
    if not accepted and limitations:
        return _error('UPSTREAM_ERROR', '; '.join(limitations[:3]), retryable=True)

    return {
        'schema_version': '0.1',
        'ok': True,
        'data': {
            'task_id': task_id,
            'status': status,
            'sources_used': active_sources,
            'candidate_count': candidate_count,
            'accepted_count': len(accepted),
            'duplicate_count': duplicate_count,
            'items': accepted,
            'limitations': limitations,
            'elapsed_ms': int((time.monotonic() - started) * 1000),
        },
        'error': None,
    }


def main() -> None:
    mcp.run(transport='stdio')


if __name__ == '__main__':
    main()
