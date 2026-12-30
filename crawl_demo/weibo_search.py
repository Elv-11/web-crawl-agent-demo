"""Time-scoped desktop and optional AJAX search behind the social tool."""
from __future__ import annotations

import asyncio
import html
import re
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

from crawl_demo.benchmark_io import BudgetSpent, observe

CST = timezone(timedelta(hours=8))
HOUR = timedelta(hours=1)
WEB_LIMIT = 50
AJAX_LIMIT = 40


class Progress(Protocol):
    def load(self, key: tuple) -> tuple[str, list[str]] | None: ...
    def save(self, key: tuple, status: str, posts: list[dict], pages: int) -> None: ...


# Only the ingestion caller supplies a durable sink; standalone MCP returns posts.
progress: ContextVar[Progress | None] = ContextVar('weibo_progress', default=None)


def clean(raw: str) -> str:
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', raw)).split())


def post_time(text: str, now: datetime) -> datetime | None:
    local = now.astimezone(CST)
    match = re.search(r'(?:(\d{4})[年-])?(\d{1,2})[月-](\d{1,2})日?\s+(\d{1,2}):(\d\d)', text)
    if match:
        year, month, day, hour, minute = match.groups()
        return datetime(int(year or local.year), int(month), int(day), int(hour), int(minute), tzinfo=CST)
    match = re.search(r'(今天|昨天)\s*(\d{1,2}):(\d\d)', text)
    if match:
        day = local - timedelta(days=int(match[1] == '昨天'))
        return day.replace(hour=int(match[2]), minute=int(match[3]), second=0, microsecond=0)
    match = re.search(r'(\d+)\s*(分钟|小时)前', text)
    if match:
        return local - timedelta(minutes=int(match[1]) * (60 if match[2] == '小时' else 1))
    return local if '刚刚' in text else None


def post(mid, text, author, dt, likes, replies, reposts):
    return dict(platform='weibo', post_id=mid, post_uri=mid, synthetic=False,
                post_url=f'https://m.weibo.cn/detail/{mid}', author=html.unescape(author),
                text=text, post_time=dt.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z'),
                like_count=int(likes or 0), reply_count=int(replies or 0),
                repost_count=int(reposts or 0), quote_count=0)


def cards(body: str, now: datetime):
    # Pinned, ad, and media-only cards can lack the time or text node; skip
    # those instead of failing the whole page, but still reject non-result pages.
    if not any(mark in body for mark in ('<!--card-wrap-->', 'pl_feedlist_index', 'card-no-result')):
        raise ValueError('unrecognized search page')
    for card in re.split(r'<!--card-wrap-->', body)[1:]:
        def field(pattern):
            match = re.search(pattern, card, re.S)
            return match[1] if match else ''

        mid = field(r'action-type="feed_list_item"[^>]*\bmid="(\d+)"')
        if not mid:
            continue
        dt = post_time(clean(field(r'<div class="from"[^>]*>(.*?)</div>')), now)
        text = clean(field(r'node-type="feed_list_content_full"[^>]*>(.*?)</p>')
                     or field(r'node-type="feed_list_content"[^>]*>(.*?)</p>'))
        if not dt or not text:
            continue
        yield dt, post(mid, re.sub(r'\s*展开\s*c?\s*$', '', text), field(r'nick-name="([^"]*)"'), dt,
                       field(r'woo-like-count">\s*(\d+)\s*<'), field(r'comment">\s*(\d+)\s*</a>'),
                       field(r'forward">\s*(\d+)\s*</a>'))


def ajax_rows(rows):
    for row in rows:
        if row.get('isAd'):
            continue
        mid = str(row.get('mid') or row.get('idstr') or row.get('id') or '')
        dt = parsedate_to_datetime(row['created_at'])
        if not mid or not dt.tzinfo:
            raise ValueError('invalid status')
        yield dt, post(mid, row.get('text_raw') or clean(row.get('text') or ''),
                       (row.get('user') or {}).get('screen_name') or '', dt,
                       row.get('attitudes_count'), row.get('comments_count'), row.get('reposts_count'))


class StopSearch(Exception):
    pass


class Search:
    def __init__(self, client, headers, start, end, limit):
        self.client, self.headers = client, headers
        self.start, self.end, self.limit = start, end, limit
        self.posts, self.issues, self.coverage = [], [], []
        self.seen = set()
        self.sink = progress.get()
        self.requests = 0
        self.failures = 0
        self.added = 0
        self.responded = False

    async def page(self, entry, query, lo, hi, number):
        params = {'q': query, 'page': number}
        if entry == 'web':
            url = 'https://s.weibo.com/weibo'
            params.update(typeall=1, suball=1, timescope=f'custom:{lo:%Y-%m-%d-%H}:{hi:%Y-%m-%d-%H}')
        else:
            url = 'https://weibo.com/ajax/statuses/search'
        for attempt in range(3):
            if self.requests:
                await asyncio.sleep(1)
            self.requests += 1
            try:
                response = await self.client.get(url, params=params, headers=self.headers,
                                                 follow_redirects=False)
                if response.status_code in (403, 418, 429):
                    raise StopSearch('RATE_LIMITED')
                if (response.status_code == 401 or 'passport' in response.headers.get('location', '')
                        or 'Sina Visitor System' in response.text):
                    raise StopSearch('UNAUTHORIZED')
                if response.status_code != 200:
                    raise ValueError(f'status {response.status_code}')
                if entry == 'web':
                    rows = list(cards(response.text, datetime.now(CST)))
                else:
                    data = response.json()
                    if str(data.get('ok')) == '-100':
                        raise StopSearch('UNAUTHORIZED')
                    if not isinstance(data.get('statuses'), list):
                        raise ValueError('invalid azax payload')
                    rows = list(ajax_rows(data['statuses']))
            except StopSearch:
                raise
            except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
                if attempt == 2:
                    raise
                await asyncio.sleep(3 * (attempt + 1))
                continue
            break
        ids, hits = set(), []
        in_scope = False
        for dt, item in rows:
            observe(response, 'weibo:' + item['post_id'], item['text'])
            ids.add(item['post_id'])
            # A rounded boundary hour can contain a whole page outside the
            # exact interval. Keep paging until the server leaves its scope.
            if lo <= dt < hi:
                in_scope = True
            if lo <= dt < hi and self.start <= dt < self.end:
                hits.append(dict(item, matched_query=query))
        self.responded = True
        return ids, hits, in_scope

    async def window(self, entry, query, lo, hi):
        key = (entry, query, max(self.start, lo).astimezone(timezone.utc).isoformat(),
               min(self.end, hi).astimezone(timezone.utc).isoformat())
        prior = self.sink.load(key) if self.sink else None
        status, pages, batch = 'completed', 0, []
        web = entry == 'web'
        cap = WEB_LIMIT if web else AJAX_LIMIT
        if prior:
            status, ids = prior
            self.seen.update(ids)
            self.responded = True
        else:
            try:
                probe = None
                if web and hi - lo > HOUR:
                    probe = await self.page(entry, query, lo, hi, cap)
                    if probe[2]:
                        status = 'split'
                raw = set()
                if status != 'split':
                    for page in range(1, cap + 1):
                        ids, hits, in_scope = (probe if page == cap and probe is not None
                                               else await self.page(entry, query, lo, hi, page))
                        pages = page
                        if not ids or (web and not in_scope):
                            break
                        if ids <= raw:
                            status = 'REPEATED_PAGE'
                            break
                        raw.update(ids)
                        for item in hits:
                            if item['post_id'] not in self.seen:
                                self.seen.add(item['post_id'])
                                batch.append(item)
                                self.added += 1
                                # Count only posts from this call: resuming a
                                # capped window must not truncate immediately.
                                if self.added >= self.limit:
                                    raise StopSearch('TRUNCATED')
                    else:
                        status = 'PAGE_LIMIT'
            except BudgetSpent:
                status = 'BUDGET_EXHAUSTED'
            except StopSearch as exc:
                status = str(exc)
            except (httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
                status = 'PAGE_FAILED' if pages else 'UPSTREAM_ERROR'
            if self.sink:
                self.sink.save(key, status, batch, pages)
            else:
                self.posts.extend(batch)
        if status == 'split':
            mid = lo + HOUR * ((hi - lo) // HOUR // 2)
            await self.window(entry, query, lo, mid)
            await self.window(entry, query, mid, hi)
            return
        self.coverage.append(dict(entry=entry, query=query, start=key[2], end=key[3],
                                  status=status, resumed=bool(prior)))
        if status == 'completed':
            self.failures = 0
            return
        self.issues.append(status)
        if status in ('PAGE_FAILED', 'UPSTREAM_ERROR'):
            # One odd page should not discard the remaining windows; give up
            # only when failures keep repeating.
            self.failures += 1
            if self.failures >= 3:
                raise StopSearch(status)
            return
        if status != 'PAGE_LIMIT':
            raise StopSearch(status)

    async def run(self, queries, entries):
        lo = self.start.astimezone(CST).replace(minute=0, second=0, microsecond=0)
        hi = self.end.astimezone(CST).replace(minute=0, second=0, microsecond=0)
        if hi < self.end:
            hi += HOUR
        try:
            for entry in entries:
                for query in dict.fromkeys(queries):
                    for attempt in range(3):
                        try:
                            await self.window(entry, query, lo, hi)
                            break
                        except StopSearch as exc:
                            # Cool down on throttling instead of dropping the
                            # rest of the batch; resume markers stay valid.
                            if str(exc) != 'RATE_LIMITED' or attempt == 2:
                                raise
                            await asyncio.sleep(300)
        except StopSearch:
            return
