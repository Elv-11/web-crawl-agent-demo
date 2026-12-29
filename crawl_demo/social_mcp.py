"""social-discussion-mcp: social post, comment/reply, repost/quote collection and timeline.

Tools:
- `collect_social_posts`: keyword + time-window search for posts (optional inline interactions).
- `collect_post_interactions`: fetch comment/reply trees, quote-reposts, and reposters for a
  specific post or article (`bluesky`, `weibo`, `thepaper`, `x`).
- `build_social_timeline`: bucket posts by 6H / 12H / 1D without mixing platforms.
"""

from __future__ import annotations

import asyncio
import email.utils
import html
import os
import re
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Annotated, Any, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from crawl_demo.benchmark_io import BudgetSpent
from crawl_demo.weibo_search import Search
from crawl_demo.news_search_mcp import _collection_client

PLATFORM = Literal['bluesky', 'weibo', 'x']
INTERACTION_PLATFORM = Literal['bluesky', 'weibo', 'thepaper', 'x']
GRANULARITY = Literal['6H', '12H', '1D']
BINS = {'6H': 6, '12H': 12, '1D': 24}
APPVIEW = os.getenv('BSKY_APPVIEW', 'https://bsky.social')
DEFAULT_UA = (
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
    'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
)
_HTML_TAG_RE = re.compile(r'<[^>]+>')

mcp = FastMCP('social-discussion-mcp')


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def _day_buckets(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """Split [start, end) into consecutive 1-day buckets for even temporal coverage.

    Each bucket is paged independently, without a daily quota.
    """
    buckets: list[tuple[datetime, datetime]] = []
    cursor = start
    while cursor < end:
        nxt = cursor + timedelta(days=1)
        buckets.append((cursor, min(nxt, end)))
        cursor = nxt
    return buckets


def _strip_html(raw: str | None) -> str:
    if not raw:
        return ''
    return re.sub(r'\s+', ' ', html.unescape(_HTML_TAG_RE.sub(' ', raw))).strip()


def _error(code: str, message: str, retryable: bool = False) -> dict:
    return {
        'schema_version': '0.1', 'ok': False, 'data': None,
        'error': {'code': code, 'message': message, 'retryable': retryable},
    }


def _ok(data: dict) -> dict:
    return {'schema_version': '0.1', 'ok': True, 'data': data, 'error': None}


def _safe_collection(func):
    """Never expose HTTP exceptions or response bodies through MCP."""
    @wraps(func)
    async def run(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except BudgetSpent:
            raise
        except Exception:
            return _error('UPSTREAM_ERROR', 'Collection request failed', True)
    return run


def _post_result(posts: list[dict], issues: list[str], responded: bool) -> dict:
    if issues and not responded and not posts:
        code = issues[0]
        return _error(code, 'Post search failed', code != 'UNAUTHORIZED')
    return _ok({'posts': posts, 'status': 'partial' if issues else 'completed',
                'truncated': any(code in ('TRUNCATED', 'PAGE_LIMIT', 'REPEATED_PAGE') for code in issues),
                'limitations': list(dict.fromkeys(issues))})


def _fixture_posts(task_id: str, platform: str, queries: list[str], count: int) -> list[dict]:
    stamp = _now()
    posts = []
    for index in range(count):
        created = stamp - timedelta(hours=index * 6)
        posts.append({
            'post_id': f'fixture-{platform}-{index}',
            'post_uri': f'at://did:fixture/{platform}/{index}',
            'platform': platform,
            'text': f'[合成测试] {queries[index % len(queries)]} 讨论 {index + 1}，非真实舆情数据。',
            'post_time': _iso(created),
            'like_count': index,
            'reply_count': 1,
            'repost_count': 1,
            'quote_count': 0,
            'post_url': f'https://fixtures.invalid/{platform}/{index}',
            'author': 'fixture_user',
            'synthetic': True,
        })
    return posts


def _fixture_interactions(platform: str, post_ref: str, max_replies: int) -> dict:
    stamp = _now()
    replies = [
        {
            'comment_id': f'fixture-reply-{i}',
            'parent_id': post_ref,
            'depth': 1,
            'platform': platform,
            'author': f'fixture_commenter_{i}',
            'text': f'[合成测试] 针对 {post_ref} 的评论 {i + 1}，非真实舆情数据。',
            'post_time': _iso(stamp - timedelta(minutes=15 * i)),
            'like_count': max(0, 5 - i),
            'location': '',
            'synthetic': True,
        }
        for i in range(min(max_replies, 3))
    ]
    return {
        'post_ref': post_ref,
        'platform': platform,
        'replies': replies,
        'quotes': [],
        'reposted_by': [{'author': 'fixture_reposter_0', 'display_name': 'Fixture Reposter'}],
        'reply_count': len(replies),
        'quote_count': 0,
        'repost_sample_count': 1,
        'synthetic': True,
    }


def _client(use_proxy: bool = True) -> httpx.AsyncClient:
    """Only Bluesky opts into proxying. Other platforms always connect directly."""
    proxy = None
    verify = True
    if use_proxy:
        proxy = os.getenv('BSKY_HTTPS_PROXY') or os.getenv('HTTPS_PROXY') or os.getenv('https_proxy')
        verify = os.getenv('BSKY_VERIFY_TLS', '0') not in {'0', 'false', 'False'}
    return _collection_client(
        timeout=25,
        follow_redirects=False,
        headers={'User-Agent': DEFAULT_UA},
        proxy=proxy or None,
        verify=verify,
    )


async def _session(client: httpx.AsyncClient, tries: int = 3) -> str | None:
    """Create an app-password session; searchPosts rejects anonymous reads.

    Network errors are retried: one flaky proxy connection must not abort a multi-hour run."""
    handle, password = os.getenv('BSKY_HANDLE'), os.getenv('BSKY_APP_PASSWORD')
    if not handle or not password:
        return None
    for attempt in range(tries):
        try:
            response = await client.post(
                f'{APPVIEW}/xrpc/com.atproto.server.createSession',
                json={'identifier': handle, 'password': password},
            )
        except BudgetSpent:
            raise
        except httpx.HTTPError as exc:
            if attempt == tries - 1:
                if isinstance(exc, httpx.RequestError):
                    raise type(exc)('Bluesky session request failed') from None
                raise httpx.HTTPError('Bluesky session request failed') from None
            await asyncio.sleep(3 * (attempt + 1))
            continue
        except Exception:
            raise httpx.RequestError('Bluesky session request failed') from None
        if response.status_code == 429 or response.status_code >= 500:
            if attempt < tries - 1:
                await asyncio.sleep(3 * (attempt + 1))
                continue
            raise httpx.HTTPError(f'Bluesky session HTTP {response.status_code}')
        if response.status_code >= 400:
            return None
        try:
            token = response.json().get('accessJwt')
        except (ValueError, AttributeError):
            raise httpx.HTTPError('Invalid Bluesky session response') from None
        if not token:
            raise httpx.HTTPError('Missing Bluesky session token')
        return token
    return None


async def _bluesky_search(
    client: httpx.AsyncClient,
    token: str,
    query: str,
    start: datetime | None,
    end: datetime | None,
    limit: int,
    cursor: str | None,
) -> dict:
    params: dict[str, object] = {'q': query, 'limit': min(limit, 100)}
    if start:
        params['since'] = _iso(start)
    if end:
        params['until'] = _iso(end)
    if cursor:
        params['cursor'] = cursor
    response = await client.get(
        f'{APPVIEW}/xrpc/app.bsky.feed.searchPosts',
        params=params,
        headers={'Authorization': f'Bearer {token}'},
    )
    if response.status_code == 401:
        return _error('UNAUTHORIZED', 'Bluesky rejected the app password session')
    if response.status_code == 429:
        return _error('UPSTREAM_ERROR', 'Bluesky rate limited the request', True)
    if response.status_code != 200:
        return _error('UPSTREAM_ERROR', f'Bluesky HTTP {response.status_code}', response.status_code >= 500)
    from crawl_demo.benchmark_io import observe

    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get('posts'), list) or data.get('error'):
        return _error('UPSTREAM_ERROR', 'Invalid Bluesky search response', True)
    for post in data['posts']:
        observe(response, post.get('uri') or '', str((post.get('record') or {}).get('text') or ''))
    return data


def _bsky_embed_text(post: dict) -> str:
    """Text that searchPosts matches but `record.text` lacks: link-card title/description,
    the quoted post's text, and image/video alt text."""
    parts: list[str] = []

    def _walk(embed: dict | None) -> None:
        if not isinstance(embed, dict):
            return
        external = embed.get('external')
        if isinstance(external, dict):
            parts.extend([external.get('title') or '', external.get('description') or ''])
        for img in embed.get('images') or []:
            if isinstance(img, dict):
                parts.append(img.get('alt') or '')
        if embed.get('alt'):
            parts.append(embed['alt'])
        record = embed.get('record')
        if isinstance(record, dict):
            inner = record.get('record') if isinstance(record.get('record'), dict) else record
            value = inner.get('value') if isinstance(inner.get('value'), dict) else {}
            parts.append(value.get('text') or inner.get('text') or '')
            for nested in inner.get('embeds') or []:
                _walk(nested)
        _walk(embed.get('media'))

    _walk(post.get('embed'))
    seen: list[str] = []
    for part in (p.strip() for p in parts):
        if part and part not in seen:
            seen.append(part)
    return '\n'.join(seen)


def _map_bluesky(post: dict) -> dict:
    record = post.get('record') or {}
    author = post.get('author') or {}
    uri = post.get('uri') or ''
    rkey = uri.rsplit('/', 1)[-1]
    reply = record.get('reply') or {}
    parent_uri = (reply.get('parent') or {}).get('uri')
    root_uri = (reply.get('root') or {}).get('uri')
    return {
        'post_id': rkey,
        'post_uri': uri,
        'platform': 'bluesky',
        'text': record.get('text') or '',
        'post_time': record.get('createdAt') or post.get('indexedAt'),
        'like_count': post.get('likeCount') or 0,
        'reply_count': post.get('replyCount') or 0,
        'repost_count': post.get('repostCount') or 0,
        'quote_count': post.get('quoteCount') or 0,
        'post_url': f"https://bsky.app/profile/{author.get('handle')}/post/{rkey}",
        'author': author.get('handle') or '',
        'reply_parent_uri': parent_uri,
        'reply_root_uri': root_uri,
        'embed_text': _bsky_embed_text(post),
        'synthetic': False,
    }


def _flatten_bsky_replies(
    nodes: list[dict],
    parent_id: str,
    depth: int,
    out: list[dict],
    limit: int,
) -> None:
    for node in nodes:
        if len(out) >= limit:
            return
        post = node.get('post')
        if not isinstance(post, dict):
            continue
        mapped = _map_bluesky(post)
        out.append({
            'comment_id': mapped['post_id'],
            'comment_uri': mapped['post_uri'],
            'parent_id': parent_id,
            'depth': depth,
            'platform': 'bluesky',
            'author': mapped['author'],
            'text': mapped['text'],
            'post_time': mapped['post_time'],
            'like_count': mapped['like_count'],
            'repost_count': mapped['repost_count'],
            'post_url': mapped['post_url'],
            'location': '',
            'synthetic': False,
        })
        children = node.get('replies') or []
        if children and len(out) < limit:
            _flatten_bsky_replies(children, mapped['post_id'], depth + 1, out, limit)


async def _bounded_context_request(send, *args, **kwargs):
    try:
        return await send(*args, **kwargs)
    except BudgetSpent:
        # Keep any earlier replies already parsed in this operation.
        return None


async def _bluesky_interactions(
    client: httpx.AsyncClient,
    token: str,
    post_uri: str,
    max_replies: int,
    max_quotes: int,
    max_reposts: int,
) -> dict:
    from crawl_demo.benchmark_io import observe

    headers = {'Authorization': f'Bearer {token}'}
    replies: list[dict] = []
    quotes: list[dict] = []
    reposted_by: list[dict] = []
    limitations: list[str] = []

    if max_replies > 0:
        r_thread = await _bounded_context_request(client.get,
            f'{APPVIEW}/xrpc/app.bsky.feed.getPostThread',
            params={'uri': post_uri, 'depth': 4, 'parentHeight': 0},
            headers=headers,
        )
        if r_thread is None:
            limitations.append('benchmark interaction cap')
        elif r_thread.status_code == 200:
            thread = (r_thread.json() or {}).get('thread') or {}
            root_id = post_uri.rsplit('/', 1)[-1]
            _flatten_bsky_replies(thread.get('replies') or [], root_id, 1, replies, max_replies)
            for reply in replies:
                observe(r_thread, 'reply:' + reply['comment_id'], reply['text'])
        else:
            limitations.append(f'getPostThread HTTP {r_thread.status_code}')

    if max_quotes > 0:
        r_quotes = await _bounded_context_request(client.get,
            f'{APPVIEW}/xrpc/app.bsky.feed.getQuotes',
            params={'uri': post_uri, 'limit': min(max_quotes, 100)},
            headers=headers,
        )
        if r_quotes is None:
            limitations.append('benchmark interaction cap')
        elif r_quotes.status_code == 200:
            for qpost in (r_quotes.json() or {}).get('posts') or []:
                quotes.append(_map_bluesky(qpost))
                observe(r_quotes, 'quote:' + quotes[-1]['post_id'], quotes[-1]['text'])
        else:
            limitations.append(f'getQuotes HTTP {r_quotes.status_code}')

    if max_reposts > 0:
        r_reposts = await _bounded_context_request(client.get,
            f'{APPVIEW}/xrpc/app.bsky.feed.getRepostedBy',
            params={'uri': post_uri, 'limit': min(max_reposts, 100)},
            headers=headers,
        )
        if r_reposts is None:
            limitations.append('benchmark interaction cap')
        elif r_reposts.status_code == 200:
            for user in (r_reposts.json() or {}).get('repostedBy') or []:
                reposted_by.append({
                    'author': user.get('handle') or '',
                    'display_name': user.get('displayName') or '',
                    'did': user.get('did') or '',
                })
        else:
            limitations.append(f'getRepostedBy HTTP {r_reposts.status_code}')

    return {
        'post_ref': post_uri,
        'platform': 'bluesky',
        'replies': replies[:max_replies],
        'quotes': quotes[:max_quotes],
        'reposted_by': reposted_by[:max_reposts],
        'reply_count': len(replies[:max_replies]),
        'quote_count': len(quotes[:max_quotes]),
        'repost_sample_count': len(reposted_by[:max_reposts]),
        'limitations': limitations,
        'synthetic': False,
    }


async def bluesky_thread_replies(client: httpx.AsyncClient, token: str, post_uri: str, depth: int = 10) -> dict:
    """Whole reply tree of one post (getPostThread has no pagination)."""
    resp = await client.get(
        f'{APPVIEW}/xrpc/app.bsky.feed.getPostThread',
        params={'uri': post_uri, 'depth': depth, 'parentHeight': 0},
        headers={'Authorization': f'Bearer {token}'},
    )
    if resp.status_code != 200:
        return {'ok': False, 'status': resp.status_code, 'replies': []}
    replies: list[dict] = []
    thread = (resp.json() or {}).get('thread') or {}
    _flatten_bsky_replies(thread.get('replies') or [], post_uri.rsplit('/', 1)[-1], 1, replies, 100000)
    return {'ok': True, 'status': 200, 'replies': replies}


async def bluesky_quotes_page(client: httpx.AsyncClient, token: str, post_uri: str, cursor: str | None) -> dict:
    params: dict[str, object] = {'uri': post_uri, 'limit': 100}
    if cursor:
        params['cursor'] = cursor
    resp = await client.get(f'{APPVIEW}/xrpc/app.bsky.feed.getQuotes', params=params,
                            headers={'Authorization': f'Bearer {token}'})
    if resp.status_code != 200:
        return {'ok': False, 'status': resp.status_code, 'quotes': [], 'cursor': None}
    body = resp.json() or {}
    return {'ok': True, 'status': 200, 'quotes': [_map_bluesky(q) for q in body.get('posts') or []],
            'cursor': body.get('cursor')}


def _map_weibo_comment(row: dict, parent_id: str, depth: int) -> dict:
    user = row.get('user') or {}
    return {
        'comment_id': str(row.get('id') or ''),
        'parent_id': parent_id,
        'depth': depth,
        'platform': 'weibo',
        'author': user.get('screen_name') or '',
        'text': _strip_html(row.get('text')),
        'post_time': _parse_weibo_time(row.get('created_at')),
        'like_count': int(row.get('like_count') or 0),
        'location': (row.get('source') or '').replace('来自', '').strip(),
        'synthetic': False,
    }


async def weibo_comments_page(client: httpx.AsyncClient, headers: dict, mid: str,
                              max_id: int = 0, max_id_type: int = 0) -> dict:
    """One page of hot comments (~20) plus their inline sub-replies; `max_id == 0` means no more pages."""
    params: dict[str, object] = {'id': mid, 'mid': mid, 'max_id_type': max_id_type}
    if max_id:
        params['max_id'] = max_id
    resp = await client.get('https://m.weibo.cn/comments/hotflow', params=params, headers=headers)
    if resp.status_code != 200 or 'Sina Visitor System' in resp.text:
        return {'ok': False, 'status': resp.status_code, 'replies': [], 'max_id': 0, 'max_id_type': 0}
    try:
        body = resp.json() or {}
    except ValueError:
        return {'ok': False, 'status': resp.status_code, 'replies': [], 'max_id': 0, 'max_id_type': 0}
    data = body.get('data') or {}
    replies: list[dict] = []
    for row in data.get('data') or []:
        top = _map_weibo_comment(row, mid, 1)
        replies.append(top)
        for sub in row.get('comments') or []:
            if isinstance(sub, dict):
                replies.append(_map_weibo_comment(sub, top['comment_id'], 2))
    # ok=0 且没有 data：评论已全部翻完或评论区关闭
    return {'ok': True, 'status': 200, 'replies': replies,
            'max_id': int(data.get('max_id') or 0), 'max_id_type': int(data.get('max_id_type') or 0)}


async def weibo_reposts_page(client: httpx.AsyncClient, headers: dict, mid: str, page: int) -> dict:
    """One page of the repost timeline; reposts carrying text are quotes."""
    resp = await client.get('https://m.weibo.cn/api/statuses/repostTimeline',
                            params={'id': mid, 'page': page}, headers=headers)
    if resp.status_code != 200 or 'Sina Visitor System' in resp.text:
        return {'ok': False, 'status': resp.status_code, 'quotes': [], 'reposted_by': [], 'max_page': 0}
    try:
        body = resp.json() or {}
    except ValueError:
        return {'ok': False, 'status': resp.status_code, 'quotes': [], 'reposted_by': [], 'max_page': 0}
    data = body.get('data') or {}
    quotes: list[dict] = []
    reposted_by: list[dict] = []
    for row in data.get('data') or []:
        user = row.get('user') or {}
        text = _strip_html(row.get('text'))
        reposted_by.append({'author': user.get('screen_name') or '', 'post_id': str(row.get('id') or '')})
        if text and text not in ('转发微博', 'Repost'):
            quotes.append({
                'post_id': str(row.get('id') or ''), 'platform': 'weibo', 'author': user.get('screen_name') or '',
                'text': text, 'post_time': _parse_weibo_time(row.get('created_at')),
                'like_count': int(row.get('attitudes_count') or 0), 'synthetic': False,
            })
    return {'ok': True, 'status': 200, 'quotes': quotes, 'reposted_by': reposted_by,
            'max_page': int(data.get('max') or 0)}


def _map_thepaper_comment(row: dict, parent_id: str, depth: int) -> dict:
    user = row.get('userInfo') or {}
    raw_time = row.get('originCreateTime') or row.get('createTime') or ''
    post_time = raw_time
    if len(raw_time) == 19 and ' ' in raw_time:
        try:
            dt = datetime.strptime(raw_time, '%Y-%m-%d %H:%M:%S').replace(
                tzinfo=timezone(timedelta(hours=8))
            )
            post_time = _iso(dt)
        except ValueError:
            pass
    return {
        'comment_id': str(row.get('commentId') or ''),
        'parent_id': parent_id,
        'depth': depth,
        'platform': 'thepaper',
        'author': user.get('sname') or str(row.get('userId') or ''),
        'text': (row.get('content') or '').strip(),
        'post_time': post_time,
        'like_count': int(row.get('originPraiseTimes') or 0),
        'location': row.get('location') or '',
        'synthetic': False,
    }


async def _thepaper_comments(cont_id: str, max_replies: int) -> dict:
    """Fetch public news comments from ThePaper with pagination (no proxy/login needed).

    Top-level comments carry their replies inline in `commentReply`. The extra
    `foldNum` replies behind "expand N replies" are not exposed by any endpoint.
    """
    from crawl_demo.benchmark_io import observe

    replies: list[dict] = []
    seen_ids: set[str] = set()
    total_available = 0
    page_num = 1
    page_size = min(max(max_replies, 1), 20)
    limitations: list[str] = []

    async with _client(use_proxy=False) as client:
        page = 1
        while True:
            if len(replies) >= max_replies:
                break
            if page > 1:
                await asyncio.sleep(0.25)
            try:
                resp = await _bounded_context_request(client.post,
                    'https://api.thepaper.cn/comment/news/comment/talkList',
                    json={
                        'contId': str(cont_id),
                        'contType': 1,
                        'pageNum': page_num,
                        'pageSize': page_size,
                        'sortType': 1,
                    },
                    headers={'Referer': f'https://www.thepaper.cn/newsDetail_forward_{cont_id}'},
                )
                if resp is None:
                    break
                if resp.status_code != 200:
                    raise httpx.HTTPError('ThePaper comments failed')
                data = resp.json()['data']
                rows = data['list']
                if not isinstance(rows, list):
                    raise ValueError
                total_available = int(data.get('total') or total_available)
            except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
                if page == 1:
                    return _error('UPSTREAM_ERROR', 'ThePaper comments failed', True)
                limitations.append('PAGE_FAILED')
                break
            if not rows:
                break
            for row in rows:
                cid = str(row.get('commentId') or '')
                if cid:
                    observe(resp, 'reply:' + cid, str(row.get('content') or ''))
                if not cid or cid in seen_ids:
                    continue
                seen_ids.add(cid)
                replies.append(_map_thepaper_comment(
                    row, str(row.get('parentId') or '0'), 1 if not row.get('parentId') else 2
                ))
                for sub in row.get('commentReply') or []:
                    sid = str(sub.get('commentId') or '')
                    if sid:
                        observe(resp, 'reply:' + sid, str(sub.get('content') or ''))
                    if not sid or sid in seen_ids:
                        continue
                    seen_ids.add(sid)
                    replies.append(_map_thepaper_comment(sub, cid, 2))
                if len(replies) >= max_replies:
                    break
            if not data.get('hasNext'):
                break
            page_num = int(data.get('nextPageNum') or (page_num + 1))
            page += 1

    return _ok({
        'post_ref': str(cont_id),
        'platform': 'thepaper',
        'status': 'partial' if limitations else 'completed',
        'limitations': limitations,
        'replies': replies,
        'quotes': [],
        'reposted_by': [],
        'reply_count': len(replies),
        'total_available': total_available or len(replies),
        'quote_count': 0,
        'repost_sample_count': 0,
        'synthetic': False,
    })


async def _weibo_long_text(client: httpx.AsyncClient, mid: str, headers: dict) -> str | None:
    """Search results cut long posts at ~140 chars ending in "全文"; fetch the untruncated text."""
    resp = await client.get('https://m.weibo.cn/statuses/extend', params={'id': mid}, headers=headers)
    if resp.status_code != 200 or 'Sina Visitor System' in resp.text:
        return None
    try:
        data = (resp.json() or {}).get('data') or {}
    except ValueError:
        return None
    text = _strip_html(data.get('longTextContent'))
    return text or None


def _parse_weibo_time(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
        return _iso(dt)
    except (TypeError, ValueError):
        return raw


async def _weibo_search(queries, start, end, max_posts, *, historical=True):
    mode = os.getenv('WEIBO_SEARCH_MODE', 'auto').strip().lower()
    if mode == 'auto':
        mode = 'web' if historical else 'mobile'
    if mode == 'mobile':
        return await _weibo_mobile(queries, start, end, max_posts)
    if mode not in ('web', 'ajax', 'web+ajax'):
        return _error('INVALID_ARGUMENT', 'Invalid WEIBO_SEARCH_MODE')
    cookie = os.getenv('WEIBO_COOKIE', '').strip()
    if not cookie:
        return _error('UNAUTHORIZED', 'Set WEIBO_COOKIE for Weibo search')
    async with _client(use_proxy=False) as client:
        search = Search(client, {'User-Agent': DEFAULT_UA, 'Cookie': cookie}, start, end, max_posts)
        await search.run(queries, mode.split('+'))
    result = _post_result(search.posts, search.issues, search.responded)
    if result['ok']:
        result['data']['coverage'] = search.coverage
    return result


async def _weibo_mobile(
    queries: list[str],
    start: datetime,
    end: datetime,
    max_posts: int,
) -> dict:
    cookie = os.getenv('WEIBO_COOKIE', '').strip()
    if not cookie:
        return _error('UNAUTHORIZED', 'set WEIBO_COOKIE to enable real Weibo search and comments')

    headers = {
        'User-Agent': DEFAULT_UA,
        'Referer': 'https://m.weibo.cn/',
        'Cookie': cookie,
        'X-Requested-With': 'XMLHttpRequest',
    }
    posts: list[dict] = []
    seen_ids: set[str] = set()

    from crawl_demo.benchmark_io import observe

    raw_seen: set[str] = set()
    issues: list[str] = []
    responded = False

    def _parse_page(response: httpx.Response) -> tuple[dict, list[str], datetime | None, bool]:
        body = response.json() or {}
        if body.get('ok') in (-100, '-100'):
            raise PermissionError('weibo login required')
        data = body.get('data') or {}
        if body.get('ok') in (0, '0') and any(
            word in str(body.get('msg') or '') for word in ('暂无', '没有更多', '没有找到', '未找到', '无结果', '还没有内容')
        ):
            return {}, [], None, False
        if body.get('ok', 1) not in (1, '1') or not isinstance(data.get('cards'), list):
            raise ValueError
        page_ids: list[str] = []
        newest: datetime | None = None
        for card in data.get('cards') or []:
            subcards = card.get('card_group') or [card]
            for sub in subcards:
                mblog = sub.get('mblog')
                if not isinstance(mblog, dict):
                    continue
                mid = str(mblog.get('id') or mblog.get('mid') or '')
                observe(response, f'weibo:{mid}' if mid else '', str(mblog.get('text') or ''))
                if not mid:
                    continue
                page_ids.append(mid)
                post_time = _parse_weibo_time(mblog.get('created_at'))
                dt = _parse(post_time)
                if dt is not None and (newest is None or dt > newest):
                    newest = dt
                if mid in seen_ids:
                    continue
                if dt is not None and (dt < start or dt >= end):
                    continue
                seen_ids.add(mid)
                user = mblog.get('user') or {}
                posts.append({
                    'post_id': mid,
                    'post_uri': mid,
                    'platform': 'weibo',
                    'text': _strip_html(mblog.get('text')),
                    'post_time': post_time,
                    'like_count': int(mblog.get('attitudes_count') or 0),
                    'reply_count': int(mblog.get('comments_count') or 0),
                    'repost_count': int(mblog.get('reposts_count') or 0),
                    'quote_count': 0,
                    'post_url': f'https://m.weibo.cn/detail/{mid}',
                    'author': user.get('screen_name') or '',
                    'matched_query': query,
                    'is_long_text': bool(mblog.get('isLongText')),
                    'synthetic': False,
                })
                if len(posts) >= max_posts:
                    return data.get('cardlistInfo') or {}, page_ids, newest, False
        repeated = bool(page_ids) and all(mid in raw_seen for mid in page_ids)
        raw_seen.update(page_ids)
        return data.get('cardlistInfo') or {}, page_ids, newest, repeated

    async with _client(use_proxy=False) as client:
        for query in [q.strip() for q in queries if q.strip()][:8]:
            if len(posts) >= max_posts:
                break
            session: dict = {}
            page = 1
            raw_seen.clear()
            while page <= 200:
                if len(posts) >= max_posts:
                    break
                params = {
                    'containerid': f'100103type=1&q={query}',
                    'page_type': 'searchall',
                    'page': page,
                }
                params.update(session)
                try:
                    resp = await client.get('https://m.weibo.cn/api/container/getIndex', params=params, headers=headers)
                    if resp.status_code in (418, 429):
                        return _post_result(posts, issues + ['RATE_LIMITED'], responded)
                    if (resp.status_code in (401, 403) or 'Sina Visitor System' in resp.text
                            or (300 <= resp.status_code < 400 and 'passport' in resp.headers.get('location', ''))):
                        raise PermissionError
                    if resp.status_code != 200:
                        raise httpx.HTTPError('Weibo search failed')
                    info, page_ids, newest, repeated = _parse_page(resp)
                    responded = True
                except BudgetSpent:
                    return _post_result(posts, issues + ['BUDGET_EXHAUSTED'], responded)
                except PermissionError:
                    issues.append('UNAUTHORIZED')
                    return _post_result(posts, issues, responded)
                except Exception:
                    issues.append('PAGE_FAILED' if page > 1 else 'UPSTREAM_ERROR')
                    break
                session = {}
                if info.get('search_ssid'):
                    session['search_ssid'] = info['search_ssid']
                if info.get('search_vsid'):
                    session['search_vsid'] = info['search_vsid']
                # 翻页到没有新帖子（分页耗尽 / 重复页）为止；某页全是时间窗外的帖子不算结束，
                # 因为搜索接口按时间倒序返回，要一直翻到窗口开始之前。
                if not page_ids or len(posts) >= max_posts:
                    break
                if newest is not None and newest < start:
                    break
                if repeated:
                    issues.append('REPEATED_PAGE')
                    break
                if page == 200:
                    issues.append('PAGE_LIMIT')
                    break
                page += 1
                await asyncio.sleep(0.3)
        for post in posts[:max_posts]:
            if post.pop('is_long_text', False):
                try:
                    post['full_text'] = await _weibo_long_text(client, post['post_id'], headers) or ''
                except BudgetSpent:
                    break
                except Exception:
                    post['full_text'] = ''
                await asyncio.sleep(0.3)
    if len(posts) >= max_posts:
        issues.append('TRUNCATED')
    return _post_result(posts, issues, responded)


async def _weibo_interactions(mid: str, max_replies: int, max_reposts: int) -> dict:
    from crawl_demo.benchmark_io import observe

    cookie = os.getenv('WEIBO_COOKIE', '').strip()
    if not cookie:
        return _error('UNAUTHORIZED', 'set WEIBO_COOKIE to fetch Weibo comments and reposts')
    headers = {
        'User-Agent': DEFAULT_UA,
        'Referer': f'https://m.weibo.cn/detail/{mid}',
        'Cookie': cookie,
        'X-Requested-With': 'XMLHttpRequest',
    }
    replies: list[dict] = []
    quotes: list[dict] = []
    reposted_by: list[dict] = []
    limitations: list[str] = []

    async with _client(use_proxy=False) as client:
        if max_replies > 0:
            r_c = await _bounded_context_request(client.get,
                'https://m.weibo.cn/comments/hotflow',
                params={'id': mid, 'mid': mid, 'max_id_type': 0},
                headers=headers,
            )
            if r_c is None:
                limitations.append('benchmark interaction cap')
            elif r_c.status_code == 200 and 'Sina Visitor System' not in r_c.text:
                rows = ((r_c.json() or {}).get('data') or {}).get('data') or []
                for row in rows:
                    if row.get('id'):
                        observe(r_c, 'reply:' + str(row['id']), _strip_html(row.get('text')))
                    user = row.get('user') or {}
                    replies.append({
                        'comment_id': str(row.get('id') or ''),
                        'parent_id': mid,
                        'depth': 1,
                        'platform': 'weibo',
                        'author': user.get('screen_name') or '',
                        'text': _strip_html(row.get('text')),
                        'post_time': _parse_weibo_time(row.get('created_at')),
                        'like_count': int(row.get('like_count') or 0),
                        'location': (row.get('source') or '').replace('来自', '').strip(),
                        'synthetic': False,
                    })
            else:
                limitations.append(f'weibo hotflow HTTP {r_c.status_code}')

        if max_reposts > 0:
            r_r = await _bounded_context_request(client.get,
                'https://m.weibo.cn/api/statuses/repostTimeline',
                params={'id': mid, 'page': 1},
                headers=headers,
            )
            if r_r is None:
                limitations.append('benchmark interaction cap')
            elif r_r.status_code == 200 and 'Sina Visitor System' not in r_r.text:
                body_r = r_r.json() or {}
                if body_r.get('ok') == -100:
                    limitations.append('weibo repostTimeline requires logged-in cookie (MLOGIN=1)')
                rows = (body_r.get('data') or {}).get('data') or []
                for row in rows:
                    user = row.get('user') or {}
                    text = _strip_html(row.get('text'))
                    reposted_by.append({'author': user.get('screen_name') or '', 'post_id': str(row.get('id') or '')})
                    if text and text not in ('转发微博', 'Repost'):
                        if row.get('id'):
                            observe(r_r, 'quote:' + str(row['id']), text)
                        quotes.append({
                            'post_id': str(row.get('id') or ''),
                            'platform': 'weibo',
                            'author': user.get('screen_name') or '',
                            'text': text,
                            'post_time': _parse_weibo_time(row.get('created_at')),
                            'like_count': int(row.get('attitudes_count') or 0),
                            'synthetic': False,
                        })
            else:
                limitations.append(f'weibo repostTimeline HTTP {r_r.status_code}')

    return _ok({
        'post_ref': mid,
        'platform': 'weibo',
        'replies': replies,
        'quotes': quotes,
        'reposted_by': reposted_by,
        'reply_count': len(replies),
        'quote_count': len(quotes),
        'repost_sample_count': len(reposted_by),
        'limitations': limitations,
        'synthetic': False,
    })


def _bin_key(moment: datetime, hours: int) -> datetime:
    floored = (moment.hour // hours) * hours
    return moment.replace(hour=floored, minute=0, second=0, microsecond=0)


def _timeline(posts: list[dict], start: datetime, end: datetime, granularity: str) -> list[dict]:
    hours = BINS[granularity]
    cursor = _bin_key(start, hours)
    buckets: dict[datetime, dict] = {}
    while cursor < end:
        buckets[cursor] = {
            'time': _iso(cursor), 'posts': 0, 'replies': 0,
            'likes': 0, 'reposts': 0, 'quotes': 0,
        }
        cursor += timedelta(hours=hours)
    for post in posts:
        raw = post.get('post_time')
        moment = _parse(raw) if raw else None
        if moment is None:
            continue
        key = _bin_key(moment, hours)
        bucket = buckets.get(key)
        if bucket is None:
            continue
        bucket['posts'] += 1
        bucket['replies'] += post.get('reply_count') or 0
        bucket['likes'] += post.get('like_count') or 0
        bucket['reposts'] += post.get('repost_count') or 0
        bucket['quotes'] += post.get('quote_count') or 0
    return [buckets[key] for key in sorted(buckets)]


@mcp.tool()
@_safe_collection
async def collect_social_posts(
    task_id: Annotated[str, Field(min_length=1, max_length=128)],
    platform: Annotated[str, Field(pattern='^(bluesky|weibo|x)$')],
    queries: Annotated[list[str], Field(min_length=1, max_length=8)],
    start: Annotated[str | None, Field(max_length=64)] = None,
    end: Annotated[str | None, Field(max_length=64)] = None,
    max_posts: Annotated[int, Field(ge=1, le=100000)] = 50,
    include_interactions: Annotated[bool, Field(description='true 时自动为热门主帖拉取评论和转发/引用')] = False,
    max_replies_per_post: Annotated[int, Field(ge=0, le=1000)] = 200,
    max_quotes_per_post: Annotated[int, Field(ge=0, le=200)] = 50,
    synthetic: Annotated[bool, Field(description='true 时使用合成数据，仅用于联调')] = False,
) -> dict:
    """Collect public social posts for a topic; optionally enrich top posts with replies/reposts."""
    try:
        window_end = _parse(end) or _now()
        window_start = _parse(start) or (window_end - timedelta(hours=48))
    except ValueError:
        return _error('INVALID_ARGUMENT', 'invalid ISO-8601 timestamp')
    if window_start >= window_end:
        return _error('INVALID_ARGUMENT', 'start must be before end')
    clean_queries = [q.strip() for q in queries if q.strip()]
    if not 1 <= len(clean_queries) <= 8 or not 1 <= max_posts <= 100000:
        return _error('INVALID_ARGUMENT', 'expected 1–8 queries and max_posts between 1 and 100000')

    if synthetic:
        posts = _fixture_posts(task_id, platform, queries, min(max_posts, 5))
        if include_interactions:
            for post in posts[:3]:
                post['interactions'] = _fixture_interactions(platform, post['post_uri'], max_replies_per_post)
        return _ok({
            'task_id': task_id, 'platform': platform, 'posts': posts,
            'count': len(posts), 'synthetic': True, 'limitations': ['合成数据，不代表真实舆情。'],
        })

    if platform == 'weibo':
        wb = await _weibo_search(clean_queries, window_start, window_end, max_posts,
                                 historical=bool(start or end))
        if not wb.get('ok'):
            return wb
        collected = wb['data']['posts']
        blocked = {'UNAUTHORIZED', 'RATE_LIMITED', 'BUDGET_EXHAUSTED'}
        if include_interactions and not blocked.intersection(wb['data']['limitations']):
            top_posts = sorted(collected, key=lambda p: (p.get('reply_count', 0) + p.get('repost_count', 0)), reverse=True)[:10]
            for post in top_posts:
                try:
                    inter = await _weibo_interactions(post['post_id'], max_replies_per_post, max_quotes_per_post)
                except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                    continue
                if inter.get('ok'):
                    post['interactions'] = inter['data']
        return _ok({
            **wb['data'], 'task_id': task_id, 'platform': 'weibo',
            'count': len(collected), 'synthetic': False,
        })

    if platform != 'bluesky':
        return _error('UNAUTHORIZED', 'Unsupported social platform')

    collected: list[dict] = []
    limitations: list[str] = []
    seen_ids: set[str] = set()
    responded = False
    from crawl_demo.benchmark_io import day_order

    day_buckets = day_order(_day_buckets(window_start, window_end))
    async with _client(use_proxy=True) as client:
        token = await _session(client)
        if token is None:
            return _error('UNAUTHORIZED', 'set BSKY_HANDLE and BSKY_APP_PASSWORD')
        exhausted = False
        for query in clean_queries:
            if exhausted or len(collected) >= max_posts:
                break
            for day_start, day_end in day_buckets:
                if exhausted or len(collected) >= max_posts:
                    break
                cursor: str | None = None
                cursors: set[str] = set()
                # 每一天都翻页到耗尽（cursor 空），不设每日配额，把量打满。
                while True:
                    try:
                        result = await _bluesky_search(client, token, query, day_start, day_end, 100, cursor)
                        if result.get('error'):
                            err = result['error']
                            if err.get('code') == 'UNAUTHORIZED':
                                limitations.append('UNAUTHORIZED')
                                exhausted = True
                            else:
                                limitations.append('PAGE_FAILED' if cursor else 'UPSTREAM_ERROR')
                                if err.get('retryable'):
                                    await asyncio.sleep(1.0)
                            break
                        posts = result['posts']
                        if not isinstance(posts, list):
                            raise ValueError
                        mapped_posts = [_map_bluesky(post) for post in posts]
                        if any(not post['post_id'] for post in mapped_posts):
                            raise ValueError
                        responded = True
                    except BudgetSpent:
                        exhausted = True
                        break
                    except Exception:
                        limitations.append('PAGE_FAILED' if cursor else 'UPSTREAM_ERROR')
                        break
                    for mapped in mapped_posts:
                        if mapped['post_id'] in seen_ids:
                            continue
                        seen_ids.add(mapped['post_id'])
                        mapped['matched_query'] = query
                        collected.append(mapped)
                        if len(collected) >= max_posts:
                            break
                    cursor = result.get('cursor')
                    # A duplicate-only page can precede fresh posts for overlapping queries.
                    if len(collected) >= max_posts or not cursor:
                        break
                    if not isinstance(cursor, str) or cursor in cursors:
                        limitations.append('REPEATED_PAGE')
                        break
                    cursors.add(cursor)

        if len(collected) >= max_posts:
            limitations.append('TRUNCATED')
        if include_interactions and collected:
            top_posts = sorted(
                collected,
                key=lambda p: (p.get('reply_count', 0) + p.get('repost_count', 0) + p.get('quote_count', 0)),
                reverse=True,
            )[:10]
            for post in top_posts:
                if post.get('post_uri'):
                    try:
                        post['interactions'] = await _bluesky_interactions(
                            client, token, post['post_uri'], max_replies_per_post, max_quotes_per_post, 10
                        )
                    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                        continue

    result = _post_result(collected, limitations, responded)
    if result['ok']:
        result['data'].update(task_id=task_id, platform=platform, count=len(collected), synthetic=False)
    return result


@mcp.tool()
@_safe_collection
async def collect_post_interactions(
    task_id: Annotated[str, Field(min_length=1, max_length=128)],
    platform: Annotated[str, Field(pattern='^(bluesky|weibo|thepaper|x)$')],
    post_ref: Annotated[str, Field(min_length=1, max_length=512, description='Bluesky at:// URI, Weibo mid, or ThePaper contId')],
    max_replies: Annotated[int, Field(ge=0, le=1000)] = 200,
    max_quotes: Annotated[int, Field(ge=0, le=200)] = 100,
    max_reposts: Annotated[int, Field(ge=0, le=1000)] = 200,
    synthetic: Annotated[bool, Field(description='true 时使用合成数据，仅用于联调')] = False,
) -> dict:
    """Fetch comments/replies, quote-reposts, and reposters for one post or news article."""
    if synthetic:
        return _ok({'task_id': task_id, **_fixture_interactions(platform, post_ref, max_replies)})

    if platform == 'thepaper':
        res = await _thepaper_comments(post_ref, max_replies)
        if res.get('ok'):
            res['data']['task_id'] = task_id
        return res

    if platform == 'weibo':
        res = await _weibo_interactions(post_ref, max_replies, max_reposts)
        if res.get('ok'):
            res['data']['task_id'] = task_id
        return res

    if platform == 'bluesky':
        async with _client(use_proxy=True) as client:
            token = await _session(client)
            if token is None:
                return _error('UNAUTHORIZED', 'set BSKY_HANDLE and BSKY_APP_PASSWORD')
            data = await _bluesky_interactions(client, token, post_ref, max_replies, max_quotes, max_reposts)
            return _ok({'task_id': task_id, **data})

    return _error('UNAUTHORIZED', 'Unsupported interaction platform')


@mcp.tool()
async def build_social_timeline(
    task_id: Annotated[str, Field(min_length=1, max_length=128)],
    platform: Annotated[str, Field(pattern='^(bluesky|weibo|x)$')],
    start: Annotated[str, Field(max_length=64)],
    end: Annotated[str, Field(max_length=64)],
    granularity: Annotated[str, Field(pattern='^(6H|12H|1D)$')] = '1D',
    posts: Annotated[list[dict], Field(max_length=100)] = [],
) -> dict:
    """Build a discussion timeline from collected posts; platforms never mix."""
    window_start, window_end = _parse(start), _parse(end)
    if window_start is None or window_end is None or window_start >= window_end:
        return _error('INVALID_ARGUMENT', 'start and end must define a valid window')
    return _ok({
        'task_id': task_id, 'platform': platform, 'granularity': granularity,
        'window': {'start': _iso(window_start), 'end': _iso(window_end)},
        'bins': _timeline(posts, window_start, window_end, granularity),
    })


if __name__ == '__main__':
    mcp.run(transport=os.getenv('MCP_TRANSPORT', 'stdio'))
