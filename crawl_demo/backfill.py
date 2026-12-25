"""Backfill post text that the original collection did not keep.

- bluesky: `embed_text` (link-card title/description, quoted post text, image alt) via
  `app.bsky.feed.getPosts`, 25 posts per request. searchPosts matches on these
  fields, so without them a post like "READ THIS PLS <link>" looks off-topic.
- weibo: `full_text` for posts whose search-result text was truncated ("...全文"),
  via `m.weibo.cn/statuses/extend`.

Resumable: only rows still empty are fetched (bluesky additionally from `--after-id`).
Bluesky needs HTTPS_PROXY + `.env.social`; weibo needs WEIBO_COOKIE.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from dotenv import load_dotenv

from crawl_demo import social_mcp
from crawl_demo.benchmark_io import BudgetSpent
from crawl_demo.storage import CorpusStore, TimeWindow

BATCH = 25


async def backfill_bluesky(store: CorpusStore, topic: str, after_id: int, concurrency: int,
                           *, window: TimeWindow | None = None) -> dict:
    rows = [r for r in store.conn.execute(
        "SELECT id, post_id, post_uri, post_time FROM social_posts WHERE topic = ? AND platform = 'bluesky' "
        "AND embed_text = '' AND embed_checked = 0 AND post_uri != '' AND id > ? ORDER BY id",
        (topic, after_id),
    ) if window is None or window.timestamp(r['post_time'])]
    batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    stats = {'candidates': len(rows), 'requests': 0, 'with_embed': 0, 'errors': 0, 'last_id': after_id,
             'filled': 0, 'empty': 0, 'failed': 0, 'missing': 0}
    if not rows:
        return stats
    sem = asyncio.Semaphore(concurrency)
    async with social_mcp._client(use_proxy=True) as client:
        token = await social_mcp._session(client)
        if not token:
            raise SystemExit('Bluesky session failed: load .env.social and set HTTPS_PROXY')

        async def fetch(batch: list) -> dict[str, str]:
            async with sem:
                for attempt in range(4):
                    resp = await client.get(
                        f'{social_mcp.APPVIEW}/xrpc/app.bsky.feed.getPosts',
                        params={'uris': [r['post_uri'] for r in batch]},
                        headers={'Authorization': f'Bearer {token}'},
                    )
                    if attempt < 3 and (resp.status_code == 429 or resp.status_code >= 500):
                        await asyncio.sleep(2 ** attempt * 5)
                        continue
                    break
                if resp.status_code != 200:
                    raise RuntimeError('getPosts failed')
                posts = resp.json()['posts']
                if not isinstance(posts, list):
                    raise ValueError('invalid getPosts response')
                return {post['uri']: social_mcp._bsky_embed_text(post) for post in posts}

        for i in range(0, len(batches), concurrency * 4):
            chunk = batches[i:i + concurrency * 4]
            results = await asyncio.gather(*(fetch(b) for b in chunk), return_exceptions=True)
            for batch, res in zip(chunk, results):
                stats['requests'] += 1
                if isinstance(res, (asyncio.CancelledError, BudgetSpent)):
                    raise res
                if isinstance(res, Exception):
                    stats['errors'] += 1
                    stats['failed'] += len(batch)
                    continue
                found = {r['post_id']: res[r['post_uri']] for r in batch if r['post_uri'] in res}
                updates = {pid: {'embed_text': text} for pid, text in found.items() if text}
                stats['missing'] += len(batch) - len(found)
                stats['empty'] += len(found) - len(updates)
                stats['filled'] += store.set_post_texts('bluesky', updates, checked_embeds=tuple(found))
                stats['with_embed'] = stats['filled']
            stats['last_id'] = chunk[-1][-1]['id']
            if window is None:
                print(f"[bluesky] {stats['requests']}/{len(batches)} requests, with_embed={stats['with_embed']}, "
                      f"errors={stats['errors']}, last_id={stats['last_id']}", flush=True)
    return stats


async def backfill_weibo(store: CorpusStore, topic: str, delay: float, *, window: TimeWindow | None = None) -> dict:
    rows = [r for r in store.conn.execute(
        "SELECT post_id, post_time, text, raw_json FROM social_posts WHERE topic = ? AND platform = 'weibo' "
        "AND full_text = '' AND (rtrim(text) LIKE '%全文' OR raw_json LIKE '%\"is_long_text\"%') ORDER BY id",
        (topic,),
    ) if (window is None or window.timestamp(r['post_time']))
        and (r['text'].rstrip().endswith('全文') or json.loads(r['raw_json']).get('is_long_text'))]
    stats = {'candidates': len(rows), 'filled': 0, 'failed': 0, 'empty': 0}
    if not rows:
        return stats
    cookie = os.getenv('WEIBO_COOKIE', '').strip()
    if not cookie:
        raise SystemExit('set WEIBO_COOKIE')
    headers = {'User-Agent': social_mcp.DEFAULT_UA, 'Referer': 'https://m.weibo.cn/', 'Cookie': cookie,
               'X-Requested-With': 'XMLHttpRequest'}
    consecutive_fail = 0
    async with social_mcp._client(use_proxy=False) as client:
        for n, row in enumerate(rows, 1):
            try:
                text = await social_mcp._weibo_long_text(client, row['post_id'], headers)
            except BudgetSpent:
                raise
            except Exception:
                text = None
            if text:
                store.set_post_texts('weibo', {row['post_id']: {'full_text': text}})
                stats['filled'] += 1
                consecutive_fail = 0
            else:
                stats['failed'] += 1
                consecutive_fail += 1
                if consecutive_fail >= 20:
                    if window is None:
                        print('[weibo] 20 consecutive failures, likely rate limited; stopping (rerun to resume)')
                    break
            if window is None and n % 100 == 0:
                print(f"[weibo] {n}/{len(rows)} filled={stats['filled']} failed={stats['failed']}", flush=True)
            await asyncio.sleep(delay)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description='回填主帖缺失的文本（Bluesky 卡片/引用/alt，微博长文全文）')
    parser.add_argument('--platform', choices=['bluesky', 'weibo'], required=True)
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    parser.add_argument('--after-id', type=int, default=0)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--delay', type=float, default=0.4)
    args = parser.parse_args()
    load_dotenv()
    started = time.time()
    with CorpusStore(args.db) as store:
        if args.platform == 'bluesky':
            stats = asyncio.run(backfill_bluesky(store, args.topic, args.after_id, args.concurrency))
        else:
            stats = asyncio.run(backfill_weibo(store, args.topic, args.delay))
    print({**stats, 'elapsed_s': round(time.time() - started)})


if __name__ == '__main__':
    main()
