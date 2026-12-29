"""Local SQLite corpus store for stable, incremental topic data collection.

Tables:
- `crawl_runs`: audit log for each collection call / round.
- `news_articles`: deduplicated news articles (by normalized URL and full-text hash).
- `social_posts`: deduplicated social posts (by platform + post_id).
- `interactions`: deduplicated replies, quote-reposts, and reposters linked to a post/article.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


class TimeWindow:
    """UTC [start, end), with the same naive-UTC convention as chain._load_docs."""

    def __init__(self, start: str, end: str) -> None:
        self.start = self._utc(start)
        self.end = self._utc(end)
        if self.start >= self.end:
            raise ValueError('start must be before end')

    @staticmethod
    def _utc(value: str) -> datetime:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return dt.replace(tzinfo=dt.tzinfo or timezone.utc).astimezone(timezone.utc)

    def timestamp(self, value: str | None) -> str | None:
        if not isinstance(value, str):
            return None
        try:
            dt = self._utc(value)
        except (ValueError, OverflowError):
            return None
        if self.start <= dt < self.end:
            return dt.isoformat().replace('+00:00', 'Z')
        return None


def normalize_url(url: str) -> str:
    return (url or '').split('#')[0].rstrip('/').lower()


def content_hash(text: str) -> str:
    cleaned = (text or '').strip()
    return hashlib.sha256(cleaned.encode('utf-8')).hexdigest() if cleaned else ''


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS crawl_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    round_no INTEGER NOT NULL DEFAULT 1,
    tool TEXT NOT NULL,
    query TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    window_start TEXT,
    window_end TEXT,
    status TEXT NOT NULL,
    fetched_count INTEGER NOT NULL DEFAULT 0,
    inserted_count INTEGER NOT NULL DEFAULT 0,
    duplicate_count INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS news_articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    article_url_norm TEXT NOT NULL UNIQUE,
    article_url TEXT NOT NULL,
    article_id TEXT DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    content_scope TEXT NOT NULL DEFAULT 'snippet',
    source_name TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT '',
    published_at TEXT,
    collected_at TEXT NOT NULL,
    comment_count INTEGER NOT NULL DEFAULT 0,
    matched_query TEXT NOT NULL DEFAULT '',
    round_no INTEGER NOT NULL DEFAULT 1,
    reprint_of INTEGER,
    raw_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_news_topic_pub ON news_articles(topic, published_at);
CREATE INDEX IF NOT EXISTS idx_news_content_hash ON news_articles(content_hash);
CREATE INDEX IF NOT EXISTS idx_news_source_type ON news_articles(source_type, article_id);
CREATE INDEX IF NOT EXISTS idx_news_article_id ON news_articles(article_id);

CREATE TABLE IF NOT EXISTS weibo_windows (
    topic TEXT NOT NULL, round_no INTEGER NOT NULL, batch TEXT NOT NULL,
    entry TEXT NOT NULL, query TEXT NOT NULL, window_start TEXT NOT NULL, window_end TEXT NOT NULL,
    status TEXT NOT NULL, pages INTEGER NOT NULL, post_ids TEXT NOT NULL,
    PRIMARY KEY(topic, round_no, batch, entry, query, window_start, window_end)
);

CREATE TABLE IF NOT EXISTS social_posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    platform TEXT NOT NULL,
    post_id TEXT NOT NULL,
    post_uri TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    post_time TEXT,
    like_count INTEGER NOT NULL DEFAULT 0,
    reply_count INTEGER NOT NULL DEFAULT 0,
    repost_count INTEGER NOT NULL DEFAULT 0,
    quote_count INTEGER NOT NULL DEFAULT 0,
    post_url TEXT NOT NULL DEFAULT '',
    matched_query TEXT NOT NULL DEFAULT '',
    round_no INTEGER NOT NULL DEFAULT 1,
    collected_at TEXT NOT NULL,
    raw_json TEXT NOT NULL DEFAULT '{}',
    full_text TEXT NOT NULL DEFAULT '',
    embed_text TEXT NOT NULL DEFAULT '',
    embed_checked INTEGER NOT NULL DEFAULT 0,
    UNIQUE(platform, post_id)
);

CREATE INDEX IF NOT EXISTS idx_social_topic_time ON social_posts(topic, post_time);

CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    platform TEXT NOT NULL,
    interaction_type TEXT NOT NULL,
    interaction_id TEXT NOT NULL,
    post_ref TEXT NOT NULL,
    parent_id TEXT NOT NULL DEFAULT '',
    depth INTEGER NOT NULL DEFAULT 1,
    author TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    post_time TEXT,
    like_count INTEGER NOT NULL DEFAULT 0,
    location TEXT NOT NULL DEFAULT '',
    collected_at TEXT NOT NULL,
    raw_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(platform, interaction_type, interaction_id)
);

CREATE INDEX IF NOT EXISTS idx_inter_topic_ref ON interactions(topic, platform, post_ref);
CREATE INDEX IF NOT EXISTS idx_inter_time ON interactions(post_time);

CREATE TABLE IF NOT EXISTS quality_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    target_table TEXT NOT NULL,
    target_id INTEGER NOT NULL,
    info_score REAL NOT NULL,
    rel_score REAL NOT NULL,
    label TEXT NOT NULL,
    reasons TEXT NOT NULL DEFAULT '[]',
    scorer_version TEXT NOT NULL,
    scored_at TEXT NOT NULL,
    UNIQUE(target_table, target_id, scorer_version)
);

CREATE INDEX IF NOT EXISTS idx_quality_topic_label ON quality_scores(topic, scorer_version, label);

-- LLM 从每篇文档抽出的事件提及（解释层缓存，可随 extractor_version 重算）
CREATE TABLE IF NOT EXISTS event_mentions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    extractor_version TEXT NOT NULL,
    doc_ref TEXT NOT NULL,
    label TEXT NOT NULL,
    event_date TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_event_mentions_topic ON event_mentions(topic, extractor_version);
CREATE TABLE IF NOT EXISTS event_docs_done (
    topic TEXT NOT NULL,
    extractor_version TEXT NOT NULL,
    doc_ref TEXT NOT NULL,
    PRIMARY KEY (topic, extractor_version, doc_ref)
);
"""


class CorpusStore:
    def __init__(self, db_path: str | Path = 'data/corpus.db') -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after the initial schema to existing databases."""
        cols = {row[1] for row in self.conn.execute('PRAGMA table_info(news_articles)')}
        if 'reprint_of' not in cols:
            self.conn.execute('ALTER TABLE news_articles ADD COLUMN reprint_of INTEGER')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_news_reprint_of ON news_articles(reprint_of)')
        post_cols = {row[1] for row in self.conn.execute('PRAGMA table_info(social_posts)')}
        for col in ('full_text', 'embed_text'):
            if col not in post_cols:
                self.conn.execute(f"ALTER TABLE social_posts ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
        if 'embed_checked' not in post_cols:
            self.conn.execute('ALTER TABLE social_posts ADD COLUMN embed_checked INTEGER NOT NULL DEFAULT 0')

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> 'CorpusStore':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def log_run(
        self,
        *,
        topic: str,
        round_no: int,
        tool: str,
        query: str,
        source: str,
        window_start: str | None,
        window_end: str | None,
        status: str,
        fetched_count: int,
        inserted_count: int,
        duplicate_count: int,
        elapsed_ms: int,
        error: str | None = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO crawl_runs (
                topic, round_no, tool, query, source, window_start, window_end,
                status, fetched_count, inserted_count, duplicate_count,
                elapsed_ms, error, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                topic, round_no, tool, query, source, window_start, window_end,
                status, fetched_count, inserted_count, duplicate_count,
                elapsed_ms, error, _now_iso(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def upsert_news(
        self,
        topic: str,
        items: list[dict[str, Any]],
        round_no: int = 1,
        *,
        upgrade_body: bool = False,
    ) -> tuple[int, int, int]:
        inserted = 0
        duplicates = 0
        reprints = 0
        for item in items:
            url = item.get('article_url') or ''
            url_norm = normalize_url(url)
            if not url_norm:
                continue
            content = item.get('content') or ''
            scope = item.get('content_scope') or 'snippet'
            chash = content_hash(content)

            # Same normalized URL re-fetched is a true duplicate; drop it.
            existing = self.conn.execute(
                'SELECT id, source_type, content_scope, raw_json FROM news_articles WHERE article_url_norm = ?',
                (url_norm,),
            ).fetchone()
            if existing:
                duplicates += 1
                if (upgrade_body and scope == 'full_text' and content and not item.get('truncated')
                        and existing['source_type'] == item.get('source_type')
                        and (existing['content_scope'] != 'full_text' or
                             json.loads(existing['raw_json'] or '{}').get('truncated'))):
                    original = self.conn.execute(
                        'SELECT id FROM news_articles WHERE id != ? AND content_scope = "full_text" '
                        'AND content_hash = ? AND reprint_of IS NULL ORDER BY id LIMIT 1', (existing['id'], chash),
                    ).fetchone()
                    self.conn.execute(
                        'UPDATE news_articles SET article_id=?, title=?, published_at=?, content=?, content_hash=?, '
                        'content_scope=?, raw_json=?, reprint_of=? WHERE id=?',
                        (str(item.get('article_id') or ''), item.get('title') or '', item.get('published_at'),
                         content, chash, scope, json.dumps(item, ensure_ascii=False),
                         original[0] if original else None, existing['id']),
                    )
                continue

            # Identical full-text body under a different URL is a reprint: keep the row
            # and link it to the original so propagation chains stay reconstructable.
            reprint_of = None
            if scope == 'full_text' and chash:
                row = self.conn.execute(
                    'SELECT id FROM news_articles WHERE content_scope = "full_text" '
                    'AND content_hash = ? AND reprint_of IS NULL ORDER BY id LIMIT 1',
                    (chash,),
                ).fetchone()
                if row is not None:
                    reprint_of = row[0]

            self.conn.execute(
                """
                INSERT INTO news_articles (
                    topic, article_url_norm, article_url, article_id, title, content,
                    content_hash, content_scope, source_name, source_type,
                    published_at, collected_at, comment_count, matched_query, round_no,
                    reprint_of, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    topic,
                    url_norm,
                    url,
                    str(item.get('article_id') or ''),
                    item.get('title') or '',
                    content,
                    chash,
                    scope,
                    item.get('source_name') or '',
                    item.get('source_type') or '',
                    item.get('published_at'),
                    item.get('collected_at') or _now_iso(),
                    int(item.get('comment_count') or 0),
                    item.get('matched_query') or '',
                    round_no,
                    reprint_of,
                    json.dumps(item, ensure_ascii=False),
                ),
            )
            if reprint_of is None:
                inserted += 1
            else:
                reprints += 1
        self.conn.commit()
        return inserted, duplicates, reprints

    def upsert_social_posts(
        self,
        topic: str,
        posts: list[dict[str, Any]],
        round_no: int = 1,
        matched_query: str = '',
        *, commit: bool = True,
    ) -> tuple[int, int]:
        inserted = 0
        duplicates = 0
        for post in posts:
            platform = post.get('platform') or ''
            post_id = str(post.get('post_id') or '')
            if not platform or not post_id:
                continue
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO social_posts (
                    topic, platform, post_id, post_uri, author, text, post_time,
                    like_count, reply_count, repost_count, quote_count,
                    post_url, matched_query, round_no, collected_at, raw_json, full_text, embed_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    topic,
                    platform,
                    post_id,
                    post.get('post_uri') or '',
                    post.get('author') or '',
                    post.get('text') or '',
                    post.get('post_time'),
                    int(post.get('like_count') or 0),
                    int(post.get('reply_count') or 0),
                    int(post.get('repost_count') or 0),
                    int(post.get('quote_count') or 0),
                    post.get('post_url') or '',
                    matched_query or post.get('matched_query') or '',
                    round_no,
                    _now_iso(),
                    json.dumps(post, ensure_ascii=False),
                    post.get('full_text') or '',
                    post.get('embed_text') or '',
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
            else:
                duplicates += 1
        if commit:
            self.conn.commit()
        return inserted, duplicates

    def set_post_texts(self, platform: str, updates: dict[str, dict[str, str]], *,
                       checked_embeds: tuple[str, ...] = ()) -> int:
        """Backfill `full_text` / `embed_text` for existing posts, keyed by post_id."""
        changed = 0
        for post_id, fields in updates.items():
            for col in ('full_text', 'embed_text'):
                if col in fields:
                    changed += self.conn.execute(
                        f'UPDATE social_posts SET {col} = ? WHERE platform = ? AND post_id = ?',
                        (fields[col] or '', platform, post_id),
                    ).rowcount
        if checked_embeds:
            # A returned post without an embed is definitive; an omitted URI is not.
            self.conn.executemany(
                'UPDATE social_posts SET embed_checked = 1 WHERE platform = ? AND post_id = ?',
                [(platform, pid) for pid in checked_embeds],
            )
        self.conn.commit()
        return changed

    def upsert_interactions(
        self,
        topic: str,
        platform: str,
        post_ref: str,
        payload: dict[str, Any],
    ) -> tuple[int, int]:
        inserted = 0
        duplicates = 0
        now = _now_iso()

        def _insert(itype: str, iid: str, parent_id: str, depth: int, author: str,
                    text: str, post_time: str | None, likes: int, location: str, raw: dict) -> None:
            nonlocal inserted, duplicates
            if not iid:
                return
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO interactions (
                    topic, platform, interaction_type, interaction_id, post_ref,
                    parent_id, depth, author, text, post_time, like_count,
                    location, collected_at, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    topic, platform, itype, iid, post_ref, parent_id, depth,
                    author, text, post_time, likes, location, now,
                    json.dumps(raw, ensure_ascii=False),
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
            else:
                duplicates += 1

        for r in payload.get('replies') or []:
            _insert(
                'reply',
                str(r.get('comment_id') or ''),
                str(r.get('parent_id') or post_ref),
                int(r.get('depth') or 1),
                r.get('author') or '',
                r.get('text') or '',
                r.get('post_time'),
                int(r.get('like_count') or 0),
                r.get('location') or '',
                r,
            )

        for q in payload.get('quotes') or []:
            _insert(
                'quote',
                str(q.get('post_id') or ''),
                post_ref,
                1,
                q.get('author') or '',
                q.get('text') or '',
                q.get('post_time'),
                int(q.get('like_count') or 0),
                '',
                q,
            )

        for idx, rp in enumerate(payload.get('reposted_by') or []):
            rp_id = str(rp.get('post_id') or rp.get('did') or rp.get('author') or idx)
            _insert(
                'repost',
                f'{post_ref}:{rp_id}',
                post_ref,
                1,
                rp.get('author') or '',
                '',
                rp.get('post_time'),
                0,
                '',
                rp,
            )

        self.conn.commit()
        return inserted, duplicates

    def upsert_quality_scores(self, topic: str, scorer_version: str, rows: list[dict[str, Any]]) -> int:
        now = _now_iso()
        self.conn.executemany(
            """
            INSERT INTO quality_scores (
                topic, target_table, target_id, info_score, rel_score, label,
                reasons, scorer_version, scored_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(target_table, target_id, scorer_version) DO UPDATE SET
                info_score = excluded.info_score, rel_score = excluded.rel_score,
                label = excluded.label, reasons = excluded.reasons, scored_at = excluded.scored_at
            """,
            [
                (topic, r['target_table'], r['target_id'], r['info_score'], r['rel_score'],
                 r['label'], json.dumps(r['reasons'], ensure_ascii=False), scorer_version, now)
                for r in rows
            ],
        )
        self.conn.commit()
        return len(rows)

    def has_interactions(self, platform: str, post_ref: str) -> bool:
        row = self.conn.execute(
            'SELECT 1 FROM interactions WHERE platform = ? AND post_ref = ? LIMIT 1',
            (platform, post_ref),
        ).fetchone()
        return row is not None

    def pending_thepaper_articles_for_comments(self, topic: str, limit: int = 30) -> list[dict[str, Any]]:
        """Return ThePaper articles whose comment thread has not been fetched yet.

        A completed `collect_post_interactions` run is the "already fetched" marker, so an
        article that legitimately has zero comments is not re-fetched on every round.
        `comment_count` is ThePaper's interaction total (likes + comments + shares), not a
        comment count, so it is only used for ordering.
        """
        rows = self.conn.execute(
            """
            SELECT a.article_id, a.title, a.comment_count, a.published_at
            FROM news_articles a
            WHERE a.topic = ?
              AND a.source_type = 'thepaper'
              AND a.article_id != ''
              AND NOT EXISTS (
                  SELECT 1 FROM crawl_runs r
                  WHERE r.tool = 'collect_post_interactions'
                    AND r.source = 'thepaper'
                    AND r.query = a.article_id
                    AND r.status = 'completed'
              )
            ORDER BY a.comment_count DESC
            LIMIT ?
            """,
            (topic, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self, topic: str | None = None) -> dict[str, Any]:
        where = 'WHERE topic = ?' if topic else ''
        params = (topic,) if topic else ()

        news_total = self.conn.execute(f'SELECT COUNT(*) FROM news_articles {where}', params).fetchone()[0]
        news_full = self.conn.execute(
            f'SELECT COUNT(*) FROM news_articles {where} {"AND" if where else "WHERE"} content_scope = "full_text"',
            params,
        ).fetchone()[0]
        news_reprints = self.conn.execute(
            f'SELECT COUNT(*) FROM news_articles {where} {"AND" if where else "WHERE"} reprint_of IS NOT NULL',
            params,
        ).fetchone()[0]
        news_window = self.conn.execute(
            f'SELECT MIN(published_at), MAX(published_at) FROM news_articles {where}', params
        ).fetchone()
        top_sources = [
            dict(r) for r in self.conn.execute(
                f'SELECT source_name, COUNT(*) AS cnt FROM news_articles {where} '
                'GROUP BY source_name ORDER BY cnt DESC LIMIT 8',
                params,
            ).fetchall()
        ]
        posts_total = self.conn.execute(f'SELECT COUNT(*) FROM social_posts {where}', params).fetchone()[0]
        inter_total = self.conn.execute(f'SELECT COUNT(*) FROM interactions {where}', params).fetchone()[0]
        inter_by_type = [
            dict(r) for r in self.conn.execute(
                f'SELECT platform, interaction_type, COUNT(*) AS cnt FROM interactions {where} '
                'GROUP BY platform, interaction_type ORDER BY cnt DESC',
                params,
            ).fetchall()
        ]
        runs_total = self.conn.execute(f'SELECT COUNT(*) FROM crawl_runs {where}', params).fetchone()[0]
        size_kb = round(self.db_path.stat().st_size / 1024, 1) if self.db_path.exists() else 0.0

        return {
            'db_path': str(self.db_path),
            'db_size_kb': size_kb,
            'topic': topic or 'ALL',
            'crawl_runs': runs_total,
            'news_total': news_total,
            'news_full_text': news_full,
            'news_reprints': news_reprints,
            'news_originals': news_total - news_reprints,
            'news_time_span': {'min': news_window[0], 'max': news_window[1]},
            'top_news_sources': top_sources,
            'social_posts_total': posts_total,
            'interactions_total': inter_total,
            'interactions_breakdown': inter_by_type,
        }

    def export_jsonl(self, topic: str, out_dir: str | Path) -> dict[str, str]:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}
        for table in ('news_articles', 'social_posts', 'interactions'):
            out_file = target / f'{topic}_{table}.jsonl'
            rows = self.conn.execute(f'SELECT * FROM {table} WHERE topic = ?', (topic,)).fetchall()
            with out_file.open('w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(dict(row), ensure_ascii=False) + '\n')
            paths[table] = str(out_file)
        return paths
