"""Source clustering: merge reprints and group related documents.

Never deletes a source; it only marks duplicates/reprints so the report can
distinguish independent sources from repeated propagation.
"""

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field


def content_hash(text: str) -> str:
    return hashlib.sha256((text or '').strip().encode('utf-8')).hexdigest()


def normalize_url(url: str) -> str:
    return (url or '').split('#')[0].rstrip('/').lower()


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r'[\w\u4e00-\u9fff]+', (text or '').lower()))


@dataclass
class Cluster:
    key: str
    items: list[dict] = field(default_factory=list)
    representative_url: str | None = None


def cluster_news(items: list[dict]) -> list[Cluster]:
    """Group by exact URL or exact content hash. Represents reprints, not topics."""
    groups: dict[str, Cluster] = {}
    order: list[str] = []
    for item in items:
        url = normalize_url(item.get('article_url', ''))
        digest = content_hash(item.get('content', ''))
        key = url or digest
        if not key:
            key = f'item-{len(order)}'
        cluster = groups.get(key)
        if cluster is None:
            cluster = Cluster(key=key, representative_url=url or None)
            groups[key] = cluster
            order.append(key)
        cluster.items.append(item)
    return [groups[key] for key in order]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def mark_reprints(clusters: list[Cluster], threshold: float = 0.9) -> dict:
    """Flag near-identical content as reprint; keep each source."""
    info: dict[str, dict] = {}
    seen: list[tuple[str, set[str], str]] = []
    for cluster in clusters:
        representative = cluster.representative_url or ''
        is_reprint = False
        tokens = _tokenize(' '.join((cluster.items[0] or {}).get('content', '') for _ in [0]) if cluster.items else '')
        # use first item's content only for a stable fingerprint
        if cluster.items:
            tokens = _tokenize(cluster.items[0].get('content', ''))
        for url, prev_tokens, _ in seen:
            if jaccard(tokens, prev_tokens) >= threshold:
                is_reprint = True
                break
        seen.append((representative, tokens, cluster.key))
        info[cluster.key] = {'is_reprint': is_reprint, 'representative_url': representative,
                             'items': cluster.items}
    return info


def summarize_clusters(clusters: list[Cluster]) -> dict:
    info = mark_reprints(clusters)
    unique_count = sum(1 for value in info.values() if not value['is_reprint'])
    reprint_count = sum(1 for value in info.values() if value['is_reprint'])
    return {
        'cluster_count': len(clusters),
        'unique_count': unique_count,
        'reprint_count': reprint_count,
        'clusters': info,
    }


def social_cluster_key(post: dict) -> str:
    return post.get('post_id') or normalize_url(post.get('post_url', ''))


def dedupe_social(posts: list[dict]) -> list[dict]:
    seen: set[str] = set()
    kept: list[dict] = []
    for post in posts:
        key = social_cluster_key(post)
        if key in seen:
            continue
        seen.add(key)
        kept.append(post)
    return kept


def default_dict_list() -> defaultdict:
    return defaultdict(list)