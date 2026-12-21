"""Quality filter: drop garbage only, keep two scores for analysis-time selection.

A row is dropped (`label='drop'`) only when it is garbage that no downstream use
wants: empty, link/mention/emoji-only, filler ("哈哈哈", "Yep"), repetitive,
bot templates (trending lists), an exact duplicate of an earlier text, or fully
off-topic. Comments are dropped with their whole tree when the root post/news is
off-topic; under an on-topic root every non-garbage comment is kept, including
off-topic replies (topic-turn signals, reason `off_topic_reply`).

Opinions and emotions are kept. `info_score` and `rel_score` are stored so each
analysis (evidence / sentiment / spread / topic turn) can pick its own subset.
Scores go to `quality_scores` keyed by `SCORER_VERSION`; raw tables are never
modified.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crawl_demo.storage import CorpusStore

SCORER_VERSION = 'rules-v2'
PROFILE_DIR = Path('outputs/profiles')
OFF_TOPIC_REL = 0.3
REPEAT_WINDOW = 200
GARBAGE_REASONS = frozenset({
    'empty', 'bot_template', 'link_only', 'no_text', 'filler', 'repetitive', 'hashtag_list', 'duplicate',
})

# 英文词按词边界匹配；末尾带 * 表示前缀匹配（investigat* 命中 investigation）
TOPIC_PROFILES: dict[str, dict[str, list[str]]] = {
    'jensen_rumor_geopolitics': {
        'anchors': [
            '黄仁勋', '老黄', '仁勋', '英伟达', '辉达', '輝達', '黄乐',
            'jensen', 'nvidia', 'nvda', 'huang',
        ],
        'events': [
            # 出轨传闻 / 丑闻本身
            '出轨', '婚外情', '绯闻', '外遇', '不忠', '小三', '情妇', '桃色', '道歉', '致歉', '丑闻', '风波',
            '曝光', '爆料', '承认',
            'affair', 'extramarital', 'mistress', 'infidelity', 'unfaithful', 'cheat*', 'wife guy*',
            'scandal*', 'apolog*', 'alice huang',
            # 间谍 / 国安
            '间谍', '情报', '国家安全', '国安',
            'spy', 'spie*', 'espionage', 'intelligence', 'national security', 'chinese agent', 'honeytrap',
            # 董事会 / 辞职 / 复职
            '董事会', '调查', '辞职', '卸任', '离职', '复职', '回归', '接任', '继任', '换帅', '1美元年薪',
            'board', 'investigat*', 'probe', 'resign*', 'step down', 'stepped down', 'steps down',
            'reinstat*', 'oust*', 'successor', 'interim ceo', '$1 salary',
            'return', 'returned', 'returning', 'comeback',
            'ex-nvidia', 'former ceo', 'ex-ceo',
            # 国会听证
            '听证', '国会', '参议院', '质询', '作证', '伪证',
            'senate', 'hearing', 'testif*', 'testimony', 'congress*', 'subpoena*', 'perjur*',
            # 出口管制 / 中美
            '管制', '禁令', '禁售', '走私', '转运', '对华', '中美', '卢特尼克',
            'export*', 'ban', 'bans', 'banned', 'curb*', 'restriction*', 'smuggl*', 'lutnick', 'divert*',
            # 司法
            '司法部', '刑事', '起诉', 'doj', 'justice department', 'criminal', 'indict*',
            # 财报延迟
            '财报延迟', '推迟财报', 'earnings delay*', 'delayed earnings', 'postpone*',
        ],
        # 子议题本身就在专题范围内，不要求出现人物/公司
        'subtopics': [
            '出口管制', '芯片管制', '芯片禁令', '芯片出口', '对华芯片', '芯片走私', '芯片转运', '芯片中转',
            '算力封锁', '晶片管制', '晶片禁令',
            'export control*', 'chip export*', 'chip ban*', 'chip restriction*', 'chip curb*',
            'chip smuggl*', 'chip sale restriction*', 'ai chip export*', 'chips to china',
            'h20', 'h200', 'blackwell',
        ],
    },
    'huawei_auto': {
        'anchors': ['华为', '鸿蒙智行', '问界', '赛力斯', '尊界', 'huawei', 'aito', 'seres'],
        'events': ['汽车', '智驾', '智能驾驶', '新车', '销量', '交付', '发布', 'm8', 'm9', 'adas'],
    },
}

# Bluesky 会把正文里的链接截断成 `sub.domain.com/path...`，所以要连子域名一起认
_URL = re.compile(
    r'https?://\S+|www\.\S+|'
    r'\b(?:[\w-]+\.)+(?:com|org|net|cn|io|co|news|social|uk|me|app|ly|ai|tv|info|gov|edu|us|de|fr|jp|ca|au|in)'
    r'\b(?:/\S*)?',
    re.I,
)
_MENTION = re.compile(r'//@[^:：\s]+[:：]?|@[\w.\-]+')
_HASHTAG = re.compile(r'#[^#\n]{1,40}#|#\w+')
_EMOTICON = re.compile(r'\[[^\]\s]{1,6}\]')
_EMOJI = re.compile('[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\u2B00-\u2BFF\u2190-\u21FF\u2300-\u23FF]')
_FILLER_PHRASES = re.compile(r'转发微博|分享图片|轉發微博|\brepost(?:ed)?\b', re.I)
_FILLER_ONLY = re.compile(
    r'^(?:哈|呵|嘿|啊|哇|嗯|哦|呃|6|1|顶|赞|是|对|好|真的|确实|笑死|牛|绝了|'
    r'lol|lmao|haha|yes|yep|yeah|no|nope|ok|okay|wow|same|this|true|exactly|indeed|lmfao|omg|oh|ah|hmm|lulz|'
    r'mds|kkk|xd)+$',
    re.I,
)
_BOT_TEMPLATE = re.compile(r'trending (?:words|topics?)|top \d+ trending', re.I)
_ATTRIBUTION = re.compile(
    r'据报道|报道称|消息称|据悉|证实|辟谣|否认|声明|回应|表示|'
    r'\baccording to\b|\breport(?:s|ed)?\b|\bconfirm(?:s|ed)?\b|\bden(?:y|ies|ied)\b|'
    r'\bstatement\b|\bsources?\b|\bsaid\b|\bsays\b|\bannounc(?:e|es|ed)\b',
    re.I,
)
_QUOTE = re.compile(r'[“”「」『』]|"[^"]{6,}"')
_CJK = re.compile(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_NON_WORD = re.compile(r'[\W_]+', re.U)


def _compile_terms(terms: list[str]) -> re.Pattern[str]:
    parts = []
    for term in terms:
        prefix = term.endswith('*')
        word = term.rstrip('*').lower()
        if word.isascii():
            tail = '' if prefix else r'(?![a-z0-9])'
            parts.append(r'(?<![a-z0-9])' + re.escape(word) + tail)
        else:
            parts.append(re.escape(word))
    return re.compile('|'.join(parts), re.I)


# 繁体 → 简体（只覆盖专题词表里会用到的字）
_T2S = str.maketrans(
    '黃勳樂軌間諜醜聞會調辭職復聽證國參議轉運達輝婦風認華為問賽駕銷車發對製訴財報遲際賣禁慶擊產業與',
    '黄勋乐轨间谍丑闻会调辞职复听证国参议转运达辉妇风认华为问赛驾销车发对制诉财报迟际卖禁庆击产业与',
)


def _normalize(text: str) -> str:
    """NFKC 把 𝙏𝙧𝙖𝙙𝙚 这类装饰字母和全角字符还原成普通字符，再繁转简。"""
    return unicodedata.normalize('NFKC', text or '').translate(_T2S)


class TopicMatcher:
    def __init__(self, profile: dict[str, list[str]]) -> None:
        self.anchors = _compile_terms(profile['anchors'])
        self.events = _compile_terms(profile['events'])
        self.subtopics = _compile_terms(profile['subtopics']) if profile.get('subtopics') else None

    def relevance(self, text: str) -> tuple[float, list[str]]:
        text = _normalize(text)
        has_anchor = bool(self.anchors.search(text))
        has_subtopic = bool(self.subtopics and self.subtopics.search(text))
        has_event = has_subtopic or bool(self.events.search(text))
        if has_anchor and has_event:
            return 1.0, ['anchor+event']
        if has_subtopic:
            return 0.6, ['subtopic']
        if has_anchor:
            return 0.45, ['anchor_only']
        if has_event:
            return 0.4, ['event_only']
        return 0.0, ['off_topic']


def clean_text(text: str) -> str:
    text = _URL.sub(' ', _normalize(text))
    text = _MENTION.sub(' ', text)
    text = _HASHTAG.sub(' ', text)
    text = _EMOTICON.sub(' ', text)
    text = _EMOJI.sub(' ', text)
    text = _FILLER_PHRASES.sub(' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def dedup_key(text: str) -> str:
    key = _NON_WORD.sub('', clean_text(text).lower())
    return key if len(key) >= 15 else ''


def info_score(text: str) -> tuple[float, list[str]]:
    """0 = garbage (reason in GARBAGE_REASONS); short but real text gets 0.1, never 0."""
    raw = _normalize(text).strip()
    if not raw:
        return 0.0, ['empty']
    if _BOT_TEMPLATE.search(raw):
        return 0.0, ['bot_template']
    clean = clean_text(raw)
    if not clean:
        tags = {t.strip('#').strip() for t in _HASHTAG.findall(_URL.sub(' ', raw))}
        if len(tags) >= 3:
            return 0.0, ['hashtag_list']
        if tags:
            return 0.1, ['hashtag_only']
        return 0.0, ['link_only' if _URL.search(raw) else 'no_text']
    compact = _NON_WORD.sub('', clean.lower())
    if not compact or _FILLER_ONLY.match(compact):
        return 0.0, ['filler']
    words = _WORD.findall(clean.lower())
    cjk = _CJK.findall(clean)
    if 6 <= len(compact) <= 30 and len(set(compact)) / len(compact) < 0.3:
        return 0.0, ['repetitive']
    # 不同词占比随文本变长自然下降，所以只看开头一段；中文长文里反复出现的 "AI" 不算英文复读
    head_words, head_cjk = words[:REPEAT_WINDOW], cjk[:REPEAT_WINDOW]
    if len(words) >= 10 and 2 * len(words) >= len(cjk) and len(set(head_words)) / len(head_words) < 0.3:
        return 0.0, ['repetitive']
    if len(cjk) >= 30 and len(set(head_cjk)) / len(head_cjk) < 0.15:
        return 0.0, ['repetitive']
    units = len(cjk) + 2 * len(words)
    if units < 4:
        score, reasons = 0.1, ['too_short']
    elif units < 12:
        score, reasons = 0.3, ['short']
    elif units < 30:
        score, reasons = 0.5, []
    else:
        score, reasons = 0.7, []
    for name, hit in (('number', re.search(r'\d', clean)), ('quote', _QUOTE.search(raw)),
                      ('attribution', _ATTRIBUTION.search(clean))):
        if hit:
            score += 0.1
            reasons.append(name)
    return round(min(score, 1.0), 3), reasons


def _row(table: str, target_id: int, info: float, rel: float, reasons: list[str], drop: bool) -> dict[str, Any]:
    return {'target_table': table, 'target_id': target_id, 'info_score': info,
            'rel_score': round(rel, 3), 'label': 'drop' if drop else 'keep', 'reasons': reasons}


def _utc_key(value: str | None) -> str:
    """Comparable UTC timestamp; rows mix `Z` and `-03:00` offsets."""
    if not value:
        return '9999'
    try:
        moment = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return value
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def load_profile(topic: str) -> dict[str, list[str]]:
    """Hand-written profile if any, else the LLM-generated one (`crawl_demo.expand`)."""
    if topic in TOPIC_PROFILES:
        return TOPIC_PROFILES[topic]
    path = PROFILE_DIR / f'{topic}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    raise ValueError(f'no quality profile for topic {topic!r}: add one to TOPIC_PROFILES or run crawl_demo.expand')


def score_topic(store: CorpusStore, topic: str, profile: dict[str, list[str]] | None = None) -> list[dict[str, Any]]:
    profile = profile or load_profile(topic)
    matcher = TopicMatcher(profile)
    rows: list[dict[str, Any]] = []

    # 根节点（新闻 / 主帖）的相关度，评论树按根节点决定是否整棵去掉
    root_rel: dict[tuple[str, str], float] = {}
    for n in store.conn.execute(
        'SELECT id, article_id, title, content, content_scope, reprint_of FROM news_articles WHERE topic = ?',
        (topic,),
    ):
        title = n['title'] or ''
        rel, reasons = matcher.relevance(title + '\n' + (n['content'] or ''))
        if reasons == ['event_only'] and matcher.relevance(title)[0] == 0:
            rel, reasons = 0.2, ['no_anchor']
        elif rel > 0 and matcher.relevance(title)[0] == 0:
            rel, reasons = min(rel, 0.5), reasons + ['body_only']
        info, info_reasons = (0.8, ['full_text']) if n['content_scope'] == 'full_text' else (0.5, ['snippet'])
        if n['reprint_of'] is not None:
            info_reasons.append('reprint')
        rows.append(_row('news_articles', n['id'], info, rel, info_reasons + reasons, rel < OFF_TOPIC_REL))
        if n['article_id']:
            root_rel[('thepaper', n['article_id'])] = rel

    # 信息量和去重只看作者自己写的字（微博长文用全文）；相关度再加上链接卡片 / 引用帖 / 图片 alt，
    # 因为平台搜索就是按这些字段命中的
    posts = [
        {**dict(p), 'text': p['full_text'] or p['text']}
        for p in store.conn.execute(
            'SELECT id, platform, post_id, post_uri, text, full_text, embed_text, post_time '
            'FROM social_posts WHERE topic = ?', (topic,),
        )
    ]
    comments = store.conn.execute(
        'SELECT id, platform, interaction_id, post_ref, parent_id, depth, text, post_time '
        "FROM interactions WHERE topic = ? AND interaction_type IN ('reply', 'quote') "
        'ORDER BY depth, id', (topic,),
    ).fetchall()

    # 同一段文字只保留最早一条，后面的判为重复。同一时间先认主帖：Bluesky 的引用帖常常既被搜到
    # （主帖）又被当作别人的引用采到（互动），两份是同一条帖子
    first_seen: dict[str, tuple[str, int, int]] = {}

    def _stamp(table: str, item: Any) -> tuple[str, int, int]:
        return (_utc_key(item['post_time']), 0 if table == 'social_posts' else 1, item['id'])

    for table, items in (('social_posts', posts), ('interactions', comments)):
        for item in items:
            key = dedup_key(item['text'])
            if not key:
                continue
            stamp = _stamp(table, item)
            if key not in first_seen or stamp < first_seen[key]:
                first_seen[key] = stamp

    def _info(table: str, item: Any) -> tuple[float, list[str]]:
        key = dedup_key(item['text'])
        if key and first_seen[key] != _stamp(table, item):
            return 0.0, ['duplicate']
        return info_score(item['text'])

    for p in posts:
        info, info_reasons = _info('social_posts', p)
        rel, reasons = matcher.relevance(p['text'] + '\n' + p['embed_text'])
        rows.append(_row('social_posts', p['id'], info, rel, info_reasons + reasons,
                         info == 0 or rel < OFF_TOPIC_REL))
        root_rel[(p['platform'], p['post_id'])] = rel
        if p['post_uri']:
            root_rel[(p['platform'], p['post_uri'])] = rel

    for c in comments:
        info, info_reasons = _info('interactions', c)
        rel, reasons = matcher.relevance(c['text'])
        root = root_rel.get((c['platform'], c['post_ref']))
        if root is None:
            reasons.append('orphan')
            off_topic = rel < OFF_TOPIC_REL
        elif root < OFF_TOPIC_REL:
            reasons.append('root_off_topic')
            off_topic = True
        else:
            if rel < OFF_TOPIC_REL:
                reasons.append('off_topic_reply')
            off_topic = False
        rows.append(_row('interactions', c['id'], info, rel, info_reasons + reasons, info == 0 or off_topic))
    return rows


def dropped_ids(store: CorpusStore, topic: str) -> dict[str, set[int]]:
    dropped: dict[str, set[int]] = defaultdict(set)
    for r in store.conn.execute(
        "SELECT target_table, target_id FROM quality_scores WHERE topic = ? AND scorer_version = ? AND label = 'drop'",
        (topic, SCORER_VERSION),
    ):
        dropped[r['target_table']].add(r['target_id'])
    return dropped


def drop_reason(row: dict[str, Any]) -> str:
    """Main reason a row was dropped: its garbage reason, else the off-topic reason."""
    reasons = row['reasons']
    if row['info_score'] == 0:
        return reasons[0]
    for r in ('root_off_topic', 'no_anchor', 'off_topic'):
        if r in reasons:
            return r
    return 'low_relevance'


def summarize(store: CorpusStore, topic: str, rows: list[dict[str, Any]], samples: int = 3) -> dict[str, Any]:
    platform_of: dict[tuple[str, int], str] = {}
    text_of: dict[tuple[str, int], str] = {}
    for table, col in (('news_articles', "source_type, title AS text"), ('social_posts', 'platform, text'),
                       ('interactions', 'platform, text')):
        for r in store.conn.execute(f'SELECT id, {col} FROM {table} WHERE topic = ?', (topic,)):
            platform_of[(table, r['id'])] = r[1]
            text_of[(table, r['id'])] = (r['text'] or '').replace('\n', ' ')[:90]
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    drop_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ref = (r['target_table'], r['target_id'])
        group = f"{r['target_table']}/{platform_of.get(ref, '?')}"
        counts[group][r['label']] += 1
        if r['label'] == 'drop':
            drop_reasons[group][drop_reason(r)] += 1
        bucket = f"{group}/{r['label']}"
        if len(examples[bucket]) < samples and r['target_id'] % 97 == 0:
            examples[bucket].append({'info': r['info_score'], 'rel': r['rel_score'],
                                     'reasons': r['reasons'], 'text': text_of.get(ref, '')})
    return {
        'topic': topic,
        'scorer_version': SCORER_VERSION,
        'counts': {g: dict(c) for g, c in sorted(counts.items())},
        'drop_reasons': {g: dict(c.most_common()) for g, c in sorted(drop_reasons.items())},
        'examples': dict(sorted(examples.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='质量过滤（只去垃圾），分数写入 quality_scores')
    parser.add_argument('--topic', default='jensen_rumor_geopolitics')
    parser.add_argument('--db', default='data/corpus.db')
    args = parser.parse_args()
    with CorpusStore(args.db) as store:
        rows = score_topic(store, args.topic)
        store.upsert_quality_scores(args.topic, SCORER_VERSION, rows)
        print(json.dumps(summarize(store, args.topic, rows), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
