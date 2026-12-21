"""Evidence extraction: classify what a document claims and how it is sourced.

This is the domain layer that turns collected text into structured, auditable
claims. It never decides whether the underlying allegation is true; it only
records how the source presents it.
"""

import json
import os
import re
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

CLAIM_TYPE = Literal['rumor', 'denial', 'report', 'fact_check', 'commentary', 'unrelated']
CLAIM_STATUS = Literal['reported', 'denied', 'unverified', 'verified', 'contradicted', 'unknown']


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(min_length=1, max_length=500)
    location: str = ''


class EvidenceRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')
    url: str = Field(max_length=4096)
    title: str = Field(default='', max_length=1000)
    source_name: str = Field(default='', max_length=256)
    claim_type: CLAIM_TYPE = 'unknown'
    claim_status: CLAIM_STATUS = 'unknown'
    claim_summary: str = Field(default='', max_length=200)
    evidence_quotes: list[EvidenceQuote] = Field(default_factory=list)
    is_original_source: bool = False
    is_reprint: bool = False
    mentioned_sources: list[str] = Field(default_factory=list)
    relevance: Literal['high', 'medium', 'low'] = 'low'
    confidence: Literal['high', 'medium', 'low'] = 'low'
    synthetic: bool = False


SYSTEM_PROMPT = (
    '你是证据抽取器。给定一篇文章的标题、来源和正文，输出 JSON 对象：'
    '{"claim_type":"rumor|denial|report|fact_check|commentary|unrelated",'
    '"claim_status":"reported|denied|unverified|verified|contradicted|unknown",'
    '"claim_summary":"不超过200字，概括文章声称了什么",'
    '"evidence_quotes":[{"text":"原文中的证据片段","location":"段落位置或空"}],'
    '"is_original_source":true/false,'
    '"is_reprint":true/false,'
    '"mentioned_sources":["文章提到的来源"],'
    '"relevance":"high|medium|low",'
    '"confidence":"high|medium|low"}'
    '。只依据原文，不把传闻当成事实，不编造引文，证据片段必须逐字出现在正文中。'
)


# 关键词分语言、分类别；按优先级打分，避免「见词即判」。
# 优先级：denial/fact_check > rumor > commentary > report > unrelated。
CATEGORY_TERMS: dict[CLAIM_TYPE, tuple[str, ...]] = {
    'denial': ('否认', '辟谣', '否认了', '不属实', '纯属谣言', '并无此事', '否认传闻',
               'denies', 'denied', 'deny', 'refuted', 'debunked', 'dismissed', 'called false'),
    'fact_check': ('事实核查', '核查', 'fact check', 'fact-check', 'rating: false', 'false claim',
                   'misinformation', 'disinformation', 'fake news', '辟谣'),
    'rumor': ('传闻', '谣言', '绯闻', '出轨', '婚外情', '外遇', 'rumor', 'rumour', 'affair',
              'extramarital', 'mistress', 'alleged affair', 'reported affair'),
    'commentary': ('评论', '观点', '社论', '专栏', 'commentary', 'opinion', 'editorial', 'analysis',
                   '评：', '视点'),
    'report': (),
    'unrelated': (),  # 兜底由 scoring 判定，不设词
}

STATUS_TERMS: dict[str, tuple[str, ...]] = {
    'denied': ('否认', '辟谣', '不属实', 'denies', 'denied', 'refuted', 'debunked', 'false'),
    'verified': ('证实', '确认', '证实了', 'confirmed', 'verified', 'confirmed by'),
    'contradicted': ('矛盾', '反转', '推翻', 'contradicted', 'reversed', 'walked back'),
    'reported': ('报道', '据报', 'reported', 'reportedly', 'according to'),
    'unverified': ('未经证实', '无法证实', '尚无证据', 'unverified', 'unconfirmed', 'not confirmed'),
}


def _score_category(text: str) -> tuple[CLAIM_TYPE, int]:
    lowered = text.lower()
    best: CLAIM_TYPE = 'report'
    best_score = 0
    for category in ('denial', 'fact_check', 'rumor', 'commentary'):
        hits = sum(1 for term in CATEGORY_TERMS[category] if term in lowered)
        if hits > 0:
            # 给高优先级类别加权重，同类命中数次要
            weight = {'denial': 4, 'fact_check': 3, 'rumor': 2, 'commentary': 1}[category]
            score = weight * 10 + hits
            if score > best_score:
                best_score = score
                best = category  # type: ignore[assignment]
    return best, best_score


def _score_status(text: str, claim_type: CLAIM_TYPE) -> CLAIM_STATUS:
    lowered = text.lower()
    best: CLAIM_STATUS = 'unverified' if claim_type == 'rumor' else 'reported'
    best_score = 0
    for status, terms in STATUS_TERMS.items():
        hits = sum(1 for term in terms if term in lowered)
        if hits > best_score:
            best_score = hits
            best = status  # type: ignore[assignment]
    return best


def _extract_quote(text: str, entity_terms: tuple[str, ...], claim_terms: tuple[str, ...]) -> str | None:
    """Return the first sentence that names an entity AND a claim/status term."""
    import re
    for sentence in re.split(r'(?<=[。！？!?\.])\s*|\n+', text):
        sentence = sentence.strip()
        if not sentence or len(sentence) < 4:
            continue
        has_entity = any(term in sentence for term in entity_terms)
        has_claim = any(term in sentence.lower() for term in claim_terms)
        if has_entity and has_claim:
            return sentence[:500]
    return None


ENTITY_TERMS = ('黄仁勋', 'Jensen Huang', '英伟达', 'Nvidia', 'NVIDIA')


def _rule_based(title: str, content: str, source_name: str, url: str) -> EvidenceRecord:
    text = f'{title}\n{content}'
    claim_type, _ = _score_category(text)
    claim_status = _score_status(text, claim_type)

    claim_terms = CATEGORY_TERMS[claim_type] or STATUS_TERMS.get(claim_status, ())
    quote_text = _extract_quote(text, ENTITY_TERMS, claim_terms)
    if quote_text is None:
        # 退而求其次：只要命中实体关键词的句子
        for sentence in re.split(r'(?<=[。！？!?\.])\s*|\n+', text):
            sentence = sentence.strip()
            if sentence and any(term in sentence for term in ENTITY_TERMS):
                quote_text = sentence[:500]
                break

    quotes = [EvidenceQuote(text=quote_text)] if quote_text else []
    relevance = 'high' if quote_text else ('medium' if any(t in text for t in ENTITY_TERMS) else 'low')

    return EvidenceRecord(
        url=url, title=title, source_name=source_name,
        claim_type=claim_type, claim_status=claim_status,
        claim_summary=(quote_text or title)[:200],
        evidence_quotes=quotes,
        is_original_source=False,
        is_reprint=bool(re.search(r'转载|转自|via|据.{0,6}报道|来源[:：]', text)),
        mentioned_sources=_extract_mentioned_sources(text, source_name),
        relevance=relevance,
        confidence='low',
    )


def _extract_mentioned_sources(text: str, source_name: str) -> list[str]:
    """Collect source names mentioned via common attribution patterns."""
    import re
    sources: list[str] = []
    patterns = [
        r'据([\u4e00-\u9fffA-Za-z0-9·]+)报道',
        r'来源[:：]\s*([\u4e00-\u9fffA-Za-z0-9·]+)',
        r'via\s+([A-Z][A-Za-z]+)',
    ]
    for pattern in patterns:
        for match in re.findall(pattern, text):
            name = match.strip()
            if name and name not in sources:
                sources.append(name)
    if source_name and source_name not in sources:
        sources.append(source_name)
    return sources[:10]


async def extract_evidence(records: list[dict]) -> list[EvidenceRecord]:
    """Extract evidence records. Uses the model when configured, otherwise rules."""
    key, model = os.getenv('LLM_API_KEY'), os.getenv('LLM_MODEL')
    base_url = os.getenv('LLM_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    can_llm = bool(key and model and base_url.startswith('https://'))

    out: list[EvidenceRecord] = []
    for record in records:
        if not can_llm:
            out.append(_rule_based(
                record.get('title', ''), record.get('content', ''),
                record.get('source_name', ''), record.get('article_url', ''),
            ))
            continue
        try:
            async with httpx.AsyncClient(timeout=45, follow_redirects=False) as client:
                response = await client.post(
                    f'{base_url}/chat/completions',
                    headers={'Authorization': f'Bearer {key}'},
                    json={
                        'model': model, 'temperature': 0,
                        'response_format': {'type': 'json_object'},
                        'messages': [
                            {'role': 'system', 'content': SYSTEM_PROMPT},
                            {'role': 'user', 'content': json.dumps({
                                'title': record.get('title', ''),
                                'source_name': record.get('source_name', ''),
                                'content': record.get('content', '')[:20000],
                            }, ensure_ascii=False)},
                        ],
                    },
                )
                response.raise_for_status()
                parsed = json.loads(response.json()['choices'][0]['message']['content'])
            parsed['url'] = record.get('article_url', '')
            parsed['title'] = record.get('title', '')
            parsed['source_name'] = record.get('source_name', '')
            out.append(EvidenceRecord.model_validate(parsed))
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            out.append(_rule_based(
                record.get('title', ''), record.get('content', ''),
                record.get('source_name', ''), record.get('article_url', ''),
            ))
    return out