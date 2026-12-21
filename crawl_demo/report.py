"""Report assembly: combine evidence, timeline and clusters into the final topic report."""

import json
import os
from typing import Any

import httpx

from crawl_demo.evidence import EvidenceRecord
from crawl_demo.topic import QueryPlan, TopicReport, TopicTask, Usage

REPORT_PROMPT = (
    '你是专题报告生成器。根据提供的证据记录、新闻时间线和社交讨论时间线，生成 JSON：'
    '{"summary":"一段中文摘要，客观描述调查到的内容和限制",'
    '"unverified_points":["尚未证实的事项"],'
    '"source_roles":{"original":[],"reprint":[],"commentary":[],"denial":[]}}'
    '。不得下事实结论，不得编造，未证实的内容一律标注为未证实。'
)


async def build_report(
    task: TopicTask,
    plan: QueryPlan,
    evidence: list[EvidenceRecord],
    news_timeline: list[dict],
    social_timeline: dict[str, list[dict]],
    usage: Usage,
    limitations: list[str],
) -> TopicReport:
    report = TopicReport(
        task=task,
        query_plan=plan,
        news_timeline=news_timeline,
        deduplicated_news=[record.model_dump(mode='json') for record in evidence],
        social_timeline=social_timeline,
        limitations=limitations,
        usage=usage,
        status='collected' if evidence else 'partial',
    )
    # The model summary is optional; the deterministic fields above are always present.
    key, model = os.getenv('LLM_API_KEY'), os.getenv('LLM_MODEL')
    base_url = os.getenv('LLM_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    if not (key and model and base_url.startswith('https://') and evidence):
        return report
    try:
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
            response = await client.post(
                f'{base_url}/chat/completions',
                headers={'Authorization': f'Bearer {key}'},
                json={
                    'model': model, 'temperature': 0,
                    'response_format': {'type': 'json_object'},
                    'messages': [
                        {'role': 'system', 'content': REPORT_PROMPT},
                        {'role': 'user', 'content': json.dumps({
                            'evidence': [record.model_dump(mode='json') for record in evidence],
                            'news_timeline': news_timeline,
                            'social_timeline': social_timeline,
                        }, ensure_ascii=False)},
                    ],
                },
            )
            response.raise_for_status()
            parsed = json.loads(response.json()['choices'][0]['message']['content'])
            report.public_opinion = {'llm_summary': parsed}
            usage.report_calls += 1
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        pass
    return report