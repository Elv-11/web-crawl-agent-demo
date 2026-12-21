from datetime import datetime
from typing import Literal

import json

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TopicContract(BaseModel):
    model_config = ConfigDict(extra='forbid')


class TopicTask(TopicContract):
    task_id: str = Field(min_length=1, max_length=128)
    topic: str = Field(min_length=1, max_length=500)
    start: datetime | None = None
    end: datetime | None = None
    max_queries: int = Field(default=8, ge=1, le=8)
    max_news_results: int = Field(default=100, ge=1, le=100)
    max_news_content: int = Field(default=20, ge=1, le=20)
    max_social_posts: int = Field(default=100, ge=1, le=100)
    max_report_calls: int = Field(default=3, ge=1, le=3)

    @model_validator(mode='after')
    def valid_window(self):
        if self.start and self.end and self.start >= self.end:
            raise ValueError('start must be before end')
        return self


class QueryPlan(TopicContract):
    task_id: str
    queries: list[str] = Field(max_length=8)
    rejected: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def valid_queries(self):
        normalized = [query.strip() for query in self.queries]
        if any(not 1 <= len(query) <= 100 for query in normalized):
            raise ValueError('each query must contain 1 to 100 characters')
        if len(set(normalized)) != len(normalized):
            raise ValueError('duplicate queries are not allowed')
        self.queries = normalized
        return self


class Usage(TopicContract):
    queries: int = 0
    news_results: int = 0
    news_content: int = 0
    social_posts: int = 0
    report_calls: int = 0


class TopicReport(TopicContract):
    schema_version: Literal['0.1'] = '0.1'
    task: TopicTask
    query_plan: QueryPlan
    news_timeline: list[dict] = Field(default_factory=list)
    deduplicated_news: list[dict] = Field(default_factory=list)
    social_timeline: dict[str, list[dict]] = Field(default_factory=dict)
    public_opinion: dict[str, dict[str, int]] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    status: Literal['planned', 'collected', 'partial', 'failed'] = 'planned'


class NewsMCPClient:
    """Connect to news-mcp when the owner delivers it; otherwise return CONFIG_ERROR."""

    def __init__(self, session=None):
        self.session = session

    async def collect_topic_news(self, task: TopicTask, queries: list[str], max_articles: int = 20):
        if self.session is None:
            return {
                'schema_version': '0.1', 'ok': False, 'data': None,
                'error': {'code': 'CONFIG_ERROR', 'message': 'news-mcp is not connected', 'retryable': False},
            }
        arguments = {'task_id': task.task_id, 'queries': queries, 'max_articles': max_articles}
        if task.start:
            arguments['start'] = task.start.isoformat().replace('+00:00', 'Z')
        if task.end:
            arguments['end'] = task.end.isoformat().replace('+00:00', 'Z')
        response = await self.session.call_tool('collect_topic_news', arguments)
        raw = response.structuredContent
        if raw is None:
            text = next(
                (item.text for item in response.content if item.type == 'text'), ''
            )
            try:
                raw = json.loads(text)
            except ValueError:
                return {
                    'schema_version': '0.1', 'ok': False, 'data': None,
                    'error': {
                        'code': 'UPSTREAM_ERROR',
                        'message': f'news-mcp error: {text[:500]}',
                        'retryable': False,
                    },
                }
        return raw