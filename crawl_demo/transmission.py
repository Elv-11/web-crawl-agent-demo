"""Event graph: the interpreted layer on top of the raw corpus.

A topic (e.g. "黄仁勋出轨传闻") is a graph of events:

- Nodes: events from the event catalog (`crawl_demo.events`).
- Edges: the relation between two events, one of four types:
    causes      引发  A is the direct trigger of B            (directed)
    advances    推进  B is the next step of A on one storyline (directed)
    concurrent  并发  same period, discussed together, no causal evidence (undirected)
    contradicts 矛盾  the two events' claims conflict          (undirected)
  Direction must be supported by evidence; when it cannot be established the
  edge stays undirected instead of being ordered by time.
  Every edge carries verbatim supporting sentences (`evidence_quotes`); a pair
  without a supporting sentence never becomes an edge.

How the relation was spread (reposts, comments, coverage) is not modelled: it
only decides where the supporting sentences come from.

Everything here is derived at analysis time; nothing is persisted separately.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from crawl_demo.evidence import EvidenceQuote

NODE_TYPE = Literal['event', 'subtopic', 'claim']
RELATION = Literal['causes', 'advances', 'concurrent', 'contradicts']
RELATION_LABELS = {'causes': '传导', 'advances': '递进', 'concurrent': '并行', 'contradicts': '对撞'}


class TransmissionNode(BaseModel):
    """One meaningful unit in the chain: an event, sub-topic, or claim."""

    model_config = ConfigDict(extra='forbid')

    node_id: str = Field(min_length=1, max_length=64)
    node_type: NODE_TYPE
    label: str = Field(min_length=1, max_length=200)
    summary: str = Field(default='', max_length=500)
    round_no: int = Field(default=1, ge=1, description='首次出现在哪一轮查询')
    evidence_quotes: list[EvidenceQuote] = Field(default_factory=list)
    news_refs: list[int] = Field(default_factory=list, description='news_articles.id 引用')
    post_refs: list[str] = Field(default_factory=list, description='social_posts.post_id 引用')
    first_seen_at: str | None = None
    last_seen_at: str | None = None
    event_date: str | None = Field(default=None, description='事件发生日（事件表给出，可能为空）')
    doc_count: int = Field(default=0, ge=0, description='提到该事件的文档数')
    aliases: list[str] = Field(default_factory=list, description='事件表归并前的原始说法')


class TransmissionEdge(BaseModel):
    """One relation between two events; never built without supporting sentences."""

    model_config = ConfigDict(extra='forbid')

    edge_id: str = Field(min_length=1, max_length=64)
    relation: RELATION
    from_node: str
    to_node: str
    directed: bool = Field(default=True, description='False：方向判不出，from/to 只是固定排序')
    basis: str = Field(default='', max_length=300, description='判定依据（规则命中了什么 / LLM 的理由）')
    evidence_quotes: list[EvidenceQuote] = Field(default_factory=list)
    confidence: Literal['high', 'medium', 'low'] = 'low'
    rule_relation: str | None = Field(default=None, description='规则判定的关系，判不出为 None')
    llm_relation: str | None = Field(default=None, description='LLM 判定的关系')
    conflict: bool = Field(default=False, description='规则与 LLM 判定不一致')
    co_docs: int = Field(default=0, ge=0, description='同时提到两个事件的文档数')
    possible_duplicate: bool = Field(default=False, description='两个事件疑似同一件事（事件表没归并干净）')
    raw_refs: list[str] = Field(default_factory=list, description='支撑文档，如 "news:12" / "post:abc"')


class TimelineBucket(BaseModel):
    """One aligned time bucket holding which nodes/edges surfaced in it."""

    model_config = ConfigDict(extra='forbid')

    time: str
    events: list[str] = Field(default_factory=list)  # node_ids
    edges: list[str] = Field(default_factory=list)  # edge_ids


class ChainCoverage(BaseModel):
    """Aggregate counts for the event-evolution chain."""

    model_config = ConfigDict(extra='forbid')

    node_count: int = 0
    edge_count: int = 0
    relation_counts: dict[str, int] = Field(default_factory=dict)
    conflict_count: int = 0


class TransmissionChain(BaseModel):
    """The full chain for one topic: nodes + edges + a time-aligned view."""

    model_config = ConfigDict(extra='forbid')

    topic: str
    nodes: list[TransmissionNode] = Field(default_factory=list)
    edges: list[TransmissionEdge] = Field(default_factory=list)
    timeline: list[TimelineBucket] = Field(default_factory=list)
    coverage: ChainCoverage = Field(default_factory=ChainCoverage)
    duplicate_candidates: list[dict[str, Any]] = Field(
        default_factory=list, description='疑似同一事件的事件对，待人工确认归并')
