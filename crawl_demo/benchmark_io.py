"""Opt-in request accounting; normal collection keeps its existing clients."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

import httpx


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def append(path: Path, row: dict) -> None:
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


class BudgetSpent(httpx.RequestError):
    pass


class Ledger:
    def __init__(self, path: Path, arm: str, limits: dict[str, int], *, prefix: str = '',
                 pace_guardian: bool = False) -> None:
        self.path, self.arm, self.limits = path, arm, limits
        self.prefix = prefix
        self.pace_guardian = pace_guardian
        self.used: Counter = Counter()
        self.sequence = 0
        self.observed = set()

    def log(self, name: str, row: dict) -> None:
        append(self.path / f'{self.prefix}{name}.jsonl', row)

    @contextmanager
    def scope(self, source: str, query: str, round_no: int, caps: dict[str, int],
              *, interaction: bool = False):
        state = Scope(self, source, query, round_no, caps, interaction)
        token = _scope.set(state)
        try:
            yield state
        finally:
            _scope.reset(token)


class Scope:
    def __init__(self, ledger, source, query, round_no, caps, interaction):
        self.ledger, self.source, self.query = ledger, source, query
        self.round_no, self.caps, self.interaction = round_no, caps, interaction
        self.attempts = Counter()

    def kind(self, request: httpx.Request) -> str:
        path = request.url.path.lower()
        if path.endswith('/com.atproto.server.createsession'):
            return 'auth'
        if self.interaction:
            return 'interaction'
        if self.source == 'thepaper' and '/search/' not in path:
            return 'detail'
        if self.source == 'weibo' and '/statuses/extend' in path:
            return 'detail'
        return 'search'

    def reserve(self, request: httpx.Request) -> dict:
        kind = self.kind(request)
        key = f'{self.source}.{kind}'
        if self.ledger.used[key] >= min(self.caps.get(key, 0), self.ledger.limits.get(key, 0)):
            self.ledger.log('budget_blocks', {'arm': self.ledger.arm, 'source': self.source,
                            'query': self.query, 'round': self.round_no, 'kind': kind})
            raise BudgetSpent('benchmark request budget exhausted', request=request)
        # Do not persist URL parameters, authentication headers, or request bodies.
        try:
            body = request.content
        except httpx.RequestNotRead:
            body = b''
        fingerprint = (str(request.url), hashlib.sha256(body).digest())
        self.attempts[(request.method, fingerprint)] += 1
        self.ledger.sequence += 1
        self.ledger.used[key] += 1
        return {
            'arm': self.ledger.arm, 'source': self.source, 'kind': kind, 'query': self.query,
            'round': self.round_no, 'request_id': self.ledger.sequence, 'attempt': self.attempts[(request.method, fingerprint)],
            'method': request.method, 'status': 'attempted', 'at': stamp(),
        }


_scope: ContextVar[Scope | None] = ContextVar('benchmark_http_scope', default=None)
_llm: ContextVar[tuple[Path, str] | None] = ContextVar('benchmark_llm_scope', default=None)
_guardian_next = 0.0


@contextmanager
def llm_usage(path: Path, stage: str):
    token = _llm.set((path, stage))
    try:
        yield
    finally:
        _llm.reset(token)


def record_llm(model: str, status: int | str, usage: dict | None = None) -> None:
    active = _llm.get()
    if active:
        path, stage = active
        usage = usage or {}
        append(path, {'stage': stage, 'model': model, 'status': status, 'at': stamp(),
                      'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens')})


class _BudgetClient(httpx.AsyncClient):
    # HTTPX dispatches each redirect through this boundary as a separate request.
    async def _send_single_request(self, request: httpx.Request) -> httpx.Response:
        scope = _scope.get()
        if scope is None:
            return await super()._send_single_request(request)
        record = scope.reserve(request)
        if scope.source == 'guardian' and scope.ledger.pace_guardian:
            # Shared across preflight and all arm ledgers in this process.
            global _guardian_next
            now = time.monotonic()
            scheduled = max(now, _guardian_next)
            _guardian_next = scheduled + 1.1
            if scheduled > now:
                await asyncio.sleep(scheduled - now)
            record['at'] = stamp()
        request.extensions['benchmark_observation'] = record
        scope.ledger.log('requests', record)
        try:
            response = await super()._send_single_request(request)
            await response.aread()
        except BaseException as exc:
            scope.ledger.log('request_outcomes', {**record, 'status': type(exc).__name__})
            raise
        scope.ledger.log('request_outcomes', {**record, 'status': response.status_code})
        return response


def client(**kwargs) -> httpx.AsyncClient:
    return (_BudgetClient if _scope.get() else httpx.AsyncClient)(**kwargs)


def observe(response: httpx.Response, doc_id: str, text: str = '') -> None:
    """Record an occurrence before adapter/storage deduplication."""
    scope = _scope.get()
    if scope is None or not doc_id:
        return
    record = response.request.extensions.get('benchmark_observation')
    if record:
        key = (scope.source, doc_id)
        scope.ledger.log('observations', {
            **record, 'doc_id': doc_id, 'hash': digest(text),
            'status': 'duplicate' if key in scope.ledger.observed else 'returned',
        })
        scope.ledger.observed.add(key)


def day_order(days: list) -> list:
    """Under caps, try dates across the entire window before nearby dates."""
    if _scope.get() is None:
        return days
    order, queue = [], [(0, len(days))]
    for left, right in queue:
        if left >= right:
            continue
        mid = (left + right) // 2
        order.append(days[mid])
        queue.extend(((left, mid), (mid + 1, right)))
    return order
