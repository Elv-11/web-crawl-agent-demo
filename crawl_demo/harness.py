"""Minimal agent harness: tool registry, budget, trace and a driving loop.

Separates scheduling (this module) from domain logic (evidence/clustering/report).
The loop can be model-driven; without an LLM it falls back to a deterministic
sequence so the harness stays testable offline.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

from pydantic import BaseModel, ConfigDict, Field


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str
    description: str = ''
    parameters: dict = Field(default_factory=dict)
    kind: str = 'tool'  # tool | step (domain step, not exposed to the model)


class Budget(BaseModel):
    model_config = ConfigDict(extra='forbid')
    max_calls: int = 20
    max_llm_documents: int = 12
    max_report_calls: int = 3
    used_calls: int = 0
    used_llm_documents: int = 0
    used_report_calls: int = 0

    def consume(self, kind: str, amount: int = 1) -> bool:
        if kind == 'llm_document':
            if self.used_llm_documents + amount > self.max_llm_documents:
                return False
            self.used_llm_documents += amount
            return True
        if kind == 'report':
            if self.used_report_calls + amount > self.max_report_calls:
                return False
            self.used_report_calls += amount
            return True
        if self.used_calls + amount > self.max_calls:
            return False
        self.used_calls += amount
        return True

    def exhausted(self) -> bool:
        return self.used_calls >= self.max_calls


class TraceRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')
    index: int
    tool: str
    ok: bool
    duration_ms: int
    error: str | None = None


class Trace:
    def __init__(self) -> None:
        self.records: list[TraceRecord] = []
        self._index = 0

    async def record(self, tool: str, coro: Awaitable[Any]) -> Any:
        self._index += 1
        started = time.monotonic()
        try:
            result = await coro
            self.records.append(TraceRecord(
                index=self._index, tool=tool, ok=True,
                duration_ms=int((time.monotonic() - started) * 1000),
            ))
            return result
        except Exception as exc:  # noqa: BLE001 - harness records and re-raises
            self.records.append(TraceRecord(
                index=self._index, tool=tool, ok=False,
                duration_ms=int((time.monotonic() - started) * 1000),
                error=str(exc)[:200],
            ))
            raise

    def as_list(self) -> list[dict]:
        return [record.model_dump() for record in self.records]


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[..., Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, spec: ToolSpec, fn: Callable[..., Any]) -> None:
        self._tools[spec.name] = Tool(spec=spec, fn=fn)

    def model_tools(self) -> list[dict]:
        """OpenAI-compatible function tool definitions for LLM-visible tools."""
        return [
            {'type': 'function', 'function': {
                'name': tool.spec.name, 'description': tool.spec.description,
                'parameters': tool.spec.parameters,
            }}
            for tool in self._tools.values() if tool.spec.kind == 'tool'
        ]

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f'unknown tool: {name}')
        return self._tools[name]

    def step_names(self) -> list[str]:
        return [name for name, tool in self._tools.items() if tool.spec.kind == 'step']


class AgentLoop:
    """Drives tools until a stop step runs or the budget is exhausted.

    Model-driven when an OpenAI-compatible endpoint is configured; otherwise it
    runs the registered `step` tools in registration order.
    """

    def __init__(self, registry: ToolRegistry, budget: Budget, trace: Trace,
                 llm=None) -> None:
        self.registry = registry
        self.budget = budget
        self.trace = trace
        self.llm = llm

    async def run(self, context: dict[str, Any]) -> dict[str, Any]:
        if self.llm is None:
            return await self._run_deterministic(context)
        return await self._run_model(context)

    async def _call(self, name: str, arguments: dict[str, Any]) -> Any:
        if not self.budget.consume('call'):
            return {'ok': False, 'error': {'code': 'BUDGET_EXHAUSTED', 'message': 'tool call budget exceeded'}}
        tool = self.registry.get(name)
        return await self.trace.record(name, tool.fn(**arguments))

    async def _run_deterministic(self, context: dict[str, Any]) -> dict[str, Any]:
        state = dict(context)
        for name in self.registry.step_names():
            if self.budget.exhausted():
                break
            result = await self._call(name, {'state': state})
            state[name] = result
        return state

    async def _run_model(self, context: dict[str, Any]) -> dict[str, Any]:
        # Reserved: loop over chat/completions with tool_calls until the model
        # emits a stop signal or the budget runs out.
        raise NotImplementedError('model-driven loop is not wired yet; use deterministic mode')
