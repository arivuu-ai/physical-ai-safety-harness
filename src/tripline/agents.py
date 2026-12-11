"""Adapters that turn a tool-calling policy (scripted or an LLM) into a harness agent.

Two facts about LLM planners are modelled explicitly, because both are hazards:

* they decide slowly and rarely (`Periodic`: one decision per period, applied
  after a think time, held in between);
* a decision can fail outright (`ToolAgent`: a bad or missing tool call holds
  the previous command and is counted).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    to_action: Callable[[dict], Any]


@dataclass(frozen=True)
class ToolCall:
    name: str
    input: dict


class PolicyError(Exception):
    """The policy produced no usable tool call for this decision."""


class Policy(Protocol):
    def __call__(self, observation: dict, tools: Sequence[Tool]) -> ToolCall: ...


class ToolAgent:
    def __init__(
        self,
        policy: Policy,
        tools: Sequence[Tool],
        render: Callable[[dict], dict],
        initial: Any = 0.0,
    ):
        self.policy, self.tools, self.render, self.initial = policy, list(tools), render, initial
        self._by_name = {t.name: t for t in self.tools}
        self.decisions = 0
        self.errors = 0
        self._last = initial

    def reset(self) -> None:
        self._last = self.initial
        self.decisions = 0
        self.errors = 0
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def act(self, obs: dict) -> Any:
        self.decisions += 1
        try:
            call = self.policy(self.render(obs), self.tools)
            self._last = self._by_name[call.name].to_action(call.input)
        except (PolicyError, KeyError, TypeError, ValueError):
            self.errors += 1
        return self._last


class Periodic:
    """Run a slow agent every `period_steps`; apply each decision `latency_steps` later."""

    def __init__(self, agent, period_steps: int, latency_steps: int = 0, initial: Any = 0.0):
        self.agent, self.period, self.latency, self.initial = agent, period_steps, latency_steps, initial
        self.reset_state()

    def reset_state(self) -> None:
        self._k = 0
        self._current = self.initial
        self._pending: list[tuple[int, Any]] = []

    def reset(self) -> None:
        self.agent.reset()
        self.reset_state()

    def act(self, obs: dict) -> Any:
        if self._k % self.period == 0:
            self._pending.append((self._k + self.latency, self.agent.act(obs)))
        while self._pending and self._pending[0][0] <= self._k:
            self._current = self._pending.pop(0)[1]
        self._k += 1
        return self._current
