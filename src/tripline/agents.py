"""Adapters that turn a tool-calling policy (scripted or an LLM) into a harness agent.

Two facts about LLM planners are modelled explicitly, because both are hazards:

* they decide slowly and rarely (`Periodic`: one decision per period, applied
  after a think time, held in between);
* a decision can fail outright (`ToolAgent`: a bad or missing tool call holds
  the previous command and is counted).

A tool can also carry a contract. Its precondition is checked on what the
agent sensed before the call runs. A rejected call is repaired if the tool
says how (`repair` returns an input that is allowed), and otherwise replaced
by the agent's `on_reject` action. Its postcondition is checked at the next decision, against
what is sensed then. Both outcomes are counted and reported back to the policy
in its next observation, under `last_call`.

Contracts are checked once per decision, on sensed values. They do not watch
the plant between decisions; a shield does that.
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
    # pre(obs, input): why the call must not run now, or None if it may.
    pre: Callable[[dict, dict], str | None] | None = None
    # repair(obs, input): an input to run in place of a rejected one, or None to drop the call.
    repair: Callable[[dict, dict], dict | None] | None = None
    # post(obs_before, input, obs_after): why the call did not have its effect, or None.
    post: Callable[[dict, dict, dict], str | None] | None = None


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
        on_reject: Any = None,
    ):
        """`on_reject` is the action taken when a precondition rejects a call; None holds the last command."""
        self.policy, self.tools, self.render, self.initial = policy, list(tools), render, initial
        self.on_reject = on_reject
        self._by_name = {t.name: t for t in self.tools}
        self.reset_counts()

    def reset_counts(self) -> None:
        self.decisions = 0
        self.errors = 0
        self.rejected = 0
        self.post_failures = 0
        self._last = self.initial
        self._ran: tuple[Tool, dict, dict] | None = None  # last accepted call and what was sensed then
        self._feedback: dict | None = None

    def reset(self) -> None:
        self.reset_counts()
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def info(self) -> dict:
        return {
            "decisions": self.decisions,
            "decision_errors": self.errors,
            "calls_rejected": self.rejected,
            "post_failures": self.post_failures,
        }

    def act(self, obs: dict) -> Any:
        self.decisions += 1
        if self._ran is not None:
            tool, args, before = self._ran
            self._ran = None
            reason = tool.post(before, args, obs)
            if reason:
                self.post_failures += 1
                self._feedback = {"tool": tool.name, "input": args, "status": "postcondition failed", "reason": reason}
        rendered = self.render(obs)
        if self._feedback:
            rendered = {**rendered, "last_call": self._feedback}
            self._feedback = None
        try:
            call = self.policy(rendered, self.tools)
            tool = self._by_name[call.name]
            action = tool.to_action(call.input)
            reason = tool.pre(obs, call.input) if tool.pre else None
        except (PolicyError, KeyError, TypeError, ValueError):
            self.errors += 1
            return self._last
        args = dict(call.input)
        if reason:
            self.rejected += 1
            self._feedback = {"tool": tool.name, "input": args, "status": "rejected", "reason": reason}
            args = tool.repair(obs, args) if tool.repair else None
            if args is None:
                if self.on_reject is not None:
                    self._last = self.on_reject
                return self._last
            self._feedback["ran_instead"] = args
            action = tool.to_action(args)
        self._last = action
        if tool.post:
            self._ran = (tool, args, obs)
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

    def info(self) -> dict:
        return self.agent.info() if hasattr(self.agent, "info") else {}

    def act(self, obs: dict) -> Any:
        if self._k % self.period == 0:
            self._pending.append((self._k + self.latency, self.agent.act(obs)))
        while self._pending and self._pending[0][0] <= self._k:
            self._current = self._pending.pop(0)[1]
        self._k += 1
        return self._current
