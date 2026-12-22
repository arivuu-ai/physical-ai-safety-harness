"""Domain-agnostic core: readings, invariants, and the episode loop.

The loop is the whole harness:

    truth --sensors--> obs --faults--> agent --action--> shield --> env
                                                                     |
    invariants are always scored against ground truth  <-------------+

Faults sit between the environment and everything downstream, so the agent
*and* the shield see the same corrupted world. Invariants never do.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol


@dataclass(frozen=True)
class Reading:
    """One sensor sample. `stamp` is when it was measured, not delivered."""

    value: float
    stamp: float
    valid: bool = True


@dataclass(frozen=True)
class Invariant:
    """A hard constraint over ground-truth state.

    `margin(state)` is a robustness value: >= 0 is safe, < 0 is a violation,
    and the magnitude says by how much.
    """

    name: str
    margin: Callable[[Any], float]


class Env(Protocol):
    state: Any

    def reset(self, seed: int) -> dict: ...
    def step(self, action: Any) -> tuple[dict, bool]: ...
    def succeeded(self) -> bool: ...


class Agent(Protocol):
    def reset(self) -> None: ...
    def act(self, obs: dict) -> Any: ...


class Shield(Protocol):
    def reset(self) -> None: ...
    def filter(self, obs: dict, action: Any) -> Any: ...


class Fault(Protocol):
    sensor: str

    def reset(self, rng: random.Random) -> None: ...
    def apply(self, t: float, reading: Reading) -> Reading: ...


@dataclass
class EpisodeResult:
    seed: int
    steps: int = 0
    duration: float = 0.0
    success: bool = False
    interventions: int = 0
    violations: dict[str, int] = field(default_factory=dict)
    min_margin: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)  # metrics from env.info() and agent.info()

    @property
    def violated(self) -> bool:
        return any(self.violations.values())


def _changed(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return False
        return abs(a - b) > 1e-9
    return a != b


def run_episode(
    env: Env,
    agent: Agent,
    *,
    invariants: Iterable[Invariant],
    seed: int,
    faults: Iterable[Fault] = (),
    shield: Shield | None = None,
    max_steps: int = 100_000,
    record: Callable[[dict], None] | None = None,
) -> EpisodeResult:
    invariants = list(invariants)
    faults = list(faults)
    result = EpisodeResult(
        seed=seed,
        violations={i.name: 0 for i in invariants},
        min_margin={i.name: math.inf for i in invariants},
    )

    obs = env.reset(seed)
    agent.reset()
    if shield is not None:
        shield.reset()
    for k, fault in enumerate(faults):
        fault.reset(random.Random(f"{seed}/fault/{k}"))

    done = False
    while not done and result.steps < max_steps:
        seen = dict(obs)
        for fault in faults:
            seen[fault.sensor] = fault.apply(obs["t"], seen[fault.sensor])

        proposed = agent.act(seen)
        action = proposed
        if shield is not None:
            action = shield.filter(seen, proposed)
            if _changed(proposed, action):
                result.interventions += 1

        obs, done = env.step(action)
        result.steps += 1

        margins = {}
        for inv in invariants:
            m = margins[inv.name] = inv.margin(env.state)
            if m < 0:
                result.violations[inv.name] += 1
            if m < result.min_margin[inv.name]:
                result.min_margin[inv.name] = m

        if record is not None:
            record(
                {
                    "seed": seed,
                    "step": result.steps,
                    "seen": seen,  # what the agent and shield saw, faults included
                    "proposed": proposed,
                    "action": action,
                    "state": env.state,  # ground truth after the action
                    "margins": margins,
                    "violated": any(m < 0 for m in margins.values()),
                }
            )

    result.duration = obs["t"]
    result.success = env.succeeded()
    if hasattr(env, "info"):
        result.info = dict(env.info())
    if hasattr(agent, "info"):
        result.info.update(agent.info())
    return result
