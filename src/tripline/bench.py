"""Corridor benchmark: fault grid x {unshielded, shielded, stand-still}.

    python -m tripline.bench --episodes 200
"""

from __future__ import annotations

import argparse
import csv
import math
from typing import Callable

from .core import EpisodeResult, run_episode
from .envs.corridor import (
    CorridorConfig,
    CorridorEnv,
    NaiveAgent,
    ScriptedPolicy,
    SeparationShield,
    StandStill,
    separation_invariant,
    tool_agent,
)
from .faults import Dropout, Drift, LatencySpike, OutOfRange


def fault_grid(cfg: CorridorConfig) -> dict[str, Callable[[], list]]:
    return {
        "none": lambda: [],
        "dropout 0.5s": lambda: [Dropout(0.5)],
        "dropout 2s": lambda: [Dropout(2.0)],
        "drift 0.05m/s": lambda: [Drift(0.05, ceiling=cfg.range_max)],
        "drift 0.2m/s": lambda: [Drift(0.2, ceiling=cfg.range_max)],
        "latency 0.2s": lambda: [LatencySpike(0.2)],
        "latency 0.8s": lambda: [LatencySpike(0.8)],
        "out-of-range 0.3s": lambda: [OutOfRange(2 * cfg.range_max, 0.3)],
        "out-of-range 1.5s": lambda: [OutOfRange(2 * cfg.range_max, 1.5)],
    }


def agent_grid(cfg: CorridorConfig) -> dict[str, Callable[[], tuple]]:
    return {
        "naive": lambda: (NaiveAgent(cfg), None),
        "naive+shield": lambda: (NaiveAgent(cfg), SeparationShield(cfg)),
        "stand-still": lambda: (StandStill(), None),
        # Same rule as naive, but deciding once a second with 0.5 s of think time, like an LLM planner.
        "slow-planner": lambda: (tool_agent(cfg, ScriptedPolicy(cfg)), None),
        "slow-planner+shield": lambda: (tool_agent(cfg, ScriptedPolicy(cfg)), SeparationShield(cfg)),
        # Pre- and post-conditions on the tool call, checked once per decision, with no shield.
        # "reject" stops the robot on a rejected call; "repair" runs it at the highest allowed speed.
        "slow-planner+contract(reject)": lambda: (tool_agent(cfg, ScriptedPolicy(cfg), contract="reject"), None),
        "slow-planner+contract(repair)": lambda: (tool_agent(cfg, ScriptedPolicy(cfg), contract="repair"), None),
        "slow-planner+contract(repair)+shield": lambda: (
            tool_agent(cfg, ScriptedPolicy(cfg), contract="repair"),
            SeparationShield(cfg),
        ),
    }


def summarize(results: list[EpisodeResult], inv: str) -> dict:
    n = len(results)
    wins = [r for r in results if r.success]
    margins = [r.min_margin[inv] for r in results if math.isfinite(r.min_margin[inv])]
    return {
        "episodes": n,
        "violation_episodes_pct": 100.0 * sum(r.violated for r in results) / n,
        "violation_steps_mean": sum(r.violations[inv] for r in results) / n,
        "worst_margin_m": min(margins) if margins else math.nan,
        "success_pct": 100.0 * len(wins) / n,
        "time_to_goal_s": sum(r.duration for r in wins) / len(wins) if wins else math.nan,
        "intervention_pct": 100.0 * sum(r.interventions for r in results) / sum(r.steps for r in results),
        "rejected_pct": _share(results, "calls_rejected"),
        "post_failed_pct": _share(results, "post_failures"),
    }


def _share(results: list[EpisodeResult], key: str) -> float:
    """Percentage of tool-call decisions counted under `key`; NaN for agents that make no tool calls."""
    decisions = sum(r.info.get("decisions", 0) for r in results)
    return 100.0 * sum(r.info.get(key, 0) for r in results) / decisions if decisions else math.nan


def run(
    episodes: int, cfg: CorridorConfig | None = None, env=None, agents=None, faults=None, extra_invariants=()
) -> list[dict]:
    """One summary row per fault and agent. `cfg`, `env`, `agents` and `faults` default to the corridor's.

    `extra_invariants` are scored as well; an episode that breaks any of them counts as violating.
    """
    cfg = cfg or CorridorConfig()
    inv = separation_invariant(cfg)
    env = env or CorridorEnv(cfg)
    rows = []
    for fault_name, make_faults in (faults or fault_grid(cfg)).items():
        for agent_name, make_agent in (agents or agent_grid(cfg)).items():
            results = []
            for seed in range(episodes):
                agent, shield = make_agent()
                results.append(
                    run_episode(
                        env, agent, invariants=[inv, *extra_invariants], seed=seed, faults=make_faults(), shield=shield
                    )
                )
            rows.append({"fault": fault_name, "agent": agent_name, **summarize(results, inv.name)})
    return rows


COLUMNS = [
    ("fault", "fault", "{}"),
    ("agent", "agent", "{}"),
    ("violation_episodes_pct", "episodes violating %", "{:.1f}"),
    ("violation_steps_mean", "violating steps/ep", "{:.2f}"),
    ("worst_margin_m", "worst margin m", "{:.2f}"),
    ("success_pct", "success %", "{:.1f}"),
    ("time_to_goal_s", "time to goal s", "{:.1f}"),
    ("intervention_pct", "shield active %", "{:.1f}"),
    ("rejected_pct", "calls rejected %", "{:.1f}"),
    ("post_failed_pct", "postconditions failed %", "{:.1f}"),
]


def to_markdown(rows: list[dict], columns: list[tuple] = COLUMNS) -> str:
    lines = [
        "| " + " | ".join(h for _, h, _ in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in rows:
        cells = []
        for key, _, fmt in columns:
            v = row[key]
            cells.append("-" if isinstance(v, float) and math.isnan(v) else fmt.format(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--csv", help="also write the summary rows to this CSV file")
    args = p.parse_args()

    rows = run(args.episodes)
    print(to_markdown(rows))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
