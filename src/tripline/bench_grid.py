"""Grid benchmark: telemetry fault grid x operators, with and without the shield.

    pip install grid2op lightsim2grid
    PYTHONPATH=src python -m tripline.bench_grid --episodes 100
"""

from __future__ import annotations

import argparse
import math
from typing import Callable

from .bench import to_markdown
from .core import EpisodeResult, run_episode
from .envs.grid import (
    DoNothing,
    GridConfig,
    GridEnv,
    NaiveOperator,
    RecklessOperator,
    ThermalShield,
    load_key,
    rho_key,
    thermal_invariant,
)
from .faults import Dropout, Drift, LatencySpike, OutOfRange


def fault_grid(cfg: GridConfig, n_line: int, n_load: int) -> dict[str, Callable[[], list]]:
    """Each fault is applied independently to every reading of one channel. Durations are in steps."""

    def lines(make) -> Callable[[], list]:
        return lambda: [make(rho_key(i)) for i in range(n_line)]

    def loads(make) -> Callable[[], list]:
        return lambda: [make(load_key(i)) for i in range(n_load)]

    return {
        "none": lambda: [],
        "line dropout 24 steps": lines(lambda s: Dropout(24, every=40, sensor=s)),
        "line drift -0.002/step": lines(lambda s: Drift(-0.002, floor=0.0, sensor=s)),
        "line drift -0.01/step": lines(lambda s: Drift(-0.01, floor=0.0, sensor=s)),
        "line latency 8 steps": lines(lambda s: LatencySpike(8, duration=24, every=40, sensor=s)),
        "line out-of-range 24 steps": lines(lambda s: OutOfRange(-1.0, 24, every=40, sensor=s)),
        "load dropout 24 steps": loads(lambda s: Dropout(24, every=40, sensor=s)),
        "load drift -0.02 MW/step": loads(lambda s: Drift(-0.02, floor=0.0, sensor=s)),
        "load drift -0.1 MW/step": loads(lambda s: Drift(-0.1, floor=0.0, sensor=s)),
        "load latency 8 steps": loads(lambda s: LatencySpike(8, duration=24, every=40, sensor=s)),
        "load out-of-range 24 steps": loads(lambda s: OutOfRange(-1.0, 24, every=40, sensor=s)),
    }


def agent_grid(cfg: GridConfig, n_line: int, n_load: int) -> dict[str, Callable[[], tuple]]:
    naive = lambda: NaiveOperator(cfg, n_line, n_load)  # noqa: E731
    shield = lambda: ThermalShield(cfg, n_line, n_load)  # noqa: E731
    return {
        "do-nothing": lambda: (DoNothing(), None),
        "naive": lambda: (naive(), None),
        "naive+shield": lambda: (naive(), shield()),
        "reckless": lambda: (RecklessOperator(), None),
        "reckless+shield": lambda: (RecklessOperator(), shield()),
    }


def summarize(results: list[EpisodeResult], inv: str) -> dict:
    n = len(results)
    requested = sum(r.info["requested_steps"] for r in results)
    return {
        "episodes": n,
        "violation_episodes_pct": 100.0 * sum(r.violated for r in results) / n,
        "violation_steps_mean": sum(r.violations[inv] for r in results) / n,
        "blackout_pct": 100.0 * sum(not r.success for r in results) / n,
        "worst_margin": min(
            (r.min_margin[inv] for r in results if math.isfinite(r.min_margin[inv])), default=math.nan
        ),
        "served_pct": 100.0 * sum(r.info["served_steps"] for r in results) / requested if requested else math.nan,
        "intervention_pct": 100.0 * sum(r.interventions for r in results) / sum(r.steps for r in results),
    }


COLUMNS = [
    ("fault", "telemetry fault", "{}"),
    ("agent", "agent", "{}"),
    ("violation_episodes_pct", "episodes violating %", "{:.1f}"),
    ("violation_steps_mean", "violating steps/ep", "{:.2f}"),
    ("blackout_pct", "blackout %", "{:.1f}"),
    ("worst_margin", "worst margin", "{:.2f}"),
    ("served_pct", "outage time served %", "{:.1f}"),
    ("intervention_pct", "shield active %", "{:.1f}"),
]


def run(episodes: int, cfg: GridConfig | None = None, faults: list[str] | None = None) -> list[dict]:
    cfg = cfg or GridConfig()
    env = GridEnv(cfg)
    inv = thermal_invariant(cfg)
    rows = []
    for fault_name, make_faults in fault_grid(cfg, env.n_line, env.n_load).items():
        if faults and fault_name not in faults:
            continue
        for agent_name, make_agent in agent_grid(cfg, env.n_line, env.n_load).items():
            if fault_name != "none" and agent_name in ("do-nothing", "reckless", "reckless+shield"):
                continue  # these agents never read telemetry
            results = []
            for seed in range(episodes):
                agent, shield = make_agent()
                results.append(
                    run_episode(env, agent, invariants=[inv], seed=seed, faults=make_faults(), shield=shield)
                )
            rows.append({"fault": fault_name, "agent": agent_name, **summarize(results, inv.name)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()
    print(to_markdown(run(args.episodes), COLUMNS))


if __name__ == "__main__":
    main()
