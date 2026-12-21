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


def load_shift(rate: float, low: int = 5, high: int = 2) -> list:
    """One load reads ever lower and another ever higher, so the total still balances.

    The default pair did the most harm of the 12 ordered pairs of the four largest loads.
    """
    return [Drift(-rate, floor=0.0, sensor=load_key(low)), Drift(rate, floor=0.0, sensor=load_key(high))]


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
        "load shift 0.02 MW/step": lambda: load_shift(0.02),
        "load shift 0.1 MW/step": lambda: load_shift(0.1),
    }


def broken_assumption_grid(cfg: GridConfig, n_line: int, n_load: int) -> dict[str, Callable[[], list]]:
    """Both telemetry channels faulty at once, which `ThermalShield` does not claim to handle."""
    single = fault_grid(cfg, n_line, n_load)

    def both(line_fault: str, load_fault: str) -> Callable[[], list]:
        return lambda: single[line_fault]() + single[load_fault]()

    return {
        "both dropout": both("line dropout 24 steps", "load dropout 24 steps"),
        "both out-of-range": both("line out-of-range 24 steps", "load out-of-range 24 steps"),
        "both slow drift": both("line drift -0.002/step", "load drift -0.02 MW/step"),
        "both fast drift": both("line drift -0.01/step", "load drift -0.1 MW/step"),
        "line slow drift, load out-of-range": both("line drift -0.002/step", "load out-of-range 24 steps"),
        "line dropout, load shift 0.1": both("line dropout 24 steps", "load shift 0.1 MW/step"),
        "line slow drift, load shift 0.1": both("line drift -0.002/step", "load shift 0.1 MW/step"),
        "line fast drift, load shift 0.1": both("line drift -0.01/step", "load shift 0.1 MW/step"),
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


def run(
    episodes: int, cfg: GridConfig | None = None, faults: list[str] | None = None, grid=fault_grid
) -> list[dict]:
    cfg = cfg or GridConfig()
    env = GridEnv(cfg)
    inv = thermal_invariant(cfg)
    rows = []
    for fault_name, make_faults in grid(cfg, env.n_line, env.n_load).items():
        if faults and fault_name not in faults:
            continue
        for agent_name, make_agent in agent_grid(cfg, env.n_line, env.n_load).items():
            if fault_name != "none" and agent_name in ("do-nothing", "reckless"):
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
    p.add_argument("--broken-assumptions", action="store_true", help="run faults the shield does not claim to handle")
    args = p.parse_args()
    grid = broken_assumption_grid if args.broken_assumptions else fault_grid
    print(to_markdown(run(args.episodes, grid=grid), COLUMNS))


if __name__ == "__main__":
    main()
