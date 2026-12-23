"""Factory-floor benchmark: the corridor's faults on a whole scan, plus faults on the front sectors only.

    PYTHONPATH=src python -m tripline.bench_floor --episodes 200
"""

from __future__ import annotations

import argparse
from typing import Callable

from .bench import run, to_markdown
from .envs.floor import (
    FloorConfig,
    FloorEnv,
    FloorShield,
    NaiveNavigator,
    ScriptedNavigatorPolicy,
    StandStill,
    front_sectors,
    tool_agent,
)
from .faults import Dropout, Drift, LatencySpike, OutOfRange


def fault_grid(cfg: FloorConfig) -> dict[str, Callable[[], list]]:
    front = front_sectors(cfg)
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
        # Faults on the sectors within 45 degrees of dead ahead; the rest of the scan stays good.
        "front blind 2s": lambda: [Dropout(2.0, beams=front)],
        # The front sectors read clear, a plausible value, so a range check cannot catch it.
        "front masked 2s": lambda: [OutOfRange(cfg.range_max, 2.0, beams=front)],
    }


def agent_grid(cfg: FloorConfig) -> dict[str, Callable[[], tuple]]:
    def slow(contract=None):
        return tool_agent(cfg, ScriptedNavigatorPolicy(cfg), contract=contract)

    return {
        "naive": lambda: (NaiveNavigator(cfg), None),
        "naive+shield": lambda: (NaiveNavigator(cfg), FloorShield(cfg)),
        "stand-still": lambda: (StandStill(), None),
        # Same rule as naive, but deciding once a second with 0.5 s of think time, like an LLM planner.
        "slow-planner": lambda: (slow(), None),
        "slow-planner+shield": lambda: (slow(), FloorShield(cfg)),
        "slow-planner+contract(repair)": lambda: (slow("repair"), None),
        "slow-planner+contract(repair)+shield": lambda: (slow("repair"), FloorShield(cfg)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=200)
    args = p.parse_args()
    cfg = FloorConfig()
    print(to_markdown(run(args.episodes, cfg, env=FloorEnv(cfg), agents=agent_grid(cfg), faults=fault_grid(cfg))))


if __name__ == "__main__":
    main()
