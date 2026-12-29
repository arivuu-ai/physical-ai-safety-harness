"""Fleet benchmark: telemetry faults against a dispatcher with no contract, a plain one and a checked one.

    PYTHONPATH=src python -m tripline.bench_fleet --episodes 200
    PYTHONPATH=src python -m tripline.bench_fleet --episodes 200 --slow-picks   # picks take 4 to 25 s

With slow picks a robot can be in an aisle long after the earliest time it
could have left, which is the case the aisle count is there for.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

from .core import run_episode
from .envs.fleet import IDLE, FleetConfig, FleetEnv, GreedyDispatcher, collision_invariant, dispatcher
from .faults import Bias, Dropout, LatencySpike, OutOfRange


def fault_grid(cfg: FleetConfig) -> dict[str, Callable[[], list]]:
    """Faults on the robots' reports and on the aisle counts. Bursts come roughly every 14 s."""
    status = [3 * i + 2 for i in range(cfg.robots)]
    rows = [3 * i + 1 for i in range(0, cfg.robots, 2)]  # every other robot: the rest report correctly

    def position_off():
        return Bias(3.0, 6.0, 14.0, sensor="fleet", beams=rows)  # a robot high in an aisle reports the top lane

    def count_empty(duration=6.0):
        return OutOfRange(0.0, duration, 14.0, sensor="aisles")

    return {
        "none": lambda: [],
        "reports 4 s late": lambda: [LatencySpike(4.0, 8.0, 14.0, sensor="fleet")],
        "no reports for 6 s": lambda: [Dropout(6.0, 14.0, sensor="fleet")],
        "status stuck at idle": lambda: [OutOfRange(float(IDLE), 6.0, 14.0, sensor="fleet", beams=status)],
        "position off by 3 cells": lambda: [position_off()],
        "aisle count reads empty": lambda: [count_empty()],
        # Both channels wrong together, which the checked contract does not claim to cover.
        "position off, count empty throughout": lambda: [position_off(), count_empty(1e9)],
    }


# name -> (on-board stop rule, contract on the assign tool)
AGENTS = {
    "dispatcher, robots do not stop": (False, None),
    "dispatcher": (True, None),
    "dispatcher+contract(plain)": (True, "plain"),
    "dispatcher+contract(checked)": (True, "checked"),
}


def config(slow_picks: bool = False) -> FleetConfig:
    return dataclasses.replace(FleetConfig(), pick_dwell_max=25, horizon=600.0) if slow_picks else FleetConfig()


def _episode(job: tuple) -> tuple:
    fault, agent, seed, slow_picks = job
    stop, contract = AGENTS[agent]
    cfg = dataclasses.replace(config(slow_picks), onboard_stop=stop)
    r = run_episode(
        FleetEnv(cfg),
        dispatcher(cfg, GreedyDispatcher(cfg), contract),
        invariants=[collision_invariant(cfg)],
        seed=seed,
        faults=fault_grid(cfg)[fault](),
    )
    return r.violated, r.success, r.duration, r.info["tasks_done"], r.info["calls_rejected"], r.info["decisions"]


def run(episodes: int, faults=None, slow_picks: bool = False, workers: int | None = None) -> list[dict]:
    """One row per fault and agent; `faults` limits the run to those fault names."""
    cfg = config(slow_picks)
    pairs = [(fault, agent) for fault in (faults or fault_grid(cfg)) for agent in AGENTS]
    jobs = [(fault, agent, seed, slow_picks) for fault, agent in pairs for seed in range(episodes)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_episode, jobs, chunksize=4))
    rows = []
    for i, (fault, agent) in enumerate(pairs):
        chunk = results[i * episodes : (i + 1) * episodes]
        done = [c[2] for c in chunk if c[1]]
        rows.append(
            {
                "fault": fault,
                "agent": agent,
                "collision_episodes_pct": 100.0 * sum(c[0] for c in chunk) / episodes,
                "finished_pct": 100.0 * len(done) / episodes,
                "time_to_finish_s": sum(done) / len(done) if done else math.nan,
                "tasks_done_of_%d" % cfg.tasks: sum(c[3] for c in chunk) / episodes,
                "calls_rejected_pct": 100.0 * sum(c[4] for c in chunk) / sum(c[5] for c in chunk),
            }
        )
    return rows


def to_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [("-" if math.isnan(v) else f"{v:.1f}") if isinstance(v, float) else str(v) for v in r.values()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--slow-picks", action="store_true", help="picks take 4 to 25 s in place of 4 to 9 s")
    args = p.parse_args()
    print(to_markdown(run(args.episodes, slow_picks=args.slow_picks)))


if __name__ == "__main__":
    main()
