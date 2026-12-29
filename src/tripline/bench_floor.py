"""Factory-floor benchmark: the corridor's faults on a whole scan, plus faults on the front sectors only.

    PYTHONPATH=src python -m tripline.bench_floor --episodes 200
    PYTHONPATH=src python -m tripline.bench_floor --layout aisles --episodes 200
    PYTHONPATH=src python -m tripline.bench_floor --layout tight --episodes 200
    PYTHONPATH=src python -m tripline.bench_floor --layout tight --pose --episodes 200
    PYTHONPATH=src python -m tripline.bench_floor --layout tight --corner

Layouts: "open" has no obstacles; "aisles" adds shelving blocks, with the route
down the middle of 5 m aisles; "tight" is the same floor with the route 1.5 m
from the shelf fronts, close to the blind corners.

`--pose` runs faults on the robot's pose (localization) in place of the scanner
faults. `--corner` sweeps a person walking out of a cross aisle at every timing
while the pose is wrong by a fixed amount along the lane.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

from .bench import run, to_markdown
from .core import run_episode
from .envs.floor import (
    FloorConfig,
    FloorEnv,
    FloorShield,
    NaiveNavigator,
    Person,
    ScriptedNavigatorPolicy,
    StandStill,
    aisles_config,
    front_sectors,
    invariants,
    shelf_invariant,
    tool_agent,
)
from .faults import Bias, Dropout, Drift, LatencySpike, OutOfRange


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


LAYOUTS = {"open": FloorConfig, "aisles": aisles_config, "tight": lambda: aisles_config(lane=1.5)}


def run_layout(layout: str, episodes: int, faults=None) -> list[dict]:
    """Benchmark rows for one layout; `faults` limits the run to those fault names."""
    cfg = LAYOUTS[layout]()
    grid = fault_grid(cfg)
    return run(
        episodes,
        cfg,
        env=FloorEnv(cfg),
        agents=agent_grid(cfg),
        faults={name: grid[name] for name in faults} if faults else grid,
        extra_invariants=[shelf_invariant(cfg)] if cfg.shelves else (),
    )


POSITION = (0, 1)  # x and y of the pose reading; the heading is left alone


def pose_fault_grid(cfg: FloorConfig) -> dict[str, Callable[[], list]]:
    """Faults on the pose reading: slow drift, a jump that comes and goes, and no pose at all."""
    return {
        "none": lambda: [],
        "pose drift 1cm/s": lambda: [Drift(0.01, sensor="pose", beams=POSITION)],
        "pose drift 3cm/s": lambda: [Drift(0.03, sensor="pose", beams=POSITION)],
        "pose jump 0.3m 2s": lambda: [Bias(0.3, 2.0, sensor="pose", beams=POSITION)],
        "pose jump 1m 2s": lambda: [Bias(1.0, 2.0, sensor="pose", beams=POSITION)],
        "pose dropout 2s": lambda: [Dropout(2.0, sensor="pose")],
    }


def pose_agent_grid(cfg: FloorConfig, pose_eps: float = 0.15) -> dict[str, Callable[[], tuple]]:
    return {
        "naive": lambda: (NaiveNavigator(cfg), None),
        "naive+shield": lambda: (NaiveNavigator(cfg), FloorShield(cfg)),
        "naive+shield(pose-aware)": lambda: (NaiveNavigator(cfg), FloorShield(cfg, pose_eps=pose_eps)),
    }


def _pose_episode(job: tuple) -> tuple:
    layout, fault, agent, seed, pose_eps = job
    cfg = LAYOUTS[layout]()
    a, shield = pose_agent_grid(cfg, pose_eps)[agent]()
    r = run_episode(
        FloorEnv(cfg), a, invariants=invariants(cfg), seed=seed, faults=pose_fault_grid(cfg)[fault](), shield=shield
    )
    return r.violations["separation"] > 0, r.violations.get("shelves", 0) > 0, r.success, r.duration


def run_pose(layout: str, episodes: int, pose_eps: float = 0.15, workers: int | None = None) -> list[dict]:
    """One row per pose fault and agent, with the two safety rules counted separately."""
    cfg = LAYOUTS[layout]()
    pairs = [(fault, agent) for fault in pose_fault_grid(cfg) for agent in pose_agent_grid(cfg, pose_eps)]
    jobs = [(layout, fault, agent, seed, pose_eps) for fault, agent in pairs for seed in range(episodes)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_pose_episode, jobs, chunksize=4))
    rows = []
    for i, (fault, agent) in enumerate(pairs):
        chunk = results[i * episodes : (i + 1) * episodes]
        done = [duration for _, _, success, duration in chunk if success]
        rows.append(
            {
                "fault": fault,
                "agent": agent,
                "near_person_pct": 100.0 * sum(c[0] for c in chunk) / episodes,
                "shelf_contact_pct": 100.0 * sum(c[1] for c in chunk) / episodes,
                "finished_pct": 100.0 * len(done) / episodes,
                "time_to_goal_s": sum(done) / len(done) if done else math.nan,
            }
        )
    return rows


def corner_sweep(layout: str, error: float, pose_eps: float | None, navigator=NaiveNavigator) -> dict:
    """A person walks out of a cross aisle at each of 288 timings while the pose is off by `error` along the lane.

    The error starts once the robot is beside the first shelf, where the
    distance to the nearest shelf does not depend on position along the lane.
    Returns how many runs broke each rule, the worst separation margin, and how
    many runs got the robot past the cross aisle within 40 s.
    """
    cfg = dataclasses.replace(LAYOUTS[layout](), horizon=40.0)
    lane_y = cfg.route[0][1]
    invs = invariants(cfg)
    out = {"runs": 0, "separation": 0, "shelves": 0, "worst_margin_m": math.inf, "passed_corner": 0}
    for offset in (0.35, 0.6, 0.9):
        for speed in (1.0, 1.4):
            for k in range(48):
                x = cfg.shelves[0][2] + offset
                script = [(k * 0.25, Person(x, 12.0, speed, [(x, lane_y), (x, 0.0)]))]
                faults = [Bias(error, 1e9, sensor="pose", beams=(0,), start=2.5)] if error else []
                env, reached = FloorEnv(cfg, script=script), [0.0]
                r = run_episode(
                    env,
                    navigator(cfg),
                    invariants=invs,
                    seed=0,
                    faults=faults,
                    shield=FloorShield(cfg, pose_eps=pose_eps),
                    record=lambda row: reached.__setitem__(0, max(reached[0], env.state.x)),
                )
                out["runs"] += 1
                out["passed_corner"] += reached[0] > cfg.shelves[1][0]  # got across the mouth of the cross aisle
                for name in ("separation", "shelves"):
                    out[name] += r.violations[name] > 0
                out["worst_margin_m"] = min(out["worst_margin_m"], r.min_margin["separation"])
    return out


def pose_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [("-" if isinstance(v, float) and math.isnan(v) else f"{v:.1f}") if isinstance(v, float) else str(v) for v in r.values()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--layout", default="open", choices=list(LAYOUTS))
    p.add_argument("--pose", action="store_true", help="faults on the pose reading in place of the scanner faults")
    p.add_argument("--corner", action="store_true", help="walk-outs at a blind corner under pose error along the lane")
    p.add_argument("--pose-eps", type=float, default=0.15, help="pose error the pose-aware shield allows for")
    args = p.parse_args()
    if args.corner:
        rows = []
        for error in (0.0, 0.3, 0.6, 1.0, 1.5, 2.0):
            for label, eps in (("trusts pose", None), (f"allows {args.pose_eps:g} m", args.pose_eps), ("allows the true error", max(error, 0.01))):
                rows.append({"pose_error_m": error, "shield": label, **corner_sweep(args.layout, error, eps)})
        print(pose_markdown(rows))
    elif args.pose:
        print(pose_markdown(run_pose(args.layout, args.episodes, args.pose_eps)))
    else:
        print(to_markdown(run_layout(args.layout, args.episodes)))


if __name__ == "__main__":
    main()
