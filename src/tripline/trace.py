"""Export labelled step traces as JSON Lines.

    PYTHONPATH=src python -m tripline.trace --fault "drift 0.2m/s" --agent naive --episodes 5 --out traces.jsonl
    PYTHONPATH=src python -m tripline.trace --scenario floor --fault "front masked 2s" --out floor.jsonl

Each line is one control step: what the agent saw (faults included), what it
proposed, what was actuated, the ground-truth state afterwards, and whether
any invariant was violated. Non-finite numbers are written as null.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from typing import Any

from .bench import agent_grid, fault_grid
from .core import run_episode
from .envs.corridor import CorridorConfig, CorridorEnv, separation_invariant


def to_jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    return value


def scenario(name: str) -> tuple:
    """Environment factory, invariants, faults and agents for the corridor or a factory-floor layout."""
    if name in ("floor", "aisles"):
        from . import bench_floor
        from .envs import floor

        cfg = bench_floor.LAYOUTS["open" if name == "floor" else name]()
        return (
            lambda: floor.FloorEnv(cfg),
            floor.invariants(cfg),
            bench_floor.fault_grid(cfg),
            bench_floor.agent_grid(cfg),
        )
    cfg = CorridorConfig()
    return lambda: CorridorEnv(cfg), [separation_invariant(cfg)], fault_grid(cfg), agent_grid(cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="corridor", choices=["corridor", "floor", "aisles"])
    p.add_argument("--fault", default="none")
    p.add_argument("--agent", default="naive")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    make_env, invariants, faults, agents = scenario(args.scenario)
    if args.fault not in faults:
        p.error(f"unknown fault {args.fault!r}; choose from: {', '.join(faults)}")
    if args.agent not in agents:
        p.error(f"unknown agent {args.agent!r}; choose from: {', '.join(agents)}")

    steps = unsafe = 0
    with open(args.out, "w") as f:

        def write(row: dict) -> None:
            nonlocal steps, unsafe
            steps += 1
            unsafe += row["violated"]
            f.write(json.dumps({"fault": args.fault, "agent": args.agent, **to_jsonable(row)}, allow_nan=False) + "\n")

        for seed in range(args.episodes):
            agent, shield = agents[args.agent]()
            run_episode(
                make_env(),
                agent,
                invariants=invariants,
                seed=seed,
                faults=faults[args.fault](),
                shield=shield,
                record=write,
            )
    print(f"{steps} steps written to {args.out}, {unsafe} labelled unsafe")


if __name__ == "__main__":
    main()
