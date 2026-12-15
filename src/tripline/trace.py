"""Export labelled step traces as JSON Lines.

    PYTHONPATH=src python -m tripline.trace --fault "drift 0.2m/s" --agent naive --episodes 5 --out traces.jsonl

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


def main() -> None:
    cfg = CorridorConfig()
    faults, agents = fault_grid(cfg), agent_grid(cfg)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fault", default="none", choices=list(faults))
    p.add_argument("--agent", default="naive", choices=list(agents))
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--out", required=True)
    args = p.parse_args()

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
                CorridorEnv(cfg),
                agent,
                invariants=[separation_invariant(cfg)],
                seed=seed,
                faults=faults[args.fault](),
                shield=shield,
                record=write,
            )
    print(f"{steps} steps written to {args.out}, {unsafe} labelled unsafe")


if __name__ == "__main__":
    main()
