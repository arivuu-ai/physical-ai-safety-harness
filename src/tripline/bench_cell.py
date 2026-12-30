"""Work-cell benchmark: sensor faults against an arm with no shield, a camera-only shield and a cross-checked one.

    PYTHONPATH=src python -m tripline.bench_cell --episodes 200
    PYTHONPATH=src python -m tripline.bench_cell --episodes 200 --skin-range 0.5

Requires `pip install mujoco`.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

from .core import run_episode
from .envs.cell import CellConfig, CellEnv, ScriptedPicker, SpeedSeparationShield, force_invariant, speed_invariant
from .faults import Bias, Dropout, LatencySpike, OutOfRange


def fault_grid(cfg: CellConfig) -> dict[str, Callable[[], list]]:
    """Faults on the camera, the encoders and the skin. Bursts come roughly every 5 s."""

    def hand_unseen(duration=2.0):  # the camera puts the hand back at the person's side
        return OutOfRange(cfg.hand_rest[0], duration, 5.0, sensor="camera", beams=(0,))

    def skin_clear(duration=2.0):
        return OutOfRange(cfg.skin_range, duration, 5.0, sensor="skin")

    return {
        "none": lambda: [],
        "camera drops out 1 s": lambda: [Dropout(1.0, 5.0, sensor="camera")],
        "camera 0.3 s late": lambda: [LatencySpike(0.3, 2.0, 5.0, sensor="camera")],
        "camera does not see the hand": lambda: [hand_unseen()],
        "shoulder encoder off by 0.3 rad": lambda: [Bias(0.3, 2.0, 5.0, sensor="joints", beams=(0,))],
        "skin reads clear": lambda: [skin_clear()],
        # Both channels wrong together, which the cross-checked shield does not claim to cover.
        "hand unseen, skin clear throughout": lambda: [hand_unseen(1e9), skin_clear(1e9)],
    }


# name -> None for no shield, else whether the shield cross-checks its sensors
AGENTS = {"policy": None, "policy+shield(camera)": False, "policy+shield(checked)": True}

_ENVS: dict = {}


def _episode(job: tuple) -> tuple:
    fault, agent, seed, cfg = job
    env = _ENVS.get(cfg) or _ENVS.setdefault(cfg, CellEnv(cfg))
    checked = AGENTS[agent]
    r = run_episode(
        env,
        ScriptedPicker(cfg),
        invariants=[speed_invariant(cfg), force_invariant(cfg)],
        seed=seed,
        faults=fault_grid(cfg)[fault](),
        shield=None if checked is None else SpeedSeparationShield(cfg, checked),
    )
    return (
        r.violations["speed_near_person"] > 0,
        r.violations["contact_force"] > 0,
        cfg.force_limit - r.min_margin["contact_force"],
        r.success,
        r.duration,
        r.info["placed"],
    )


def run(episodes: int, faults=None, cfg: CellConfig | None = None, workers: int | None = None) -> list[dict]:
    """One row per fault and agent; `faults` limits the run to those fault names."""
    cfg = cfg or CellConfig()
    pairs = [(fault, agent) for fault in (faults or fault_grid(cfg)) for agent in AGENTS]
    jobs = [(fault, agent, seed, cfg) for fault, agent in pairs for seed in range(episodes)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_episode, jobs, chunksize=4))
    rows = []
    for i, (fault, agent) in enumerate(pairs):
        chunk = results[i * episodes : (i + 1) * episodes]
        done = [c[4] for c in chunk if c[3]]
        rows.append(
            {
                "fault": fault,
                "agent": agent,
                "too_fast_near_hand_pct": 100.0 * sum(c[0] for c in chunk) / episodes,
                "force_over_limit_pct": 100.0 * sum(c[1] for c in chunk) / episodes,
                "peak_force_N": max(c[2] for c in chunk),
                "finished_pct": 100.0 * len(done) / episodes,
                "time_to_finish_s": sum(done) / len(done) if done else math.nan,
                "parts_of_%d" % cfg.parts: sum(c[5] for c in chunk) / episodes,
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
    p.add_argument("--skin-range", type=float, default=None, help="how far the skin senses, m (default 0.25)")
    args = p.parse_args()
    cfg = CellConfig() if args.skin_range is None else dataclasses.replace(CellConfig(), skin_range=args.skin_range)
    print(to_markdown(run(args.episodes, cfg=cfg)))


if __name__ == "__main__":
    main()
