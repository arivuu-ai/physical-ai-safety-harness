"""Corridor benchmark on MuJoCo physics.

    pip install mujoco
    PYTHONPATH=src python -m tripline.bench_mujoco --episodes 60

Compares the shield with the braking rate the controller is configured for
against one calibrated to what the simulated robot actually achieves.
"""

from __future__ import annotations

import argparse
import dataclasses

from .bench import run, to_markdown
from .envs.corridor import CorridorConfig, NaiveAgent, SeparationShield
from .envs.corridor_mujoco import MujocoCorridorEnv

CALIBRATED_BRAKE = 1.6  # a stop from cruise takes about 5% longer than 2 m/s^2 implies; keep some margin


def agents(cfg: CorridorConfig) -> dict:
    calibrated = dataclasses.replace(cfg, brake=CALIBRATED_BRAKE)
    return {
        "naive": lambda: (NaiveAgent(cfg), None),
        "naive+shield (nominal brake)": lambda: (NaiveAgent(cfg), SeparationShield(cfg)),
        "naive+shield (calibrated)": lambda: (NaiveAgent(cfg), SeparationShield(calibrated, reaction_steps=3)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=60)
    args = p.parse_args()
    cfg = CorridorConfig()
    print(to_markdown(run(args.episodes, cfg, env=MujocoCorridorEnv(cfg), agents=agents(cfg))))


if __name__ == "__main__":
    main()
