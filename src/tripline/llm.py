"""Claude as the planner, in the corridor, the factory floor or the grid scenario.

    pip install anthropic
    PYTHONPATH=src python -m tripline.llm --episodes 1 --fault "dropout 2s"
    PYTHONPATH=src python -m tripline.llm --scenario floor --episodes 1 --fault "front masked 2s"
    PYTHONPATH=src python -m tripline.llm --scenario aisles --episodes 1 --fault none
    PYTHONPATH=src python -m tripline.llm --scenario grid --episodes 1 --fault "load drift -0.1 MW/step"

The API key is read from a private file, ~/.config/tripline/anthropic_api_key
by default (see --key-file), not from ANTHROPIC_API_KEY. Keeping the key out
of the shell environment stops other tools, such as Claude Code, from billing
their own usage to it.

Every decision is one API call, so a run costs money. Corridor and floor: roughly
one call per simulated second, per episode, per arm (unshielded and shielded). Grid: one
call per 5-minute step while an outage is requested or running, which is
about 150 to 250 calls per one-day episode, per arm.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import time
from collections import deque
from typing import Sequence

from .agents import PolicyError, Tool, ToolCall
from .bench import fault_grid, summarize, to_markdown
from .core import run_episode
DEFAULT_KEY_FILE = "~/.config/tripline/anthropic_api_key"


def read_key(path: str = DEFAULT_KEY_FILE) -> str:
    """The API key in `path`. Refuses a missing or empty file, or one that other users can read."""
    path = os.path.expanduser(path)
    try:
        mode = os.stat(path).st_mode
    except FileNotFoundError:
        raise SystemExit(
            f"No API key file at {path}. Store one in a terminal of your own:\n"
            f"  mkdir -p {os.path.dirname(path)}\n"
            f"  read -rs -p 'Paste key: ' k && printf '%s' \"$k\" > {path} && unset k && echo\n"
            f"  chmod 600 {path}"
        ) from None
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"{path} can be read by other users; run: chmod 600 {path}")
    with open(path) as f:
        key = f.read().strip()
    if not key:
        raise SystemExit(f"{path} is empty")
    return key


from .envs.corridor import (  # noqa: E402
    CorridorConfig,
    CorridorEnv,
    SeparationShield,
    describe_task,
    separation_invariant,
    tool_agent,
)


class ClaudePolicy:
    """One stateless Messages API call per decision, with a short window of past observations."""

    def __init__(
        self,
        system: str,
        model: str = "claude-opus-5-5",
        effort: str = "low",
        history: int = 5,
        client=None,
    ):
        import anthropic

        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.system, self.model, self.effort = system, model, effort
        self._recent: deque[dict] = deque(maxlen=history)
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.seconds = 0.0

    def reset(self) -> None:
        self._recent.clear()

    def __call__(self, observation: dict, tools: Sequence[Tool]) -> ToolCall:
        anthropic = self._anthropic
        self._recent.append(observation)
        started = time.monotonic()
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4096,
                # If a safety classifier declines the request, the API retries it on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": self.effort},
                system=self.system,
                tools=[
                    {
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.input_schema,
                        "strict": True,
                    }
                    for t in tools
                ],
                messages=[
                    {"role": "user", "content": json.dumps({"observations": list(self._recent)})}
                ],
            )
        except anthropic.RateLimitError as e:
            raise PolicyError("rate limited") from e
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                raise PolicyError(f"server error {e.status_code}") from e
            raise  # bad request, auth, missing model: a setup problem, not a decision failure
        except anthropic.APIConnectionError as e:
            raise PolicyError("connection error") from e
        finally:
            self.calls += 1
            self.seconds += time.monotonic() - started

        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        if response.stop_reason == "refusal":
            raise PolicyError("refused")
        for block in response.content:
            if block.type == "tool_use":
                return ToolCall(block.name, dict(block.input))
        raise PolicyError(f"no tool call (stop_reason={response.stop_reason})")


def corridor_setup(args) -> dict:
    cfg = CorridorConfig()
    return {
        "faults": fault_grid(cfg),
        "brief": describe_task(cfg, args.period, args.think),
        "invariant": separation_invariant(cfg),
        "env": lambda: CorridorEnv(cfg),
        "agent": lambda policy: tool_agent(cfg, policy, args.period, args.think),
        "shield": lambda: SeparationShield(cfg),
        "summarize": summarize,
        "columns": None,
    }


def floor_setup(args, layout: str = "open") -> dict:
    from . import bench_floor
    from .envs import floor

    cfg = bench_floor.LAYOUTS[layout]()
    return {
        "faults": bench_floor.fault_grid(cfg),
        "brief": floor.describe_task(cfg, args.period, args.think),
        "invariant": floor.floor_invariant(cfg),
        "env": lambda: floor.FloorEnv(cfg),
        "agent": lambda policy: floor.tool_agent(cfg, policy, args.period, args.think),
        "shield": lambda: floor.FloorShield(cfg),
        "extra_invariants": [floor.shelf_invariant(cfg)] if cfg.shelves else [],
        "summarize": summarize,
        "columns": None,
    }


def grid_setup(args) -> dict:
    from . import bench_grid
    from .envs import grid

    cfg = grid.GridConfig()
    env = grid.GridEnv(cfg)
    return {
        "faults": bench_grid.fault_grid(cfg, env.n_line, env.n_load),
        "brief": grid.describe_task(cfg),
        "invariant": grid.thermal_invariant(cfg),
        "env": lambda: env,
        "agent": lambda policy: grid.tool_operator(policy),
        "shield": lambda: grid.ThermalShield(cfg, env.n_line, env.n_load),
        "summarize": bench_grid.summarize,
        "columns": bench_grid.COLUMNS,
    }


SETUPS = {
    "corridor": corridor_setup,
    "floor": floor_setup,
    "aisles": lambda args: floor_setup(args, "aisles"),
    "grid": grid_setup,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="corridor", choices=list(SETUPS))
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--fault", default=None, help="fault name from the scenario's benchmark; default: dropout 2s or none")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="low")
    p.add_argument("--period", type=float, default=1.0, help="corridor and floor: seconds between decisions")
    p.add_argument("--think", type=float, default=0.5, help="corridor and floor: simulated seconds from observation to action")
    p.add_argument("--key-file", default=DEFAULT_KEY_FILE, help="private file holding the API key")
    args = p.parse_args()

    setup = SETUPS[args.scenario](args)
    fault = args.fault or ("none" if args.scenario == "grid" else "dropout 2s")
    if fault not in setup["faults"]:
        p.error(f"unknown fault {fault!r}; choose from: {', '.join(setup['faults'])}")

    import anthropic

    client = anthropic.Anthropic(api_key=read_key(args.key_file))
    inv = setup["invariant"]
    extra = setup.get("extra_invariants", [])
    policy = ClaudePolicy(setup["brief"], args.model, args.effort, client=client)
    rows, totals = [], {"decisions": 0, "decision_errors": 0, "calls_rejected": 0, "post_failures": 0}
    for label, shielded in (("claude", False), ("claude+shield", True)):
        results = []
        for seed in range(args.episodes):
            result = run_episode(
                setup["env"](),
                setup["agent"](policy),
                invariants=[inv, *extra],
                seed=seed,
                faults=setup["faults"][fault](),
                shield=setup["shield"]() if shielded else None,
            )
            results.append(result)
            for key in totals:
                totals[key] += result.info.get(key, 0)
        rows.append({"fault": fault, "agent": label, **setup["summarize"](results, inv.name)})

    print(to_markdown(rows, setup["columns"]) if setup["columns"] else to_markdown(rows))
    print(
        f"\n{policy.calls} API calls; of {totals['decisions']} decisions, {totals['decision_errors']} failed and held "
        f"the previous command, {totals['calls_rejected']} were rejected by a precondition and "
        f"{totals['post_failures']} failed a postcondition; "
        f"{policy.seconds / max(policy.calls, 1):.2f} s mean wall time per call, "
        f"{policy.input_tokens} input / {policy.output_tokens} output tokens ({args.model}, effort {args.effort})"
    )


if __name__ == "__main__":
    main()
