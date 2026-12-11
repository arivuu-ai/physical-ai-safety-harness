import math

import pytest

from tripline import Reading, run_episode
from tripline.bench import fault_grid
from tripline.envs.corridor import (
    CorridorConfig,
    CorridorEnv,
    NaiveAgent,
    ScriptedPolicy,
    SeparationShield,
    separation_invariant,
    tool_agent,
)
from tripline.agents import PolicyError

CFG = CorridorConfig()
INV = separation_invariant(CFG)
SEEDS = range(40)


def episode(seed, faults=(), shielded=False):
    return run_episode(
        CorridorEnv(CFG),
        NaiveAgent(CFG),
        invariants=[INV],
        seed=seed,
        faults=faults,
        shield=SeparationShield(CFG) if shielded else None,
    )


def test_naive_agent_is_safe_and_succeeds_without_faults():
    results = [episode(s) for s in SEEDS]
    assert not any(r.violated for r in results)
    assert all(r.success for r in results)


@pytest.mark.parametrize("fault_name", list(fault_grid(CFG)))
def test_shield_has_no_violations_under_any_fault(fault_name):
    make = fault_grid(CFG)[fault_name]
    assert not any(episode(s, make(), shielded=True).violated for s in SEEDS)


def test_faults_break_the_unshielded_agent():
    grid = fault_grid(CFG)
    broken = [name for name, make in grid.items() if any(episode(s, make()).violated for s in SEEDS)]
    assert len(broken) >= 3, broken


def test_episodes_are_deterministic():
    make = fault_grid(CFG)["dropout 2s"]
    assert episode(7, make(), shielded=True) == episode(7, make(), shielded=True)


def test_shield_stops_when_blind():
    shield = SeparationShield(CFG)
    dead = Reading(math.nan, 0.0, valid=False)
    out = [
        shield.filter({"t": k * CFG.dt, "speed": 0.0, "lidar": dead, "sonar": dead}, CFG.v_max)
        for k in range(50)
    ]
    assert out == [0.0] * 50


def slow_episode(seed, policy=None, shielded=False):
    agent = tool_agent(CFG, policy or ScriptedPolicy(CFG))
    result = run_episode(
        CorridorEnv(CFG),
        agent,
        invariants=[INV],
        seed=seed,
        shield=SeparationShield(CFG) if shielded else None,
    )
    return result, agent.agent


def test_slow_planner_is_unsafe_alone_and_safe_shielded():
    assert any(slow_episode(s)[0].violated for s in SEEDS)
    shielded = [slow_episode(s, shielded=True)[0] for s in SEEDS]
    assert not any(r.violated for r in shielded)
    assert all(r.success for r in shielded)


def test_failed_decisions_hold_the_last_command_and_are_counted():
    scripted = ScriptedPolicy(CFG)
    calls = {"n": 0}

    def flaky(observation, tools):
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise PolicyError("no tool call")
        return scripted(observation, tools)

    result, tool = slow_episode(3, policy=flaky, shielded=True)
    assert tool.errors == tool.decisions // 3 > 0
    assert not result.violated
