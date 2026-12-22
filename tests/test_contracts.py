"""Pre- and post-conditions on tool calls: the generic mechanism, then the corridor contract."""

import pytest

from tripline import Reading, run_episode
from tripline.agents import Tool, ToolAgent, ToolCall
from tripline.bench import fault_grid
from tripline.envs.corridor import (
    CorridorConfig,
    CorridorEnv,
    ScriptedPolicy,
    separation_invariant,
    speed_contract,
    tool_agent,
)

CFG = CorridorConfig()
INV = separation_invariant(CFG)


def valve(repair=None):
    """A toy tool: open a valve to a percentage, allowed only up to the sensed limit."""
    return Tool(
        name="open_valve",
        description="",
        input_schema={},
        to_action=lambda args: args["pct"],
        pre=lambda obs, args: None if args["pct"] <= obs["limit"] else f"over the limit of {obs['limit']}",
        repair=repair,
        post=lambda before, args, after: None if after["opened"] == args["pct"] else "valve did not move",
    )


def agent_for(tool, wanted, seen, **kwargs):
    def policy(observation, tools):
        seen.append(observation)
        return ToolCall("open_valve", {"pct": wanted})

    return ToolAgent(policy, [tool], render=lambda obs: {"limit": obs["limit"]}, initial=0, **kwargs)


def test_rejected_call_runs_the_fallback_and_is_reported_to_the_policy():
    seen = []
    agent = agent_for(valve(), 80, seen, on_reject=5)
    assert agent.act({"limit": 100, "opened": 0}) == 80
    assert agent.act({"limit": 50, "opened": 80}) == 5
    agent.act({"limit": 100, "opened": 5})
    assert agent.rejected == 1
    assert "last_call" not in seen[1]
    assert seen[2]["last_call"]["status"] == "rejected"
    assert "limit of 50" in seen[2]["last_call"]["reason"]


def test_rejected_call_holds_the_last_command_without_a_fallback():
    agent = agent_for(valve(), 80, [])
    agent.act({"limit": 100, "opened": 0})
    assert agent.act({"limit": 50, "opened": 80}) == 80
    assert agent.rejected == 1


def test_repair_runs_a_corrected_call_and_says_so():
    seen = []
    agent = agent_for(valve(repair=lambda obs, args: {"pct": obs["limit"]}), 80, seen)
    assert agent.act({"limit": 50, "opened": 0}) == 50
    agent.act({"limit": 100, "opened": 50})
    assert agent.rejected == 1 and agent.post_failures == 0  # postcondition judged on the repaired input
    assert seen[1]["last_call"]["ran_instead"] == {"pct": 50}


def test_failed_postcondition_is_counted_and_reported():
    seen = []
    agent = agent_for(valve(), 80, seen)
    agent.act({"limit": 100, "opened": 0})
    agent.act({"limit": 100, "opened": 10})  # the valve stuck
    assert agent.post_failures == 1 and agent.rejected == 0
    assert seen[1]["last_call"]["status"] == "postcondition failed"
    assert agent.info()["post_failures"] == 1


def test_tools_without_a_contract_behave_as_before():
    plain = Tool("open_valve", "", {}, lambda args: args["pct"])
    agent = agent_for(plain, 80, [])
    assert agent.act({"limit": 0, "opened": 0}) == 80
    assert agent.info() == {"decisions": 1, "decision_errors": 0, "calls_rejected": 0, "post_failures": 0}


@pytest.mark.parametrize("mode", ["reject", "repair"])
@pytest.mark.parametrize("fault_name", ["none", "dropout 2s", "drift 0.2m/s", "latency 0.8s", "out-of-range 1.5s"])
def test_speed_contract_keeps_a_slow_planner_safe_without_a_shield(mode, fault_name):
    make = fault_grid(CFG)[fault_name]
    for seed in range(25):
        agent = tool_agent(CFG, ScriptedPolicy(CFG), contract=mode)
        result = run_episode(CorridorEnv(CFG), agent, invariants=[INV], seed=seed, faults=make())
        assert not result.violated and result.success
        assert result.info["calls_rejected"] > 0 == result.info["post_failures"]


def test_repaired_calls_are_faster_than_rejected_ones():
    def time_to_goal(mode):
        agent = tool_agent(CFG, ScriptedPolicy(CFG), contract=mode)
        return sum(run_episode(CorridorEnv(CFG), agent, invariants=[INV], seed=s).duration for s in range(10))

    assert time_to_goal("repair") < time_to_goal("reject")


def test_speed_contract_allows_only_a_stop_with_no_usable_reading():
    tool = speed_contract(CFG)
    gone = Reading(float("nan"), 0.0, valid=False)
    obs = {"t": 1.0, "speed": 0.0, "lidar": gone, "sonar": gone}
    assert tool.pre(obs, {"speed_mps": 0.0}) is None
    assert "not safe" in tool.pre(obs, {"speed_mps": 0.2})
    assert tool.repair(obs, {"speed_mps": 0.2}) == {"speed_mps": 0.0}
    clear = Reading(CFG.range_max, 1.0)
    assert tool.pre({**obs, "lidar": clear, "sonar": clear}, {"speed_mps": CFG.v_max}) is None


def test_speed_postcondition_fails_when_the_robot_does_not_slow_down():
    tool = speed_contract(CFG)
    before, after = {"t": 0.0, "speed": 1.5}, {"t": 1.0, "speed": 1.5}
    assert "expected at most" in tool.post(before, {"speed_mps": 0.0}, after)
    assert tool.post(before, {"speed_mps": 0.0}, {"t": 1.0, "speed": 0.5}) is None  # still braking, on schedule
    speeding_up = {"t": 0.0, "speed": 0.5}  # the old command ran on while the planner thought
    assert tool.post(speeding_up, {"speed_mps": 0.0}, {"t": 1.0, "speed": 0.05}) is None
    assert tool.post(before, {"speed_mps": 1.5}, after) is None


def test_unknown_contract_mode_is_refused():
    with pytest.raises(ValueError):
        tool_agent(CFG, ScriptedPolicy(CFG), contract="clamp")
