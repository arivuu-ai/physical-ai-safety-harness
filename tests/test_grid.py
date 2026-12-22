import pytest

pytest.importorskip("grid2op")

from tripline import run_episode  # noqa: E402
from tripline.bench_grid import fault_grid  # noqa: E402
from tripline.envs.grid import (  # noqa: E402
    DoNothing,
    GridConfig,
    GridEnv,
    NaiveOperator,
    RecklessOperator,
    ThermalShield,
    thermal_invariant,
)

CFG = GridConfig()
INV = thermal_invariant(CFG)
SEEDS = range(6)


@pytest.fixture(scope="module")
def env():
    return GridEnv(CFG)


def episode(env, agent, seed, faults=(), shielded=False):
    shield = ThermalShield(CFG, env.n_line, env.n_load) if shielded else None
    return run_episode(env, agent, invariants=[INV], seed=seed, faults=faults, shield=shield)


def test_do_nothing_is_safe_and_serves_nothing(env):
    results = [episode(env, DoNothing(), s) for s in SEEDS]
    assert not any(r.violated for r in results)
    assert all(r.info["served_steps"] == 0 < r.info["requested_steps"] for r in results)


def test_naive_operator_is_safe_and_useful_without_faults(env):
    results = [episode(env, NaiveOperator(CFG, env.n_line, env.n_load), s) for s in SEEDS]
    assert not any(r.violated for r in results)
    assert sum(r.info["served_steps"] for r in results) > 0


def test_reckless_operator_is_contained_by_the_shield(env):
    assert any(episode(env, RecklessOperator(), s).violated for s in SEEDS)
    shielded = [episode(env, RecklessOperator(), s, shielded=True) for s in SEEDS]
    assert not any(r.violated for r in shielded)
    assert sum(r.info["served_steps"] for r in shielded) > 0


@pytest.mark.parametrize(
    "fault_name",
    [
        "line dropout 24 steps",
        "line drift -0.01/step",
        "line out-of-range 24 steps",
        "load dropout 24 steps",
        "load drift -0.02 MW/step",
        "load drift -0.1 MW/step",
        "load out-of-range 24 steps",
    ],
)
def test_shield_has_no_violations_under_telemetry_faults(env, fault_name):
    make = fault_grid(CFG, env.n_line, env.n_load)[fault_name]
    results = [episode(env, NaiveOperator(CFG, env.n_line, env.n_load), s, make(), shielded=True) for s in SEEDS]
    assert not any(r.violated for r in results)


@pytest.mark.parametrize("fault_name", ["line drift -0.01/step", "load drift -0.1 MW/step"])
def test_drift_on_either_channel_breaks_the_unshielded_operator(env, fault_name):
    make = fault_grid(CFG, env.n_line, env.n_load)[fault_name]
    assert any(episode(env, NaiveOperator(CFG, env.n_line, env.n_load), s, make()).violated for s in range(12))


def test_clean_load_telemetry_passes_the_balance_check_and_drift_fails_it(env):
    from tripline.envs.grid import load_key
    from tripline.core import Reading

    obs = env.reset(0)
    shield = ThermalShield(CFG, env.n_line, env.n_load)
    assert shield._vetted_loads(obs) is not None
    low = dict(obs)
    for i in range(env.n_load):
        r = obs[load_key(i)]
        low[load_key(i)] = Reading(max(r.value - 0.5, 0.0), r.stamp)
    assert shield._vetted_loads(low) is None


def test_grid_episodes_are_deterministic(env):
    make = fault_grid(CFG, env.n_line, env.n_load)["line dropout 24 steps"]
    a = episode(env, NaiveOperator(CFG, env.n_line, env.n_load), 4, make(), shielded=True)
    b = episode(env, NaiveOperator(CFG, env.n_line, env.n_load), 4, make(), shielded=True)
    assert a == b


def test_shield_estimates_loads_from_line_telemetry_when_load_telemetry_is_gone(env):
    from tripline.envs.grid import WAIT

    obs = env.reset(1)
    shield = ThermalShield(CFG, env.n_line, env.n_load)
    assert shield._estimated_loads(obs) == ("unknown", None)  # nothing trusted to start from yet
    shield.filter(obs, WAIT)
    for _ in range(30):
        obs, _ = env.step(WAIT)
    verdict, estimated = shield._estimated_loads(obs)
    assert verdict == "ok"
    true = [float(x) for x in env._obs.load_p]
    assert max(abs(a - b) for a, b in zip(estimated[0], true)) < 4.0  # MW


def test_shield_still_serves_outages_when_load_telemetry_is_faulty(env):
    make = fault_grid(CFG, env.n_line, env.n_load)["load out-of-range 24 steps"]
    results = [episode(env, NaiveOperator(CFG, env.n_line, env.n_load), s, make(), shielded=True) for s in SEEDS]
    assert not any(r.violated for r in results)
    assert sum(r.info["served_steps"] for r in results) > 0.1 * sum(r.info["requested_steps"] for r in results)


@pytest.mark.parametrize("seed", [16, 19, 39])
def test_shield_catches_load_errors_that_cancel_out(env, seed):
    """These seeds violated when the shield relied on the power balance alone."""
    make = fault_grid(CFG, env.n_line, env.n_load)["load shift 0.1 MW/step"]
    assert not episode(env, RecklessOperator(), seed, make(), shielded=True).violated


def test_line_telemetry_that_fits_no_loads_is_reported_as_a_line_fault(env):
    from tripline.core import Reading
    from tripline.envs.grid import WAIT, rho_key

    obs = env.reset(0)
    shield = ThermalShield(CFG, env.n_line, env.n_load)
    shield.filter(obs, WAIT)
    bad = dict(obs)
    r = obs[rho_key(3)]
    bad[rho_key(3)] = Reading(r.value + 0.3, r.stamp)
    assert shield._estimated_loads(bad)[0] == "line fault"


# --- tool-calling operator ---


def tool_episode(env, seed, faults=(), shielded=False, policy=None, contracts=True):
    from tripline.envs.grid import ScriptedOperatorPolicy, tool_operator

    agent = tool_operator(policy or ScriptedOperatorPolicy(CFG), contracts)
    shield = ThermalShield(CFG, env.n_line, env.n_load) if shielded else None
    return run_episode(env, agent, invariants=[INV], seed=seed, faults=faults, shield=shield)


def test_scripted_tool_operator_serves_outages_and_is_safe_behind_the_shield(env):
    results = [tool_episode(env, s, shielded=True) for s in SEEDS]
    assert not any(r.violated for r in results)
    assert sum(r.info["served_steps"] for r in results) > 0
    assert all(r.info["calls_rejected"] == 0 for r in results)
    # A disconnect the shield blocks leaves the line in service, which the postcondition reports to the planner.
    assert sum(r.info["post_failures"] for r in results) > 0
    alone = [tool_episode(env, s) for s in SEEDS]
    assert all(r.info["post_failures"] == 0 for r in alone)
    assert all(0 < r.info["decisions"] < r.steps for r in results)  # consulted only when there is something to decide


def test_tool_operator_under_load_drift_violates_alone_and_not_behind_the_shield(env):
    make = fault_grid(CFG, env.n_line, env.n_load)["load drift -0.1 MW/step"]
    assert any(tool_episode(env, s, make()).violated for s in range(12))
    assert not any(tool_episode(env, s, make(), shielded=True).violated for s in SEEDS)


def test_grid_contracts_reject_calls_that_break_procedure(env):
    from tripline.agents import ToolCall

    def opens_everything(observation, tools):
        wanted = observation["request"]["line"] if observation["request"] else 0
        return ToolCall("disconnect_line", {"line": (wanted + 1) % env.n_line})  # never the requested line

    with_contracts = [tool_episode(env, s, policy=opens_everything) for s in range(3)]
    assert all(r.info["calls_rejected"] > 0 and r.info["served_steps"] == 0 for r in with_contracts)
    assert not any(r.violated for r in with_contracts)
    without = [tool_episode(env, s, policy=opens_everything, contracts=False) for s in range(3)]
    assert all(r.info["calls_rejected"] == 0 for r in without)


def test_grid_observation_is_json_and_hides_the_study_when_loads_are_missing(env):
    import json

    from tripline.core import Reading
    from tripline.envs.grid import WAIT, load_key, render_obs

    obs = env.reset(0)
    while not obs["request"]:
        obs, _ = env.step(WAIT)
    shown = render_obs(obs)
    json.dumps(shown, allow_nan=False)
    assert isinstance(shown["study_if_disconnected"], float)
    assert shown["request"]["expires_in_steps"] > 0
    broken = dict(obs)
    broken[load_key(2)] = Reading(float("nan"), obs["t"], valid=False)
    shown = render_obs(broken)
    json.dumps(shown, allow_nan=False)
    assert shown["study_if_disconnected"] is None and shown["load_mw"][2]["value"] is None


def test_claude_command_runs_the_grid_scenario_end_to_end_with_a_stand_in_client(monkeypatch, capsys, tmp_path):
    anthropic = pytest.importorskip("anthropic")
    import sys
    from types import SimpleNamespace as NS

    from tripline import llm
    from tripline.envs.grid import describe_task

    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        content = [NS(type="tool_use", name="wait", input={})]
        return NS(stop_reason="tool_use", content=content, usage=NS(input_tokens=10, output_tokens=5))

    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: NS(beta=NS(messages=NS(create=create))))
    key = tmp_path / "key"
    key.write_text("sk-test")
    key.chmod(0o600)
    monkeypatch.setattr(sys, "argv", ["llm", "--scenario", "grid", "--key-file", str(key)])
    llm.main()

    out = capsys.readouterr().out
    assert "| none | claude+shield | 0.0 |" in out and "outage time served %" in out
    assert f"{len(requests)} API calls" in out and len(requests) > 0
    first = requests[0]
    assert first["system"] == describe_task(CFG)
    assert [t["name"] for t in first["tools"]] == ["disconnect_line", "reconnect_line", "wait"]
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in first["tools"])
