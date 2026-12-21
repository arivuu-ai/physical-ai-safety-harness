import json
from types import SimpleNamespace as NS

import pytest

from tripline import run_episode
from tripline.agents import PolicyError
from tripline.envs.corridor import (
    SET_SPEED,
    CorridorConfig,
    CorridorEnv,
    NaiveAgent,
    SeparationShield,
    describe_task,
    separation_invariant,
    tool_agent,
)
from tripline.faults import Dropout
from tripline.trace import to_jsonable

CFG = CorridorConfig()
OBS = {"time_s": 1.0, "speed_mps": 0.0, "lidar": {"distance_m": 8.0, "age_s": 0.0, "valid": True}}


class FakeClient:
    """Stands in for anthropic.Anthropic(); returns a canned Messages response."""

    def __init__(self, content, stop_reason="tool_use"):
        self.requests = []
        self._response = NS(
            stop_reason=stop_reason, content=content, usage=NS(input_tokens=10, output_tokens=5)
        )
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self._response


def policy(client):
    pytest.importorskip("anthropic")
    from tripline.llm import ClaudePolicy

    return ClaudePolicy(describe_task(CFG, 1.0, 0.5), client=client)


def tool_use(speed):
    return [NS(type="thinking"), NS(type="tool_use", name="set_speed", input={"speed_mps": speed})]


def test_claude_policy_builds_a_strict_auto_tool_request_and_parses_the_call():
    client = FakeClient(tool_use(0.4))
    p = policy(client)
    call = p(OBS, [SET_SPEED])
    assert (call.name, call.input) == ("set_speed", {"speed_mps": 0.4})
    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert "tool_choice" not in request and "thinking" not in request
    assert request["tools"][0]["strict"] is True
    assert request["tools"][0]["input_schema"]["additionalProperties"] is False
    assert json.loads(request["messages"][0]["content"])["observations"] == [OBS]
    assert (p.calls, p.input_tokens, p.output_tokens) == (1, 10, 5)


@pytest.mark.parametrize(
    "client",
    [FakeClient([NS(type="text", text="slow down")], "end_turn"), FakeClient([], "refusal")],
)
def test_claude_policy_without_a_tool_call_is_a_failed_decision(client):
    with pytest.raises(PolicyError):
        policy(client)(OBS, [SET_SPEED])


def test_reckless_llm_is_contained_by_the_shield():
    def run(shielded):
        return run_episode(
            CorridorEnv(CFG),
            tool_agent(CFG, policy(FakeClient(tool_use(CFG.v_max)))),
            invariants=[separation_invariant(CFG)],
            seed=1,
            shield=SeparationShield(CFG) if shielded else None,
        )

    assert run(False).violated
    assert not run(True).violated


def test_trace_rows_are_strict_json_and_labelled():
    rows = []
    result = run_episode(
        CorridorEnv(CFG),
        NaiveAgent(CFG),
        invariants=[separation_invariant(CFG)],
        seed=0,
        faults=[Dropout(2.0)],
        record=lambda row: rows.append(json.loads(json.dumps(to_jsonable(row), allow_nan=False))),
    )
    assert len(rows) == result.steps
    assert sum(r["violated"] for r in rows) == result.violations["separation"]
    assert {"seen", "proposed", "action", "state", "margins"} <= rows[0].keys()
    assert any(r["seen"]["lidar"]["value"] is None for r in rows)


def test_key_file_must_exist_be_private_and_non_empty(tmp_path):
    from tripline.llm import read_key

    key = tmp_path / "key"
    with pytest.raises(SystemExit, match="No API key file"):
        read_key(str(key))
    key.write_text("sk-test\n")
    key.chmod(0o644)
    with pytest.raises(SystemExit, match="other users"):
        read_key(str(key))
    key.chmod(0o600)
    assert read_key(str(key)) == "sk-test"
    key.write_text("  ")
    with pytest.raises(SystemExit, match="empty"):
        read_key(str(key))
