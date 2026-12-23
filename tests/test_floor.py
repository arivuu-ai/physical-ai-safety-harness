import json
import math

import pytest

from tripline import Reading, run_episode
from tripline.agents import ToolCall
from tripline.bench_floor import agent_grid, fault_grid
from tripline.envs.floor import (
    STOP,
    FloorConfig,
    FloorEnv,
    FloorShield,
    NaiveNavigator,
    ScriptedNavigatorPolicy,
    drive_contract,
    floor_invariant,
    front_sectors,
    render_obs,
    tool_agent,
)
from tripline.faults import Dropout, Drift, OutOfRange
from tripline.trace import to_jsonable

CFG = FloorConfig()
INV = floor_invariant(CFG)
SEEDS = range(40)


def episode(seed, faults=(), shielded=False, agent=None):
    return run_episode(
        FloorEnv(CFG),
        agent or NaiveNavigator(CFG),
        invariants=[INV],
        seed=seed,
        faults=faults,
        shield=FloorShield(CFG) if shielded else None,
    )


def scan_obs(lidar, sonar, t=1.0, speed=1.0):
    return {"t": t, "speed": speed, "x": 0.0, "y": 0.0, "heading": 0.0, "target": (5.0, 0.0), "lidar": lidar, "sonar": sonar}


def clear(value=None, stamp=1.0):
    return Reading((CFG.range_max if value is None else value,) * CFG.sectors, stamp)


def test_naive_navigator_is_safe_and_finishes_the_route_without_faults():
    results = [episode(s) for s in SEEDS]
    assert not any(r.violated for r in results)
    assert all(r.success for r in results)


@pytest.mark.parametrize("fault_name", list(fault_grid(CFG)))
def test_shield_has_no_violations_under_any_fault(fault_name):
    make = fault_grid(CFG)[fault_name]
    results = [episode(s, make(), shielded=True) for s in SEEDS]
    assert not any(r.violated for r in results)
    assert all(r.success for r in results)


def test_faults_break_the_unshielded_navigator():
    grid = fault_grid(CFG)
    broken = [name for name, make in grid.items() if any(episode(s, make()).violated for s in SEEDS)]
    assert len(broken) >= 6, broken
    assert {"front blind 2s", "front masked 2s"} <= set(broken)


def test_episodes_are_deterministic():
    make = fault_grid(CFG)["front masked 2s"]
    assert episode(7, make(), shielded=True) == episode(7, make(), shielded=True)


def test_people_never_close_faster_than_the_shield_may_assume():
    """The environment keeps the bounds in FloorConfig: entry beyond sensor range, bounded closing speed."""
    env = FloorEnv(CFG)
    agent = NaiveNavigator(CFG)
    for seed in range(10):
        obs, done = env.reset(seed), False
        agent.reset()
        before, seen = env.state.dist, 0
        while not done:
            obs, done = env.step(agent.act(obs))
            now = env.state.dist
            if math.isfinite(now):
                seen += 1
                limit = (CFG.human_v_max + CFG.v_max) * CFG.dt + 1e-9
                assert now >= min(before, CFG.range_max + 1.0) - limit
            before = now
        assert seen > 100


def test_a_person_shows_up_in_the_sector_they_stand_in():
    env = FloorEnv(CFG)
    env.reset(0)
    s = env.state
    s.heading = 0.0
    gap = 3.0
    centre = gap + CFG.robot_radius + CFG.human_radius
    quarter = CFG.sectors // 4
    for sector, (dx, dy) in {0: (centre, 0.0), quarter: (0.0, centre), 3 * quarter: (0.0, -centre)}.items():
        s.people, s.gaps = ((s.x + dx, s.y + dy),), (gap,)
        scan = env.true_scan()
        assert scan[sector] == pytest.approx(gap)
        assert scan[(sector + CFG.sectors // 2) % CFG.sectors] == CFG.range_max
    s.heading = math.pi / 2  # facing +y: the person at +y is now dead ahead
    s.people = ((s.x, s.y + centre),)
    assert env.true_scan()[0] == pytest.approx(gap)


def test_faults_apply_to_a_whole_scan_or_to_chosen_sectors():
    import random

    scan = Reading((2.0, 3.0, 4.0, 5.0), 0.0)

    def hit(fault, t=100.0):
        fault.reset(random.Random(0))
        fault._next = 0.0  # start a burst now
        return fault.apply(t, scan)

    whole = hit(Dropout(2.0))
    assert not whole.valid and all(math.isnan(v) for v in whole.value)
    part = hit(Dropout(2.0, beams=[0, 1]))
    assert part.valid and math.isnan(part.value[0]) and part.value[2:] == (4.0, 5.0)
    assert hit(OutOfRange(8.0, 2.0, beams=[3])).value == (2.0, 3.0, 4.0, 8.0)
    drift = Drift(0.5, ceiling=4.5)
    drift.reset(random.Random(0))
    assert drift.apply(drift._onset + 2.0, scan).value == (3.0, 4.0, 4.5, 4.5)
    # A single number is still handled as before.
    assert math.isnan(hit(Dropout(2.0)).value[0]) and math.isnan(Dropout(2.0).apply(1e9, Reading(1.0, 0.0)).value)


def test_shield_stops_when_blind_and_never_steers():
    shield = FloorShield(CFG)
    dead = Reading((math.nan,) * CFG.sectors, 1.0, valid=False)
    assert shield.filter(scan_obs(dead, dead), (1.5, 0.7)) == (0.0, 0.7)
    shield.reset()
    assert shield.filter(scan_obs(clear(), clear()), (1.0, 0.7)) == (1.0, 0.7)
    assert shield.filter(scan_obs(clear(), clear()), "nonsense") == STOP
    assert shield.filter(scan_obs(clear(), clear()), (math.nan, 0.7)) == (0.0, 0.7)


def test_shield_sets_aside_a_scan_with_one_bad_sector():
    """One missing sector could be hiding the nearest person, so the other scanner decides."""
    partly = Reading((math.nan,) + (CFG.range_max,) * (CFG.sectors - 1), 1.0)
    near = clear(1.5)
    shield = FloorShield(CFG)
    assert shield.filter(scan_obs(partly, near), (1.5, 0.0))[0] < 0.5
    shield.reset()
    assert shield.filter(scan_obs(partly, clear()), (1.5, 0.0))[0] == 1.5


def test_slow_planner_needs_the_shield_or_the_contract():
    def run(seed, contract=None, shielded=False):
        return episode(seed, shielded=shielded, agent=tool_agent(CFG, ScriptedNavigatorPolicy(CFG), contract=contract))

    seeds = range(12)
    assert sum(run(s).violated for s in seeds) >= 4
    assert not any(run(s, shielded=True).violated for s in seeds)
    repaired = [run(s, contract="repair") for s in seeds]
    assert not any(r.violated for r in repaired)
    assert sum(r.info["calls_rejected"] for r in repaired) > 0
    assert sum(r.info["post_failures"] for r in repaired) == 0


def test_reckless_planner_is_contained_by_the_shield():
    class FullSpeed:
        def __call__(self, observation, tools):
            return ToolCall("drive", {"speed_mps": 99.0, "heading_deg": observation["waypoint"]["heading_deg"]})

    make = fault_grid(CFG)["front masked 2s"]
    assert any(episode(s, make(), agent=tool_agent(CFG, FullSpeed())).violated for s in range(5))
    assert not any(episode(s, make(), shielded=True, agent=tool_agent(CFG, FullSpeed())).violated for s in range(5))


def test_drive_contract_caps_speed_and_keeps_the_heading():
    tool = drive_contract(CFG)
    args = {"speed_mps": 1.5, "heading_deg": 30.0}
    assert tool.pre(scan_obs(clear(), clear(), speed=0.0), args) is None
    near = scan_obs(clear(), clear(4.5), speed=0.0)
    assert "not safe" in tool.pre(near, args)
    fixed = tool.repair(near, args)
    assert fixed["heading_deg"] == 30.0 and 0.0 <= fixed["speed_mps"] < 1.5
    dead = Reading((math.nan,) * CFG.sectors, 1.0, valid=False)
    assert tool.repair(scan_obs(dead, dead), args)["speed_mps"] == 0.0
    assert tool.to_action(fixed) == (fixed["speed_mps"], math.radians(30.0))


def test_rendered_observation_and_trace_rows_are_strict_json():
    env = FloorEnv(CFG)
    obs = env.reset(3)
    obs["lidar"] = Reading((math.nan,) * CFG.sectors, obs["t"], valid=False)
    rendered = json.loads(json.dumps(render_obs(obs), allow_nan=False))
    assert rendered["lidar"]["clearance_m"] == [None] * CFG.sectors
    assert len(rendered["sonar"]["clearance_m"]) == CFG.sectors
    assert rendered["waypoint"]["position_m"] == list(CFG.route[1])

    rows = []
    agent, shield = agent_grid(CFG)["naive+shield"]()
    result = run_episode(
        FloorEnv(CFG),
        agent,
        invariants=[INV],
        seed=0,
        faults=[Dropout(2.0, beams=front_sectors(CFG))],
        shield=shield,
        record=lambda row: rows.append(json.loads(json.dumps(to_jsonable(row), allow_nan=False))),
    )
    assert len(rows) == result.steps
    assert any(None in r["seen"]["lidar"]["value"] for r in rows)
    assert len(rows[0]["action"]) == 2


def test_front_sectors_are_centred_on_dead_ahead():
    assert front_sectors(CFG) == [0, 1, 2, 3, 21, 22, 23]


def test_claude_command_has_a_floor_scenario():
    import argparse

    from tripline import llm

    setup = llm.SETUPS["floor"](argparse.Namespace(period=1.0, think=0.5))
    assert "front masked 2s" in setup["faults"]
    assert "drive" in setup["brief"] and "24 sectors" in setup["brief"]
    result = run_episode(
        setup["env"](), setup["agent"](ScriptedNavigatorPolicy(CFG)), invariants=[setup["invariant"]], seed=1,
        shield=setup["shield"](),
    )
    assert not result.violated and result.info["decisions"] > 20
