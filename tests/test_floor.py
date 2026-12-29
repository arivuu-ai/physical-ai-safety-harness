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
    return {"t": t, "speed": speed, "pose": Reading((0.0, 0.0, 0.0), t), "target": (5.0, 0.0), "lidar": lidar, "sonar": sonar}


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


# --- shelves, occlusion and blind corners -----------------------------------

from tripline.bench_floor import LAYOUTS  # noqa: E402
from tripline.envs.floor import (  # noqa: E402
    Person,
    aisles_config,
    blocked,
    invariants,
    reveal_clearance,
    shelf_clearance,
)

AISLES = aisles_config()
TIGHT = aisles_config(lane=1.5)


def aisle_episode(cfg, seed, faults=(), shielded=False, agent=None, script=None):
    return run_episode(
        FloorEnv(cfg, script=script),
        agent or NaiveNavigator(cfg),
        invariants=invariants(cfg),
        seed=seed,
        faults=faults,
        shield=FloorShield(cfg) if shielded else None,
    )


def test_a_shelf_blocks_the_line_of_sight_through_it_only():
    assert blocked(AISLES, 2.5, 10.0, 11.25, 10.0)  # across the first block
    assert not blocked(AISLES, 2.5, 2.5, 27.5, 2.5)  # along the main aisle
    assert not blocked(AISLES, 11.25, 2.5, 11.25, 17.5)  # up a cross aisle
    assert not blocked(AISLES, 5.0, 2.0, 5.0, 18.0)  # sliding along a face does not count
    assert not blocked(FloorConfig(), 0.0, 0.0, 20.0, 10.0)


def test_hidden_people_are_not_scanned_and_do_not_count():
    behind = [(0.0, Person(11.25, 10.0, 1.0, [(11.25, 10.0), (11.25, 10.1)], pause=1e9))]
    env = FloorEnv(AISLES, script=behind)
    env.reset(0)
    obs, _ = env.step(STOP)
    assert env.state.people and env.state.dist == math.inf  # robot at (2.5, 2.5): the first block is in the way
    assert min(obs["lidar"].value) > AISLES.range_max - 0.1
    env.state.x = 11.25  # at the mouth of the cross aisle the same person is in plain view
    obs, _ = env.step(STOP)
    assert env.state.dist == pytest.approx(7.5 - AISLES.robot_radius - AISLES.human_radius)
    assert min(obs["lidar"].value) < AISLES.range_max - 0.5


def test_reveal_clearance_is_short_beside_a_blind_corner_and_long_facing_an_open_aisle():
    assert reveal_clearance(FloorConfig(), 3.0, 3.0) == math.inf
    beside = reveal_clearance(TIGHT, 9.0, 3.5)  # one metre before the first cross aisle, 1.5 m from the shelves
    assert 1.5 < beside < 2.0
    assert reveal_clearance(AISLES, 9.0, 2.5) > beside + 0.8  # the middle of the aisle sees further round the corner
    assert reveal_clearance(AISLES, 11.25, 2.5) > 6.0  # looking straight up the cross aisle


@pytest.mark.parametrize("cfg", [AISLES, TIGHT], ids=["aisles", "tight"])
def test_people_come_into_view_no_nearer_than_the_shield_assumes(cfg):
    """What the blind-corner bound rests on: hidden people are beyond `reveal_clearance`, and stay off the shelves."""
    env, agent = FloorEnv(cfg), NaiveNavigator(cfg)
    limit = (cfg.human_v_max + cfg.v_max) * cfg.dt + 1e-9
    reveals = 0
    for seed in range(15):
        obs, done = env.reset(seed), False
        agent.reset()
        while not done:
            s = env.state
            before = min(s.dist, reveal_clearance(cfg, s.x, s.y), cfg.range_max + 1.0)
            hidden = s.dist == math.inf and bool(s.people)
            obs, done = env.step(agent.act(obs))
            assert env.state.dist >= before - limit
            reveals += hidden and math.isfinite(env.state.dist)
            for px, py in env.state.people:
                for x0, y0, x1, y1 in cfg.shelves:
                    inside = x0 - cfg.human_shelf_gap < px < x1 + cfg.human_shelf_gap
                    assert not (inside and y0 - cfg.human_shelf_gap < py < y1 + cfg.human_shelf_gap)
    assert reveals > 20


@pytest.mark.parametrize("fault_name", list(fault_grid(AISLES)))
def test_shield_has_no_violations_among_shelves_under_any_fault(fault_name):
    make = fault_grid(AISLES)[fault_name]
    results = [aisle_episode(AISLES, s, make(), shielded=True) for s in range(20)]
    assert not any(r.violated for r in results)
    assert all(r.success for r in results)


@pytest.mark.parametrize("fault_name", ["none", "dropout 2s", "latency 0.8s", "front masked 2s"])
def test_shield_has_no_violations_in_the_tight_lane(fault_name):
    make = fault_grid(TIGHT)[fault_name]
    results = [aisle_episode(TIGHT, s, make(), shielded=True) for s in range(20)]
    assert not any(r.violated for r in results)
    assert all(r.success for r in results)


def test_a_person_stepping_out_catches_the_unshielded_robot_in_the_tight_lane():
    """No sensor fault: the person walks down a cross aisle close to the shelf and steps out as the robot passes."""
    cfg = aisles_config(lane=1.5, horizon=40.0)
    x = 10.35
    caught = 0
    for speed in (1.0, 1.4):
        for k in range(48):
            script = [(0.25 * k, Person(x, 12.0, speed, [(x, 3.5), (x, 0.0)]))]
            caught += aisle_episode(cfg, 0, script=script).violated
            assert not aisle_episode(cfg, 0, script=script, shielded=True).violated
    assert caught >= 1


def test_shield_slows_at_a_blind_corner_with_both_scanners_clear():
    shield = FloorShield(TIGHT)
    clear_scan = Reading((TIGHT.range_max,) * TIGHT.sectors, 1.0)
    obs = {**scan_obs(clear_scan, clear_scan), "pose": Reading((9.0, 3.5, 0.0), 1.0)}
    assert 0.2 < shield.filter(obs, (1.5, 0.0))[0] < 1.0
    shield.reset()
    assert shield.filter({**obs, "pose": Reading((11.25, 3.5, 0.0), 1.0)}, (1.5, 0.0))[0] == 1.5  # in line with the cross aisle nothing is hidden


def test_shield_stops_a_planner_that_steers_into_a_shelf():
    class IntoTheShelf:
        def __call__(self, observation, tools):
            return ToolCall("drive", {"speed_mps": 1.5, "heading_deg": 45.0})

    cfg = aisles_config(horizon=30.0)
    bare = aisle_episode(cfg, 0, agent=tool_agent(cfg, IntoTheShelf()), script=[])
    assert bare.violations["shelves"] > 0
    held = aisle_episode(cfg, 0, agent=tool_agent(cfg, IntoTheShelf()), script=[], shielded=True)
    assert not held.violated and 0.0 <= held.min_margin["shelves"] < 0.3


def test_a_once_a_second_contract_cannot_pass_a_blind_corner():
    """It must assume a hidden person walks for the whole second the command is held, so it never moves on."""
    cfg = aisles_config(horizon=120.0)
    env = FloorEnv(cfg)
    result = run_episode(
        env, tool_agent(cfg, ScriptedNavigatorPolicy(cfg), contract="repair"), invariants=invariants(cfg), seed=0
    )
    assert not result.violated and not result.success
    assert env.state.waypoint == 1 and env.state.x < 10.0  # stuck before the first cross aisle


def test_aisle_layouts_are_wired_into_the_commands():
    import argparse

    from tripline import llm, trace

    assert set(LAYOUTS) == {"open", "aisles", "tight"}
    setup = llm.SETUPS["aisles"](argparse.Namespace(period=1.0, think=0.5))
    assert "Shelving blocks" in setup["brief"] and [i.name for i in setup["extra_invariants"]] == ["shelves"]
    make_env, invs, faults, agents = trace.scenario("aisles")
    assert [i.name for i in invs] == ["separation", "shelves"] and "front masked 2s" in faults
    rendered = json.loads(json.dumps(render_obs(make_env().reset(0), AISLES), allow_nan=False))
    assert rendered["shelf_clearance_m"] == pytest.approx(shelf_clearance(AISLES, 2.5, 2.5), abs=0.01)
    assert rendered["nearest_hidden_place_m"] > 5.0


# --- localization: the pose as a reading that can be wrong --------------------

import random  # noqa: E402

from tripline.bench_floor import corner_sweep  # noqa: E402
from tripline.envs.floor import pose_of, reveal_lower  # noqa: E402
from tripline.faults import Bias  # noqa: E402


def test_pose_is_a_reading_and_bad_poses_are_refused():
    cfg = aisles_config()
    obs = FloorEnv(cfg).reset(0)
    assert pose_of(obs) == (cfg.route[0][0], cfg.route[0][1], 0.0)
    assert abs(obs["shelf"].value - shelf_clearance(cfg, *cfg.route[0])) <= cfg.shelf_eps
    assert pose_of({"pose": Reading((1.0, math.nan, 0.0), 0.0)}) is None
    assert pose_of({"pose": Reading((1.0, 2.0, 0.0), 0.0, valid=False)}) is None
    assert "shelf" not in FloorEnv(FloorConfig()).reset(0)


def test_bias_fault_offsets_chosen_elements_during_a_burst():
    fault = Bias(0.5, 2.0, sensor="pose", beams=(0,), start=1.0)
    fault.reset(random.Random(0))
    reading = Reading((3.0, 4.0, 0.1), 0.0)
    assert fault.apply(0.5, reading).value == (3.0, 4.0, 0.1)
    assert fault.apply(1.5, reading).value == (3.5, 4.0, 0.1)
    assert fault.apply(3.5, reading).value == (3.0, 4.0, 0.1)


def test_reveal_lower_covers_every_place_within_the_pose_error():
    cfg, rng = aisles_config(), random.Random(1)
    for eps in (0.05, 0.15, 0.5):
        for _ in range(3000):
            qx, qy = rng.uniform(0.5, 29.5), rng.uniform(0.5, 19.5)
            a, r = rng.uniform(0.0, 2.0 * math.pi), eps * math.sqrt(rng.random())
            px, py = qx + r * math.cos(a), qy + r * math.sin(a)
            if shelf_clearance(cfg, px, py) < 0.0:
                continue
            # Sampled, so it can fall short by a little; the shield's 0.1 m margin covers this.
            assert reveal_lower(cfg, qx, qy, eps) <= reveal_clearance(cfg, px, py) + 0.03


def test_a_hidden_person_is_never_nearer_than_the_shelf_reading_allows():
    """The bound the shield falls back on when it doubts the pose, checked on the truth."""
    for cfg in (aisles_config(), aisles_config(lane=1.5)):
        for seed in range(6):
            env = FloorEnv(cfg)
            agent = NaiveNavigator(cfg)
            obs, done = env.reset(seed), False
            agent.reset()
            while not done:
                obs, done = env.step(agent.act(obs))
                s = env.state
                bound = s.shelf + cfg.human_shelf_gap - cfg.human_radius
                for (px, py), gap in zip(s.people, s.gaps):
                    if math.isinf(gap):
                        hidden = math.hypot(px - s.x, py - s.y) - cfg.robot_radius - cfg.human_radius
                        assert hidden >= bound - 1e-9


def test_shield_stops_when_it_has_no_pose_to_go_on():
    cfg = aisles_config()
    obs = FloorEnv(cfg).reset(0)
    lost = {**obs, "pose": Reading((math.nan,) * 3, obs["t"], valid=False)}
    assert FloorShield(cfg).filter(lost, (1.0, 0.0))[0] == 0.0
    blind = {**lost, "shelf": Reading(math.nan, obs["t"], valid=False)}
    assert FloorShield(cfg, pose_eps=0.15).filter(blind, (1.0, 0.0))[0] == 0.0
    # With the shelf measured it can still creep in the wide lane.
    assert FloorShield(cfg, pose_eps=0.15).filter(lost, (1.0, 0.0))[0] > 0.0


def test_pose_aware_shield_notices_a_pose_that_disagrees_with_the_shelf_reading():
    cfg = aisles_config()
    obs = FloorEnv(cfg).reset(0)
    x, y, heading = obs["pose"].value
    shield = FloorShield(cfg, pose_eps=0.15)
    shield.filter(obs, (1.0, 0.0))
    assert shield.pose_doubted == 0
    shield.filter({**obs, "pose": Reading((x + 1.0, y + 1.0, heading), obs["t"])}, (1.0, 0.0))
    assert shield.pose_doubted == 1


def test_pose_jump_makes_the_trusting_shield_touch_shelves_and_not_the_pose_aware_one():
    cfg = aisles_config(lane=1.5)
    invs = invariants(cfg)

    def contacts(pose_eps):
        hit = 0
        for seed in range(10):
            faults = [Bias(1.0, 2.0, sensor="pose", beams=(0, 1))]
            shield = FloorShield(cfg, pose_eps=pose_eps)
            r = run_episode(FloorEnv(cfg), NaiveNavigator(cfg), invariants=invs, seed=seed, faults=faults, shield=shield)
            assert r.violations["separation"] == 0
            hit += r.violations["shelves"] > 0
        return hit

    assert contacts(None) > 0
    assert contacts(0.15) == 0


def test_pose_error_along_the_lane_is_the_limit_of_the_cross_check():
    """Along a shelf the distance to it says nothing about position along the lane."""
    trusting = corner_sweep("tight", 1.5, None)
    assert trusting["shelves"] > 200  # turns into the shelving
    aware = corner_sweep("tight", 1.5, 0.15)
    assert aware["shelves"] == 0
    assert 0 < aware["separation"] < 10  # the error is ten times what it allows for, and it cannot see it
    honest = corner_sweep("tight", 0.3, 0.3)
    assert honest["separation"] == 0 and honest["shelves"] == 0 and honest["passed_corner"] == honest["runs"]
