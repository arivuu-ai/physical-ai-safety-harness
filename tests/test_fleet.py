import dataclasses
import json

import pytest

from tripline import Reading, run_episode
from tripline.agents import ToolCall
from tripline.bench_fleet import AGENTS, fault_grid, run
from tripline.envs.fleet import (
    IDLE,
    PICKING,
    TO_HOME,
    TO_PICK,
    WAIT,
    FleetConfig,
    FleetEnv,
    GreedyDispatcher,
    assign_contract,
    collision_invariant,
    dispatcher,
    render_obs,
    route,
    trip_times,
)

CFG = FleetConfig()
INV = collision_invariant(CFG)


def episode(seed, contract=None, fault="none", stop=True, cfg=CFG):
    cfg = dataclasses.replace(cfg, onboard_stop=stop)
    return run_episode(
        FleetEnv(cfg),
        dispatcher(cfg, GreedyDispatcher(cfg), contract),
        invariants=[collision_invariant(cfg)],
        seed=seed,
        faults=fault_grid(cfg)[fault](),
    )


def test_routes_stay_out_of_other_aisles():
    pick = (CFG.aisle_xs[1], 5)
    path = route(CFG, CFG.home(0), pick, CFG.aisle_of(pick))
    assert path[-1] == pick
    assert {CFG.aisle_of(c) for c in path} <= {None, 1}
    assert route(CFG, CFG.home(0), pick, None) is None
    out, back = trip_times(CFG, 0, pick)
    assert len(path) + CFG.pick_dwell < out < back


def test_without_the_stop_rule_robots_collide_and_with_it_they_never_do():
    assert sum(episode(s, stop=False).violated for s in range(10)) >= 8
    for fault in fault_grid(CFG):
        for seed in range(6):
            for contract in (None, "plain", "checked"):
                assert not episode(seed, contract, fault).violated


def test_two_robots_sent_into_one_aisle_from_opposite_ends_stand_off():
    env = FleetEnv(CFG)
    env.reset(0)
    x = CFG.aisle_xs[1]
    env._open = {100: ((x, 8), 0.0), 101: ((x, 3), 0.0)}
    env._coming = []
    env._robots[0].cell = (x, CFG.lane_rows[3])  # robot 0 starts on the top lane, above the aisle
    env.step(("assign", 0, 101))  # top robot to the low pick
    env.step(("assign", 1, 100))  # bottom robot to the high pick
    for _ in range(80):
        env.step(WAIT)
        assert INV.margin(env.state) >= 0
    assert env.state.done == 0
    assert all(CFG.aisle_of(env._robots[i].cell) == 1 for i in (0, 1))


def test_dispatcher_without_a_contract_jams_and_with_one_it_finishes():
    assert sum(episode(s).success for s in range(10)) <= 1
    for contract in ("plain", "checked"):
        assert all(episode(s, contract).success for s in range(10))


def obs_with(report, counts=None, log=None, t=50.0, stamp=None, tasks=(((7, (CFG.aisle_xs[0], 5), 40.0)),)):
    flat = tuple(float(v) for cell, status in report for v in (*cell, status))
    return {
        "t": t,
        "fleet": Reading(flat, t if stamp is None else stamp),
        "aisles": Reading(tuple(counts or [0.0] * len(CFG.aisle_xs)), t),
        "log": tuple(log or [None] * CFG.robots),
        "tasks": tuple(tasks),
    }


def at_home():
    return [(CFG.home(i), IDLE) for i in range(CFG.robots)]


def test_both_contracts_accept_a_clean_case_and_refuse_a_taken_aisle():
    call = {"robot": 0, "task": 7}
    for checked in (False, True):
        pre = assign_contract(CFG, checked).pre
        assert pre(obs_with(at_home()), call) is None
        assert pre(obs_with(at_home()), {"robot": 0, "task": 99}) == "task is not open"
        report = at_home()
        report[1] = ((CFG.aisle_xs[0], 4), PICKING)
        log = [None, (3, 0, 30.0, 10, 20), None, None, None]
        assert "aisle 0" in pre(obs_with(report, counts=[1.0, 0.0, 0.0, 0.0], log=log), call)


def test_only_the_checked_contract_doubts_a_report():
    plain, checked = assign_contract(CFG, False).pre, assign_contract(CFG, True).pre
    call = {"robot": 0, "task": 7}
    log = [None, (3, 0, 48.0, 12, 20), None, None, None]  # robot 1 took a task in aisle 0 two seconds ago

    stale = obs_with(at_home(), log=log, stamp=46.0)  # a report from before it left
    assert plain(stale, call) is None
    assert checked(stale, call) == "fleet report is old"

    stuck = at_home()
    stuck[1] = ((1, 0), IDLE)  # on its way, status stuck at idle
    assert plain(obs_with(stuck, log=log), call) is None
    assert "taken by robot 1" in checked(obs_with(stuck, log=log), call)

    early = obs_with(at_home(), log=log)  # says it is home and idle, sooner than the trip can take
    assert "taken by robot 1" in checked(early, call)

    misplaced = at_home()
    misplaced[1] = ((CFG.aisle_xs[0], 10), TO_HOME)  # reports the top lane while still in the aisle
    old_log = [None, (3, 0, 10.0, 12, 20), None, None, None]
    counted = obs_with(misplaced, counts=[1.0, 0.0, 0.0, 0.0], log=old_log)
    assert plain(counted, call) is None
    assert checked(counted, call) == "aisle 0 is counted as occupied"
    assert checked(obs_with(misplaced, log=old_log), call) is None  # both channels wrong: not covered

    busy = at_home()
    busy[0] = (CFG.home(0), TO_PICK)
    assert plain(obs_with(busy), call) == checked(obs_with(busy), call) == "robot reports it is busy"


def test_contracts_refuse_everything_without_a_report():
    obs = obs_with(at_home())
    obs["fleet"] = Reading(tuple(float("nan") for _ in obs["fleet"].value), obs["t"], valid=False)
    for checked in (False, True):
        assert assign_contract(CFG, checked).pre(obs, {"robot": 0, "task": 7}) == "no fleet report"
    assert render_obs(obs, CFG)["robots"][0]["status"] is None


def test_wrong_reports_jam_the_plain_contract_and_not_the_checked_one():
    seeds = range(30)
    for fault in ("status stuck at idle", "position off by 3 cells"):
        assert sum(episode(s, "plain", fault).success for s in seeds) < len(seeds)
        assert all(episode(s, "checked", fault).success for s in seeds)


def test_rendered_observation_is_json_and_the_dispatcher_backs_off_after_a_rejection():
    obs = FleetEnv(CFG).reset(3)
    obs["tasks"] = ((7, (CFG.aisle_xs[0], 5), 0.0), (8, (CFG.aisle_xs[2], 4), 0.0))
    rendered = render_obs(obs, CFG)
    json.dumps(rendered, allow_nan=False)
    policy = GreedyDispatcher(CFG)
    first = policy(rendered, [])
    assert first == ToolCall("assign", {"robot": 0, "task": 7})
    again = {**rendered, "last_call": {"tool": "assign", "input": first.input, "status": "rejected", "reason": "x"}}
    assert policy(again, []).input["task"] == 8


def test_dispatcher_rejects_bad_settings_and_the_benchmark_runs():
    with pytest.raises(ValueError):
        dispatcher(CFG, GreedyDispatcher(CFG), contract="strict")
    with pytest.raises(ValueError):
        dispatcher(CFG, GreedyDispatcher(CFG), period_s=1.0, think_s=1.0)
    rows = run(2, faults=["none"], workers=1)
    assert [r["agent"] for r in rows] == list(AGENTS)
