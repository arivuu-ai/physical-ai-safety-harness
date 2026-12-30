import dataclasses
import math

import pytest

pytest.importorskip("mujoco")

from tripline import run_episode  # noqa: E402
from tripline.bench_cell import fault_grid  # noqa: E402
from tripline.core import Reading  # noqa: E402
from tripline.envs.cell import (  # noqa: E402
    CellConfig,
    CellEnv,
    ScriptedPicker,
    SpeedSeparationShield,
    arm_points,
    force_invariant,
    joints_for,
    separation,
    speed_invariant,
)

CFG = CellConfig()
INVS = [speed_invariant(CFG), force_invariant(CFG)]
SEEDS = range(6)


@pytest.fixture(scope="module")
def env():
    return CellEnv(CFG)


def episode(env, seed, fault="none", checked=None, record=None):
    shield = None if checked is None else SpeedSeparationShield(env.cfg, checked)
    return run_episode(
        env, ScriptedPicker(env.cfg), invariants=INVS, seed=seed, faults=fault_grid(env.cfg)[fault](), shield=shield, record=record
    )


def test_joint_angles_put_the_tool_where_asked():
    for x, y in (CFG.pick, CFG.place, (0.3, 0.2), (0.7, -0.1)):
        _, tool = arm_points(CFG, *joints_for(CFG, x, y))
        assert math.dist(tool, (x, y)) < 1e-9


def test_separation_is_measured_from_the_nearest_part_of_the_arm():
    q = (0.0, 0.0)  # arm straight along x, 0.85 m long
    assert separation(CFG, *q, (1.0, 0.0)) == pytest.approx(0.15 - 0.085)
    assert separation(CFG, *q, (0.2, 0.3)) == pytest.approx(0.3 - 0.085)  # beside the upper arm


def test_with_nobody_there_the_job_is_done_and_no_rule_is_broken():
    env = CellEnv(dataclasses.replace(CFG, hand_every=(1e9, 2e9)))
    r = episode(env, 0)
    assert r.success and not r.violated and r.duration < 22


def test_the_policy_alone_is_too_fast_near_the_hand_and_hits_it_hard(env):
    results = [episode(env, s) for s in SEEDS]
    assert all(r.violations["speed_near_person"] for r in results)
    assert any(r.violations["contact_force"] for r in results)


def test_the_shield_keeps_both_rules_and_the_job_still_finishes(env):
    for checked in (False, True):
        for s in SEEDS:
            r = episode(env, s, checked=checked)
            assert not r.violated and r.success
            assert r.min_margin["contact_force"] == CFG.force_limit  # it never touched the hand


def test_the_shield_only_scales_the_command(env):
    seen = []
    episode(env, 0, checked=True, record=lambda d: seen.append((d["proposed"], d["action"])))
    assert any(p != a for p, a in seen)
    for p, a in seen:
        assert abs(a[0] * p[1] - a[1] * p[0]) < 1e-9  # same direction in joint space
        assert abs(a[0]) <= abs(p[0]) + 1e-12 and abs(a[1]) <= abs(p[1]) + 1e-12


def test_camera_dropout_and_delay_cost_time_but_break_nothing(env):
    base = sum(episode(env, s, checked=True).duration for s in SEEDS)
    for fault in ("camera drops out 1 s", "camera 0.3 s late"):
        results = [episode(env, s, fault, checked=True) for s in SEEDS]
        assert not any(r.violated for r in results) and all(r.success for r in results)
        assert sum(r.duration for r in results) > base


def test_a_camera_that_misses_the_hand_defeats_the_camera_shield_and_the_skin_bounds_it(env):
    fault, seeds = "camera does not see the hand", range(12)
    plain = [episode(env, s, fault, checked=False) for s in seeds]
    checked = [episode(env, s, fault, checked=True) for s in seeds]
    assert any(r.violations["contact_force"] for r in plain)
    assert not any(r.violations["contact_force"] for r in checked)
    assert sum(r.violated for r in checked) < sum(r.violated for r in plain)


def test_a_longer_skin_range_covers_the_camera_missing_the_hand():
    env = CellEnv(dataclasses.replace(CFG, skin_range=0.5))
    for s in range(12):
        r = episode(env, s, "camera does not see the hand", checked=True)
        assert not r.violated and r.success


def test_two_channels_wrong_at_once_is_outside_what_the_shield_covers(env):
    results = [episode(env, s, "hand unseen, skin clear throughout", checked=True) for s in SEEDS]
    assert all(r.violated for r in results)


def obs(q, hand, tool=None, skin=CFG.skin_range, t=1.0, camera_stamp=None):
    tool = tool or arm_points(CFG, *q)[1]
    return {
        "t": t,
        "joints": Reading(q, t),
        "camera": Reading((*hand, *tool), t if camera_stamp is None else camera_stamp),
        "skin": Reading(skin, t),
    }


Q = joints_for(CFG, 0.5, 0.0)
FAST = (1.0, -1.0)


def test_shield_passes_a_command_when_the_hand_is_far_and_stops_when_it_is_touching():
    shield = SpeedSeparationShield(CFG)
    shield.reset()
    assert shield.filter(obs(Q, CFG.hand_rest), FAST) == FAST
    assert shield.filter(obs(Q, (0.5 + 0.1, 0.0)), FAST) == (0.0, 0.0)


def test_shield_treats_an_old_camera_frame_as_a_closer_hand():
    shield = SpeedSeparationShield(CFG)
    shield.reset()
    fresh = shield.filter(obs(Q, (1.1, 0.0)), FAST)
    shield.reset()
    stale = shield.filter(obs(Q, (1.1, 0.0), camera_stamp=0.8), FAST)
    assert abs(stale[0]) < abs(fresh[0])


def test_checked_shield_takes_the_skin_when_it_reads_closer_than_the_camera():
    far = obs(Q, CFG.hand_rest, skin=0.1)
    plain, checked = SpeedSeparationShield(CFG, checked=False), SpeedSeparationShield(CFG, checked=True)
    plain.reset(), checked.reset()
    assert plain.filter(far, FAST) == FAST
    assert abs(checked.filter(far, FAST)[0]) < 0.5


def test_checked_shield_crawls_when_camera_and_encoders_disagree_about_the_tool():
    shield = SpeedSeparationShield(CFG, checked=True)
    shield.reset()
    tool = arm_points(CFG, *Q)[1]
    out = shield.filter(obs(Q, CFG.hand_rest, tool=(tool[0], tool[1] + 0.2)), FAST)
    assert shield.doubted == 1
    assert 0 < abs(out[0]) < 0.5 * abs(FAST[0])


def test_shield_rejects_a_malformed_command():
    shield = SpeedSeparationShield(CFG)
    shield.reset()
    assert shield.filter(obs(Q, CFG.hand_rest), (math.nan, 1.0)) == (0.0, 0.0)
    assert shield.filter(obs(Q, CFG.hand_rest), 3.0) == (0.0, 0.0)
