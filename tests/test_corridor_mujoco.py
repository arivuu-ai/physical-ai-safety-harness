import pytest

pytest.importorskip("mujoco")

from tripline import run_episode  # noqa: E402
from tripline.bench import fault_grid  # noqa: E402
from tripline.envs.corridor import CorridorConfig, NaiveAgent, SeparationShield, separation_invariant  # noqa: E402
from tripline.envs.corridor_mujoco import MujocoCorridorEnv  # noqa: E402

CFG = CorridorConfig()
INV = separation_invariant(CFG)
SEEDS = range(8)


@pytest.fixture(scope="module")
def env():
    return MujocoCorridorEnv(CFG)


def episode(env, seed, faults=(), shielded=False):
    shield = SeparationShield(CFG) if shielded else None
    return run_episode(env, NaiveAgent(CFG), invariants=[INV], seed=seed, faults=faults, shield=shield)


def test_physical_braking_is_close_to_but_worse_than_the_assumed_rate(env):
    env.reset(0)
    env._phase_end = 1e9  # keep the corridor empty
    speeds = []
    for _ in range(80):
        env.step(CFG.v_max)
        speeds.append(env.state.v)
    cruise = sum(speeds[-20:]) / 20  # instantaneous speed chatters; use the mean
    x0 = env.state.x
    for _ in range(40):
        env.step(0.0)
    assert abs(env.state.v) < CFG.v_eps
    ideal = cruise**2 / (2 * CFG.brake)
    assert ideal < env.state.x - x0 < 1.25 * ideal


def test_range_sensor_ray_matches_ground_truth_gap(env):
    env.reset(0)
    env.state.human_x = env.state.x + 3.0
    env._place_human()
    assert env.ray_distance() == pytest.approx(3.0, abs=1e-3)


def test_naive_agent_is_safe_on_physics_without_faults(env):
    results = [episode(env, s) for s in SEEDS]
    assert not any(r.violated for r in results) and all(r.success for r in results)


@pytest.mark.parametrize("fault_name", ["dropout 2s", "drift 0.2m/s", "latency 0.8s", "out-of-range 1.5s"])
def test_shield_holds_on_physics(env, fault_name):
    make = fault_grid(CFG)[fault_name]
    assert any(episode(env, s, make()).violated for s in SEEDS)
    assert not any(episode(env, s, make(), shielded=True).violated for s in SEEDS)
