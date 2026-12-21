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
