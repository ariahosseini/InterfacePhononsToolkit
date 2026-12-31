"""
Monte Carlo against analytic limits, for paths that end where a phonon scatters inside the crystal (re_emission=False). The
default is in test_endless_paths.py and test_temperature_field.py. Units with v_g = tau_mean = 1, values over their bulk value
"""

import numpy as np
import pytest

from interfacephonons import ray_tracing as rt
from interfacephonons.phonon_ensemble import MODES, scatter, simulate_ensemble
from interfacephonons.scattering_limits import dilute_palisade_conductivity, specular_wall_acf, wall_conductivity

LAWS = ["uniform", "cosine"]


def conductivity(mode, kn, alpha, emission="cosine", num_phonons=40000, seed=1, second_collision=True):
    """kappa over kappa_bulk and its standard error. It has no time-step error, so the time bins can be coarse"""
    r = simulate_ensemble(mode, 1, 1, 1/kn, alpha, num_phonons, emission, seed, time_step=0.5, chunk=20000,
                          re_emission=False, second_collision=second_collision)
    return 3*r.kappa, 3*r.kappa_se, 3*r.v_squared, 3*r.v_squared_se


@pytest.mark.parametrize("mode", MODES)
def test_without_scatterers_everything_is_bulk(mode):
    r = simulate_ensemble(mode, v_g=5.0, tau_mean=0.5, L=1.0, alpha=0.0, num_phonons=10000, rng=2, re_emission=False)
    bulk = 5.0**2*0.5/3
    assert np.all(np.abs(r.kappa - bulk) < 4*r.kappa_se)
    assert np.all(r.kappa_se < 0.04*bulk)
    # P2 Eq. 10, and the auto-correlation behind it
    decay = np.exp(-r.time/0.5)
    assert np.all(np.abs(r.acf - 5.0**2/3*decay) < 5*r.acf_se)
    assert r.kappa_time == pytest.approx(bulk*(1 - decay), abs=0.05*bulk)
    assert r.spectrum[0]/2 == pytest.approx(r.kappa[0], rel=0.02)


@pytest.mark.parametrize("kn", [0.3, 2.5, 10])
@pytest.mark.parametrize("alpha", [0.3, 0.85, 1])
@pytest.mark.parametrize("reflection", ["specular", "uniform", "cosine"])
def test_walls_match_the_exact_conductivity(kn, alpha, reflection):
    if reflection == "specular":
        kappa, error, *_ = conductivity("SpecWall", kn, alpha)
    else:
        kappa, error, *_ = conductivity("DiffWall", kn, alpha, reflection)
    assert np.all(np.abs(kappa - wall_conductivity(kn, alpha, reflection, re_emission=False)) < 4*error)


def test_specular_wall_matches_the_exact_correlation():
    """Including the ringing of P2 Fig. 5(c)"""
    r = simulate_ensemble("SpecWall", 1, 1, 1/2.5, 1.0, 20000, rng=3, re_emission=False)
    exact = specular_wall_acf(r.time, 2.5, 1.0)
    assert np.all(np.abs(3*r.acf - exact) < 5*3*r.acf_se + 1e-3)
    assert 3*r.acf.min() == pytest.approx(exact.min(), abs=0.02)


@pytest.mark.parametrize("reflection", ["specular", "uniform", "cosine"])
def test_palisades_match_the_dilute_limit(reflection):
    """Rows of thin, far apart pores act as independent cylinders. The model approaches that linearly in alpha"""
    alpha, alpha_kn = 0.02, 1.0
    mode, law = ("SpecCyli", "cosine") if reflection == "specular" else ("DiffCyli", reflection)
    kappa, error, *_ = conductivity(mode, alpha_kn/alpha, alpha, law, num_phonons=60000)
    exact = dilute_palisade_conductivity(alpha_kn, reflection)
    assert np.all(np.abs(kappa - exact) < 4*error + 1.5*alpha*exact)


@pytest.mark.parametrize("mode", ["SpecWall", "SpecCyli"])
def test_specular_scatterers_leave_the_pore_axis_alone(mode):
    kappa, error, *_ = conductivity(mode, 2.5, 0.85)
    assert abs(kappa[1] - 1) < 4*error[1]


def test_cosine_walls_keep_the_gas_isotropic_and_uniform_walls_do_not():  # Palisades: test_palisade.py
    *_, cosine, error = conductivity("DiffWall", 10, 0.85, "cosine")
    assert np.all(np.abs(cosine - 1) < 4*error)
    *_, uniform, error = conductivity("DiffWall", 10, 0.85, "uniform")
    assert uniform[0] < 0.6
    assert np.all(uniform[1:] > 1.1)


def test_mean_distance_to_the_first_reflection():
    """P2 Eq. 2: d (1/alpha - 1/2) for phonons that head straight for a palisade, starting halfway on average"""
    alpha, rng = 0.4, np.random.default_rng(4)
    flying = np.tile([1.0, 0, 0], (40000, 1))
    rows = np.zeros(len(flying))
    index = np.arange(len(flying))
    while index.size:
        rows[index] += 1
        index = index[scatter(flying[index], "SpecCyli", alpha, "cosine", rng)[:, 0] == 1]
    assert rows.mean() - 0.5 == pytest.approx(1/alpha - 0.5, abs=0.04)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("emission", LAWS)
def test_scatter_keeps_unit_vectors(mode, emission):
    rng = np.random.default_rng(5)
    before = rng.normal(size=(5000, 3))
    before /= np.linalg.norm(before, axis=1, keepdims=True)
    after = scatter(before, mode, 0.8, emission, rng)
    assert np.linalg.norm(after, axis=1) == pytest.approx(1)
    # Walls reflect: whatever is scattered turns around
    changed = np.any(after != before, axis=1)
    assert changed.sum() > 3000
    if mode.endswith("Wall"):
        assert np.all(after[changed, 0]*before[changed, 0] < 0)


@pytest.mark.parametrize("mode, emission, second_collision", [
    ("DiffWall", "uniform", True), ("DiffWall", "cosine", True), ("SpecCyli", "cosine", True), ("SpecCyli", "cosine", False),
    ("DiffCyli", "uniform", True), ("DiffCyli", "cosine", True), ("DiffCyli", "uniform", False)])
def test_agrees_with_the_time_stepping_code(mode, emission, second_collision):
    *_, km, ke = rt.average_phonons(10, 150, 12.5, 501, 1.0, 1.0, 1/1.5, 0.85, mode, rng=6, emission=emission,
                                    second_collision=second_collision)
    kappa, error, *_ = conductivity(mode, 1.5, 0.85, emission, second_collision=second_collision)
    # 4 % for the time step of the older code
    assert np.all(np.abs(3*km[:, -1] - kappa) < 4*np.hypot(3*ke[:, -1], error) + 0.04)


def test_limits_agree_with_each_other():
    for reflection in ("specular", "uniform", "cosine"):
        assert wall_conductivity(2.5, 0.0, reflection, re_emission=False) == pytest.approx(1)
        assert dilute_palisade_conductivity(0.0, reflection) == pytest.approx(1)
    # The integral of the correlation, and the long-lifetime limit 3/4 (1/alpha - 1)/Kn
    time = np.linspace(0, 20, 4001)
    integral = np.sum(specular_wall_acf(time, 2.5, 0.7)[1:] + specular_wall_acf(time, 2.5, 0.7)[:-1])*0.0025
    assert integral == pytest.approx(wall_conductivity(2.5, 0.7, "specular", re_emission=False)[0], abs=1e-4)
    assert wall_conductivity(1e4, 0.5, "specular", re_emission=False)[0]*1e4 == pytest.approx(0.75, rel=0.01)


@pytest.mark.parametrize("wrong", [dict(mode="Wall"), dict(alpha=1.2), dict(emission="lambert")])
def test_wrong_arguments_are_refused(wrong):
    arguments = dict(mode="DiffWall", v_g=1, tau_mean=1, L=1, alpha=0.5, num_phonons=10) | wrong
    with pytest.raises(ValueError):
        simulate_ensemble(**arguments)


@pytest.mark.parametrize("mode", ["DiffWall", "DiffCyli"])
def test_defaults_and_the_published_model(mode):
    def run(**options):
        return simulate_ensemble(mode, 1, 1, 0.5, 0.8, 200, rng=7, time_step=0.05, **options).kappa

    assert np.array_equal(run(), run(emission="cosine", re_emission=True, second_collision=True))
    assert np.array_equal(run(**rt.PUBLISHED), run(emission="uniform", re_emission=False, second_collision=False))
    assert not np.any(run() == run(**rt.PUBLISHED))
    direction = rt.random_half_space_direction([1, 0, 0], rng=1)
    assert np.array_equal(direction, rt.random_half_space_direction([1, 0, 0], "cosine", 1))
    time_steps = [rt.average_phonons(2, 5, 12.5, 101, 1.0, 1.0, 1.0, 0.9, mode, rng=1, **law)[2]
                  for law in ({}, {"emission": "cosine"}, {"emission": "uniform"})]
    assert np.array_equal(time_steps[0], time_steps[1]) and not np.array_equal(time_steps[0], time_steps[2])


@pytest.mark.parametrize("mode, kappa, depth", [
    ("SpecWall", 0.0322, -0.392), ("DiffWall", 0.0349, -0.157),
    ("SpecCyli", 0.0646, -0.133), ("DiffCyli", 0.0635, -0.107)])
def test_published_settings_give_the_published_results(mode, kappa, depth):
    """Values at Kn = 2.5 and alpha = 1 that README.md had for the model of P2, with errors of about 1 and 3 %"""
    run = simulate_ensemble(mode, 1, 1, 1/2.5, 1.0, 10000, rng=8, **rt.PUBLISHED)
    assert 3*run.kappa[0] == pytest.approx(kappa, rel=0.08)
    assert 3*run.acf.min() == pytest.approx(depth, rel=0.12)
