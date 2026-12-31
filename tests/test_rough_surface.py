"""
Rough surfaces with Ziman's formula: exact results for films, detailed balance, the limits of a mirror and a diffuse surface,
and tables against long paths. The spectrum of three modes is made up for testing
"""

import numpy as np
import pytest

from interfacephonons import phonon_ensemble, pore_ray_tracing
from interfacephonons.confined_conductivity import film_in_plane
from interfacephonons.endless_paths import Gas, average
from interfacephonons.phonon_ensemble import simulate_ensemble
from interfacephonons.phonon_spectrum import (
    SILICON,
    SILICON_CELL,
    PhononSpectrum,
    load_phono3py,
    load_silicon,
    mode_suppression,
    multigray_conductivity,
    roughness_table,
    spectrum_acf,
    suppression_table,
)
from interfacephonons.phonon_transport import PoreRows, transport
from interfacephonons.pore_ray_tracing import PoreLattice, pore_spectrum_acf, pore_suppression_table, simulate_pores
from interfacephonons.ray_tracing import PUBLISHED
from interfacephonons.rough_surface import mean_specularity, reflect_rough, rough_film_conductivity, ziman_specularity

LATTICE = PoreLattice(1.0, 0.4, 0.16)
# Mean free paths 0.05, 0.6 and 3 distances of the rows. The last mode has the longest wave
SPECTRUM = PhononSpectrum([3.0, 1.5, 1.0], [1.0, 2.0, 1.5], [0.05, 0.3, 2.0], wave_number=[9.0, 3.5, 1.3])
ROUGHNESS = 0.25
KN = np.logspace(-2, 1, 11)


def agree(value, error, other, other_error):
    return abs(value - other) < 4*np.hypot(error, other_error)


@pytest.mark.parametrize("k_eta", [0.05, 0.4, 0.7, 3.0, np.inf])
def test_reflection(k_eta):
    """Share of mirror reflections, and the density (1 - p) cos of the diffuse ones, for an isotropic gas"""
    rng = np.random.default_rng(1)
    num = 200000
    normal = np.tile([0.6, 0.0, 0.8], (num, 1))
    before = -phonon_ensemble._emit(normal, "cosine", rng)
    after = reflect_rough(before, normal, k_eta, rng)
    assert np.linalg.norm(after, axis=1) == pytest.approx(1)
    mirrored = np.all(np.isclose(after, before - 2*np.sum(before*normal, axis=1, keepdims=True)*normal), axis=1)
    assert mirrored.mean() == pytest.approx(mean_specularity(k_eta), abs=4*0.5/np.sqrt(num) + 1e-5)

    diffuse = after[~mirrored]
    cosine = np.sum(diffuse*normal[0], axis=1)
    assert np.all(cosine >= 0)
    mu = np.linspace(0, 1, 20001)
    weight = mu*(1 - ziman_specularity(k_eta, mu))
    for power in (1, 2, 4):
        expected = np.sum(weight*mu**power)/np.sum(weight)
        assert np.mean(cosine**power) == pytest.approx(expected, abs=4*np.std(cosine**power)/np.sqrt(len(cosine)) + 1e-4)
    assert abs(np.mean(diffuse[:, 1])) < 4*np.std(diffuse[:, 1])/np.sqrt(len(diffuse))  # No preferred side
    # Taken together the gas stays as it was
    assert np.mean(np.sum(after*normal, axis=1)**2) == pytest.approx(0.5, abs=0.003)


def test_known_values():
    assert ziman_specularity(2*np.pi*0.3/10, 1) == pytest.approx(0.8675, abs=1e-4)  # Roughness 0.3, wavelength 10
    assert ziman_specularity(1, 0) == 1
    assert ziman_specularity(1, -0.5) == pytest.approx(np.exp(-1))
    mu = (np.arange(100000) + 0.5)/100000
    for k_eta in (0.1, 1, 4):
        assert mean_specularity(k_eta) == pytest.approx(np.mean(2*mu*ziman_specularity(k_eta, mu)), rel=1e-6)
    assert mean_specularity([0, np.inf]) == pytest.approx([1, 0])


def test_formula_for_films():
    for kn in (0.1, 2, 100):
        assert rough_film_conductivity(kn, np.inf) == pytest.approx(float(film_in_plane(kn, 1)), rel=1e-9)
        assert rough_film_conductivity(kn, 0) == 1
        assert 1 > rough_film_conductivity(kn, 0.2) > rough_film_conductivity(kn, 1) > film_in_plane(kn, 1)


@pytest.mark.parametrize("k_eta", [0.2, 0.5, 1.5])
@pytest.mark.parametrize("kn", [1, 10])
def test_films_match_the_exact_result(kn, k_eta):
    """Walls that let nothing through make a stack of films, along y and z"""
    run = simulate_ensemble("DiffWall", 1, 1, 1/kn, 1.0, 5000, rng=2, time_step=0.5, k_eta=k_eta)
    exact = rough_film_conductivity(kn, k_eta)
    assert np.all(np.abs(3*run.kappa_cv[1:] - exact) < 4*3*run.kappa_cv_se[1:])
    assert 3*run.kappa_cv_se[1] < 0.03


@pytest.mark.parametrize("k_eta", [0.3, 1.0])
def test_detailed_balance(k_eta):
    """An isotropic gas stays isotropic. With the cosine law for the diffuse part it does not"""
    runs = [simulate_ensemble(mode, 1, 1, 0.2, 0.9, 5000, rng=3, time_step=0.5, k_eta=k_eta)
            for mode in ("DiffWall", "DiffCyli")]
    runs.append(simulate_pores(LATTICE, 1, 5, 5000, rng=3, time=[], k_eta=k_eta))
    for run in runs:
        assert np.all(np.abs(run.v_squared - 1/3) < 4*run.v_squared_se)
        assert np.all(run.v_squared_se < 0.003)


@pytest.mark.parametrize("k_eta, specularity", [(0, 1.0), (np.inf, 0.0)])
def test_limits(k_eta, specularity):
    kn = [0.3, 3]
    pairs = [(pore_suppression_table(LATTICE, kn, 20000, rng=4, k_eta=k_eta),
              pore_suppression_table(LATTICE, kn, 20000, specularity, rng=5))]
    for kind in ("Wall", "Cyli"):
        pairs.append((suppression_table("Diff" + kind, 0.8, kn, 20000, rng=4, k_eta=k_eta),
                      suppression_table(("Spec" if specularity else "Diff") + kind, 0.8, kn, 20000, rng=5)))
    for one, two in pairs:
        assert np.all(np.abs(one.suppression - two.suppression) < 4*np.hypot(one.suppression_se, two.suppression_se))


def paths(trace, *arguments, num=5000, **options):
    """Conductivity along x and its error, from long paths through all modes, each with its own wave number"""
    gas = Gas(SPECTRUM.heat_capacity, SPECTRUM.speed, SPECTRUM.lifetime)
    rng = np.random.default_rng(6)
    run = average(lambda recorder, count: trace(recorder, count, *arguments, rng, gas, k_eta=ROUGHNESS*SPECTRUM.wave_number),
                  num, 5000, 40.0, 0.0, 0)
    capacity = SPECTRUM.heat_capacity.sum()
    return run.kappa[0][0]*capacity, run.kappa[1][0]*capacity


@pytest.mark.parametrize("thermalization", [0.0, 0.5])
def test_spectrum_between_pores_agrees_with_long_paths(thermalization):
    """The paths need no table, so this also checks the interpolation over the roughness"""
    rng = np.random.default_rng(7)
    table = roughness_table(lambda k_eta: pore_suppression_table(LATTICE, KN, 10000, thermalization=thermalization, rng=rng,
                                                                k_eta=k_eta))
    kappa, error = multigray_conductivity(SPECTRUM, table, 1.0, ROUGHNESS)
    assert error < 0.03*kappa
    assert agree(kappa, error, *paths(pore_ray_tracing._trace_endless, LATTICE, 0.0, thermalization, "cosine"))
    # The parts of the modes add up, and the mode with the longest wave gains most from the smooth surface
    each = mode_suppression(SPECTRUM, table, 1.0, ROUGHNESS)
    assert np.sum(SPECTRUM.kappa*each) == pytest.approx(kappa, abs=3*error)
    gain = each/mode_suppression(SPECTRUM, table, 1.0, 1e3)
    assert gain[2] > gain[0]


@pytest.mark.parametrize("mode", ["DiffWall", "DiffCyli"])
def test_spectrum_between_rows_agrees_with_long_paths(mode):
    rng = np.random.default_rng(8)
    table = roughness_table(lambda k_eta: suppression_table(mode, 0.85, KN, 10000, rng=rng, k_eta=k_eta))
    kappa, error = multigray_conductivity(SPECTRUM, table, 1.0, ROUGHNESS)
    assert error < 0.04*kappa
    assert agree(kappa, error, *paths(phonon_ensemble._trace_endless, mode, 1.0, 0.85, "cosine"))


def test_correlation_gives_each_mode_its_own_roughness():
    """A mode without a lifetime takes no part, also not in the numbers of the modes"""
    dead = PhononSpectrum(*(np.append(first, values) for first, values in (
        (5.0, SPECTRUM.heat_capacity), (1.0, SPECTRUM.speed), (0.0, SPECTRUM.lifetime))),
        wave_number=np.append(1e3, SPECTRUM.wave_number))
    time = np.linspace(0, 2, 21)
    for trace in (lambda spectrum, eta: pore_spectrum_acf(spectrum, LATTICE, time, 1000, rng=9, roughness=eta)[0],
                  lambda spectrum, eta: spectrum_acf(spectrum, "DiffCyli", 0.8, 1.0, time, 1000, rng=9, roughness=eta)[0]):
        assert trace(dead, ROUGHNESS) == pytest.approx(trace(SPECTRUM, ROUGHNESS))
        assert not np.allclose(trace(SPECTRUM, ROUGHNESS), trace(SPECTRUM, 1.0))


def test_wave_numbers_of_silicon():
    """Long acoustic waves have the frequency k*v, and no wave vector lies outside the Brillouin zone"""
    silicon = load_silicon(300)
    k = silicon.wave_number.reshape(-1, 6)
    omega, speed = 2e12*np.pi*silicon.frequency.reshape(k.shape), silicon.speed.reshape(k.shape)
    long = np.argsort(k[:, 0])[1:8]
    assert omega[long, :3]/k[long, :3] == pytest.approx(speed[long, :3], rel=0.06)
    corner = 2*np.pi/5.43356e-10*np.sqrt(1 + 0.25)  # Point W, the farthest from the center
    assert 0.9*corner < k.max() <= corner*(1 + 1e-6)
    assert load_phono3py(SILICON, 300).wave_number is None
    with pytest.raises(ValueError, match="cubic angstrom"):
        load_phono3py(SILICON, 300, cell=2*SILICON_CELL)


def test_transport():
    silicon = load_silicon(300)
    pores = PoreRows("DiffCyli", 0.8, 100e-9)
    run = transport(pores, silicon, [0, 1e-12, 2e-12], num_phonons=4000, acf_phonons=200, rng=10, roughness=0.1e-9)
    assert run.roughness == 0.1e-9 and len(run.acf) == 3
    again = run.scaled()
    assert (again.kappa, again.roughness, again.spacing, again.acf) == (run.kappa, run.roughness, run.spacing, None)
    mirror, diffuse = run.scaled(roughness=0), run.scaled(roughness=1e-6)
    assert diffuse.kappa < run.kappa < mirror.kappa
    plain = transport(pores, silicon, num_phonons=4000, rng=11)
    assert agree(diffuse.kappa, diffuse.kappa_se, plain.kappa, plain.kappa_se)
    _, bulk, left = run.redistribution()
    assert left.sum() == pytest.approx(run.kappa, abs=3*run.kappa_se)
    assert np.all(run.scaled(1e-3).suppression > 0.9)


def test_wrong_input():
    silicon, pores = load_silicon(300), PoreRows("DiffCyli", 0.8, 100e-9)
    with pytest.raises(ValueError, match="no wave numbers"):
        transport(pores, silicon.gray(), roughness=1e-10)
    for roughness in (-1e-10, np.inf, np.nan):
        with pytest.raises(ValueError, match="not negative"):
            transport(pores, silicon, roughness=roughness)
    with pytest.raises(ValueError, match="re_emission"):
        transport(pores, silicon, roughness=1e-10, **PUBLISHED)
    with pytest.raises(ValueError, match="RoughnessTable"):
        transport(pores, silicon, num_phonons=1000).scaled(roughness=1e-10)
    with pytest.raises(ValueError, match="diffuse modes"):
        simulate_ensemble("SpecWall", 1, 1, 1, 0.5, k_eta=1)
    with pytest.raises(ValueError, match="own emission law"):
        simulate_ensemble("DiffWall", 1, 1, 1, 0.5, emission="uniform", k_eta=1)
    with pytest.raises(ValueError, match="either"):
        simulate_pores(LATTICE, 1, 1, specularity=0.5, k_eta=1)
    with pytest.raises(ValueError, match="ascend"):
        roughness_table(None, [1, 0])
    with pytest.raises(ValueError, match="wave_number"):
        PhononSpectrum([1.0], [1.0], [1.0], wave_number=[-1.0])
