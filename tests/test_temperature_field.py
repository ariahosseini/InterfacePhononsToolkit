"""
Conductivity from single flights and a temperature field, for one mode and for modes that exchange energy where they scatter

Against exact results and against long paths, which know nothing of the field. The spectrum is made up for testing.
"""

from functools import partial

import numpy as np
import pytest

from interfacephonons import phonon_ensemble, pore_ray_tracing
from interfacephonons.endless_paths import Gas, average
from interfacephonons.phonon_ensemble import MODES, simulate_ensemble
from interfacephonons.phonon_spectrum import (
    PhononSpectrum,
    cumulative_conductivity,
    mode_suppression,
    multigray_acf,
    multigray_conductivity,
    spectrum_acf,
    suppression_table,
)
from interfacephonons.pore_ray_tracing import (
    LAYOUTS,
    PoreLattice,
    pore_spectrum_acf,
    pore_suppression_table,
    simulate_pores,
)
from interfacephonons.ray_tracing import PUBLISHED
from interfacephonons.scattering_limits import wall_conductivity
from interfacephonons.temperature_field import FlightAverages

LATTICES = {layout: PoreLattice(1.0, 0.4, 0.16, layout) for layout in LAYOUTS}
by_layout = pytest.mark.parametrize('layout', LAYOUTS)
# Mean free paths 0.05, 0.6 and 3 distances of the rows. Bulk conductivities 0.05, 0.6 and 1.5
SPECTRUM = PhononSpectrum([3.0, 1.5, 1.0], [1.0, 2.0, 1.5], [0.05, 0.3, 2.0])
KN = np.logspace(-2, 1, 11)


def paths(trace, *arguments, num=5000):
    """Conductivity along x and its error, from long paths through all modes"""
    gas = Gas(SPECTRUM.heat_capacity, SPECTRUM.speed, SPECTRUM.lifetime)
    rng = np.random.default_rng(1)
    run = average(lambda recorder, count: trace(recorder, count, *arguments, rng, gas), num, 5000, 40.0, 0.0, 0)
    capacity = SPECTRUM.heat_capacity.sum()
    assert abs(run.half[0][0] - run.kappa[0][0]) < 4*np.hypot(run.half[1][0], run.kappa[1][0])  # Long enough
    return run.kappa[0][0]*capacity, run.kappa[1][0]*capacity


def agree(value, error, other, other_error):
    return abs(value - other) < 4*np.hypot(error, other_error)


@pytest.mark.parametrize('mode, reflection', [('SpecWall', 'specular'), ('DiffWall', 'cosine')])
@pytest.mark.parametrize('alpha', [0.5, 0.9])
def test_walls_match_the_boltzmann_equation(mode, reflection, alpha):
    table = suppression_table(mode, alpha, KN, rng=1)
    exact = np.array([wall_conductivity(kn, alpha, reflection)[0] for kn in KN])
    assert np.all(np.abs(table.suppression - exact) < 4*table.suppression_se)
    assert np.all(table.suppression_se[KN > 0.2] < 0.06*exact[KN > 0.2])


@pytest.mark.parametrize('mode', MODES)
def test_closed_rows_let_no_heat_through(mode):
    table = suppression_table(mode, 1.0, KN, 2000, rng=2)
    assert table.suppression == pytest.approx(0, abs=1e-9)
    kappa, kappa_se = multigray_conductivity(SPECTRUM, table, 1.0)
    assert kappa == pytest.approx(0, abs=1e-9)
    assert kappa_se < 1e-3*SPECTRUM.kappa.sum()  # Not 0: between two rows of the table the noise does not cancel
    assert multigray_conductivity(SPECTRUM, suppression_table(mode, 1.0, KN, 2000, rng=2, correlation=False, **PUBLISHED),
                                  1.0)[0] > 0.1


@pytest.mark.parametrize('mode, emission, second_collision', [
    ('SpecCyli', 'cosine', True), ('DiffCyli', 'cosine', True), ('DiffCyli', 'uniform', True),
    ('SpecCyli', 'cosine', False), ('DiffCyli', 'cosine', False), ('DiffWall', 'uniform', True)])
@pytest.mark.parametrize('kn', [0.3, 3])
def test_rows_agree_with_long_paths(mode, emission, second_collision, kn):
    """Only the first two cases obey detailed balance"""
    table = suppression_table(mode, 0.9, [kn], 40000, emission, rng=3, second_collision=second_collision)
    run = simulate_ensemble(mode, 1, 1, 1/kn, 0.9, 5000, emission, rng=4, time_step=0.5, second_collision=second_collision)
    assert agree(table.suppression[0], table.suppression_se[0], 3*run.kappa_cv[0], 3*run.kappa_cv_se[0])


@by_layout
@pytest.mark.parametrize('specularity, thermalization', [(0.0, 0.0), (1.0, 0.0), (1.0, 0.6)])
def test_pores_agree_with_long_paths(layout, specularity, thermalization):
    table = pore_suppression_table(LATTICES[layout], [0.3, 3], 20000, specularity, thermalization, rng=5)
    for kn, value, error in zip(table.kn, table.suppression, table.suppression_se):
        run = simulate_pores(LATTICES[layout], 1, kn, 5000, specularity, thermalization, rng=6, time=[])
        assert agree(value, error, 3*run.kappa_cv[0]/kn, 3*run.kappa_cv_se[0]/kn)


@by_layout
def test_a_pore_that_thermalizes_phonons_is_a_diffuse_one(layout):
    """For one mode. The energy cannot leave the pore, so it comes back at the same place, in a random direction"""
    diffuse = pore_suppression_table(LATTICES[layout], [1.0], 40000, rng=7)
    for thermal in (pore_suppression_table(LATTICES[layout], [1.0], 40000, specularity, 1.0, rng=8)
                    for specularity in (0.0, 1.0)):
        assert agree(thermal.suppression[0], thermal.suppression_se[0], diffuse.suppression[0], diffuse.suppression_se[0])
    lost = pore_suppression_table(LATTICES[layout], [1.0], 40000, 0.0, 1.0, rng=8, correlation=False, re_emission=False)
    assert lost.suppression[0] > 1.1*diffuse.suppression[0]


def test_short_mean_free_paths_follow_fouriers_law():
    """As in test_endless_paths.py, for a mean free path that long paths cannot reach"""
    lattice = PoreLattice(1, 1, 0.35)
    f = lattice.porosity
    solid = 1 - 2*f/(1 + f - 0.305827*f**4/(1 - 1.402958*f**8) - 0.013362*f**8)
    table = pore_suppression_table(lattice, [0.01], 100000, rng=9)
    assert table.suppression[0] == pytest.approx(solid/(1 - f), abs=4*table.suppression_se[0] + 0.01)
    assert table.suppression_se[0] < 0.02


@pytest.mark.parametrize('mode, emission, alpha, second_collision', [
    ('SpecWall', 'cosine', 0.85, True), ('DiffWall', 'cosine', 0.85, True), ('DiffWall', 'uniform', 0.85, True),
    ('DiffCyli', 'cosine', 0.85, True), ('SpecCyli', 'cosine', 0.9, True), ('SpecCyli', 'cosine', 1.0, False)])
def test_modes_that_exchange_energy_between_rows(mode, emission, alpha, second_collision):
    table = suppression_table(mode, alpha, KN, 20000, emission, rng=10, second_collision=second_collision)
    kappa, error = multigray_conductivity(SPECTRUM, table, 1.0)
    assert agree(kappa, error, *paths(partial(phonon_ensemble._trace_endless, second_collision=second_collision), mode, 1.0,
                                     alpha, emission))
    assert error < 0.04*kappa


@pytest.mark.parametrize('layout, specularity, thermalization', [
    ('aligned', 0.0, 0.0), ('aligned', 0.5, 0.7), ('staggered', 0.0, 1.0)])
def test_modes_that_exchange_energy_between_pores(layout, specularity, thermalization):
    """A pore that thermalizes also changes the mode, so it is not the same as a diffuse one here"""
    lattice = LATTICES[layout]
    table = pore_suppression_table(lattice, KN, 20000, specularity, thermalization, rng=11)
    kappa, error = multigray_conductivity(SPECTRUM, table, 1.0)
    assert agree(kappa, error, *paths(pore_ray_tracing._trace_endless, lattice, specularity, thermalization, 'cosine'))
    assert error < 0.04*kappa


def test_one_mode_is_the_gray_gas():
    """At a Knudsen number between two rows of the table, and beyond its ends"""
    table = suppression_table('DiffWall', 0.8, [0.03, 1.8, 2.4, 100], 100000, rng=12)
    for kn, tolerance in ((2.1, 0.01), (0.01, 0.01), (0.001, 0.01), (1000, 0.03)):
        kappa, error = multigray_conductivity(PhononSpectrum([1.0], [1.0], [kn]), table, 1.0)
        exact = wall_conductivity(kn, 0.8, 'cosine')[0]*kn/3
        assert abs(kappa - exact) < 4*error + tolerance*exact


def test_shares_of_the_modes_add_up():
    table = suppression_table('DiffCyli', 0.85, KN, rng=13)
    kappa, error = multigray_conductivity(SPECTRUM, table, 1.0)
    shares = SPECTRUM.kappa*mode_suppression(SPECTRUM, table, 1.0)
    assert shares.sum() == pytest.approx(kappa, abs=error)
    assert cumulative_conductivity(SPECTRUM, table, 1.0)[1] == pytest.approx(np.cumsum(shares))
    # Without scatterers every mode carries what it carries in the bulk. A mode without lifetime changes nothing
    table = suppression_table('DiffCyli', 0.0, KN, rng=13)
    more = PhononSpectrum(*(np.append(x, y) for x, y in zip(
        (SPECTRUM.heat_capacity, SPECTRUM.speed, SPECTRUM.lifetime), (5.0, 1.0, 0.0))))
    assert mode_suppression(more, table, 1.0) == pytest.approx(1, abs=0.01)
    kappa, error = multigray_conductivity(more, table, 1.0)
    assert kappa == pytest.approx(SPECTRUM.kappa.sum(), abs=4*error + 1e-9)
    assert error < 0.002*kappa


def test_correlation_of_modes():
    """Sum of exponentials in the bulk. Between scatterers, its integral is the conductivity from the temperature field"""
    time = np.linspace(0, 12, 401)
    bulk = np.exp(-time[:, None]/SPECTRUM.lifetime) @ (SPECTRUM.heat_capacity*SPECTRUM.speed**2)/3
    acf, error = spectrum_acf(SPECTRUM, 'DiffWall', 0.0, 1.0, time, 4000, rng=14)
    assert np.all(np.abs(acf - bulk)[5::20] < 5*error[5::20] + 0.002*bulk[0])  # The first steps are averages over a corner

    for run, table in (
            (spectrum_acf(SPECTRUM, 'DiffWall', 0.9, 1.0, time, 4000, rng=15), suppression_table('DiffWall', 0.9, KN, rng=16)),
            (pore_spectrum_acf(SPECTRUM, LATTICES['aligned'], time, 4000, rng=15),
             pore_suppression_table(LATTICES['aligned'], KN, rng=16))):
        kappa, kappa_se = multigray_conductivity(SPECTRUM, table, 1.0)
        integral = np.sum(run[0][1:] + run[0][:-1])/2*time[1]
        assert run[0].min() < -5*run[1][np.argmin(run[0])]  # Anticorrelated
        assert integral == pytest.approx(kappa, abs=4*kappa_se + 0.02)
        assert run[0][0] == pytest.approx(bulk[0], rel=0.1)


def test_error_covers_the_scatter_between_seeds():
    runs = np.array([multigray_conductivity(SPECTRUM, suppression_table('DiffCyli', 0.8, [0.03, 0.3, 3], 1000, rng=seed), 1.0)
                     for seed in range(60)])
    assert np.std(runs[:, 0], ddof=1) == pytest.approx(runs[:, 1].mean(), rel=0.4)  # 9 % is the error of a deviation of 60


def test_what_does_not_work_is_refused():
    with pytest.raises(ValueError, match='spectrum_acf'):
        suppression_table('DiffWall', 0.5, [1], correlation=True)
    table = suppression_table('DiffWall', 0.5, [1], 101, rng=1)
    with pytest.raises(ValueError, match='spectrum_acf'):
        multigray_acf(SPECTRUM, table, 1.0, [0.0])
    with pytest.raises(ValueError, match='too few'):
        FlightAverages(50, 6)
    with pytest.raises(ValueError, match='cosine'):
        pore_suppression_table(LATTICES['aligned'], [1], emission='uniform')
    with pytest.raises(ValueError, match='uniform'):
        wall_conductivity(1, 0.5, 'uniform')
    with pytest.raises(ValueError, match='evenly'):
        spectrum_acf(SPECTRUM, 'DiffWall', 0.5, 1.0, [0, 1, 3])
    with pytest.raises(ValueError, match='alpha'):
        suppression_table('DiffWall', 1.5, [1])
