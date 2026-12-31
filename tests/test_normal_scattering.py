"""
Normal collisions that conserve momentum, against Callaway's formula, an exact solution of the Boltzmann equation between
walls, and paths that carry the momentum themselves. The spectra are made up for testing
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from interfacephonons import pore_ray_tracing as prt
from interfacephonons.endless_paths import average
from interfacephonons.normal_scattering import (
    NormalSpectrum,
    callaway_conductivity,
    drift_acf,
    drift_conductivity,
    drift_table,
    load_phono3py_normal,
    pore_drift_acf,
    pore_drift_table,
)
from interfacephonons.phonon_ensemble import _emit
from interfacephonons.phonon_spectrum import multigray_conductivity, spectrum_acf, suppression_table
from interfacephonons.pore_ray_tracing import LAYOUTS, PoreLattice, pore_suppression_table
from interfacephonons.scattering_limits import wall_conductivity

KN = np.logspace(-2, 1, 11)
MODES = ([3.0, 1.5, 1.0], [1.0, 2.0, 1.5], [0.05, 0.3, 2.0])  # As in test_temperature_field.py
MIXED = NormalSpectrum(*MODES, [0.8, 0.5, 0.2], [1.0, 0.6, -0.3])  # The last mode has q against v
TILTED = NormalSpectrum(*MODES, [0.8, 0.5, 0.2], [1.0, 0.6, -0.3], [0.4, 0.4, 0.4])
WALLS = {'SpecWall': 'specular', 'DiffWall': 'cosine'}


def gray(kn, normal):
    """Bulk conductivity kn without normal collisions, kn/(1 - normal) with them"""
    return NormalSpectrum([3.0], [1.0], [kn], [normal], [1.0])


@lru_cache
def table(mode, alpha, num=40000):
    return drift_table(mode, alpha, KN, num, rng=1)


@lru_cache
def pore_table(layout, num=20000):
    return pore_drift_table(PoreLattice(1.0, 0.4, 0.16, layout), [0.1, 0.3, 1.0, 3.0], num, rng=1)


def integral(values, time):
    return np.sum(values[1:] + values[:-1])/2*time[1]


def walls_with_drift(spectrum, alpha, mirror, cells=60, angles=24):

    """
    Exact conductivity across walls at a distance of 1, by linear algebra: discrete angles, T and w constant in each cell

    As "planes" in test_endless_paths.py. A phonon of the mode i leaves a collision with the energy T(x) + a_i mu w(x). T is
    odd and w even about the middle, which leaves mu > 0 to solve for. Only for modes without a part of q aside.
    """

    mu, weights = np.polynomial.legendre.leggauss(angles)
    mu, weights = (mu + 1)/2, weights/2
    lag = np.arange(cells)[:, None] - np.arange(cells)
    rate = spectrum.heat_capacity/spectrum.lifetime
    a = spectrum.normal*spectrum.momentum
    norm = np.repeat([rate.sum(), np.sum(rate*a*spectrum.momentum)/3 or 1.0], cells)
    system, flux = np.zeros((2*cells, 2*cells + 1)), np.zeros(2*cells + 1)
    for i, kn in enumerate(spectrum.mean_free_path):
        flown = 1/cells/(kn*mu)
        decay = np.exp(-flown)
        mean = (1 - decay)/flown
        inside = np.where(lag > 0, decay[:, None, None]**np.maximum(lag - 1, 0)*((1 - decay)*mean)[:, None, None],
                          np.eye(cells)*(1 - mean)[:, None, None])
        end = decay[:, None]**np.arange(cells)[::-1]*(1 - decay)[:, None]
        entry = decay[:, None]**np.arange(cells)*mean[:, None]
        back = np.eye(angles) if mirror else np.tile(2*mu*weights, (angles, 1))
        pass_on = (1 - alpha)*np.eye(angles) - alpha*back
        # What leaves the collisions in each cell, for a unit of T and of w in each cell, and for the gradient
        source = np.concatenate([np.tile(np.eye(cells), (angles, 1, 1)), a[i]*mu[:, None, None]*np.eye(cells),
                                 np.tile(-kn*mu[:, None, None], (1, cells, 1))], axis=2)
        enters = np.linalg.solve(np.eye(angles) - pass_on*decay**cells, pass_on @ np.einsum('mj,mjk->mk', end, source))
        h = inside @ source + entry[:, :, None]*enters[:, None]
        energy, momentum = np.einsum('m,mjk->jk', weights, h), np.einsum('m,mjk->jk', weights*mu, h)
        system[:cells] += rate[i]*(energy - energy[::-1])/2
        system[cells:] += rate[i]*a[i]*(momentum + momentum[::-1])/2
        flux += spectrum.heat_capacity[i]*spectrum.speed[i]*momentum.mean(axis=0)
    fields = np.linalg.lstsq(np.diag(norm) - system[:, :-1], system[:, -1], rcond=1e-12)[0]
    return -float(flux[:-1] @ fields + flux[-1])


@pytest.mark.parametrize('spectrum', [gray(1.0, 0.5), gray(3.0, 0.9), MIXED, TILTED])
def test_bulk_is_callaways_formula(spectrum):
    run = drift_conductivity(spectrum, table('DiffWall', 0.0), 1.0)
    exact = callaway_conductivity(spectrum)
    assert abs(run.kappa - exact) < 4*run.kappa_se
    assert run.kappa_se < 0.01*exact
    assert run.without == pytest.approx(spectrum.kappa.sum(), rel=1e-3)


def test_callaways_formula_has_its_limits():
    for normal in (0.0, 0.3, 0.9):  # Without dispersion only the Umklapp collisions resist
        assert callaway_conductivity(gray(2.0, normal)) == pytest.approx(2/(1 - normal))
    assert callaway_conductivity(gray(1.0, 1.0)) == np.inf
    assert MIXED.kappa.sum() < callaway_conductivity(TILTED) < callaway_conductivity(MIXED)


@pytest.mark.parametrize('mode', WALLS)
@pytest.mark.parametrize('alpha', [0.5, 0.9])
@pytest.mark.parametrize('spectrum', [gray(1.0, 0.5), gray(0.1, 0.8), MIXED])
def test_walls_match_the_boltzmann_equation(mode, alpha, spectrum):
    run = drift_conductivity(spectrum, table(mode, alpha), 1.0)
    exact = walls_with_drift(spectrum, alpha, mode == 'SpecWall')
    assert abs(run.kappa - exact) < 4*run.kappa_se
    assert run.kappa_se < 0.07*exact
    assert exact > run.without + 2*run.without_se or alpha == 0.9  # The drift matters


def test_the_exact_solution_has_its_own_limits():
    assert walls_with_drift(MIXED, 0.0, True) == pytest.approx(callaway_conductivity(MIXED), rel=1e-6)
    for mode, reflection in WALLS.items():
        exact = wall_conductivity(1.0, 0.9, reflection)[0]
        assert walls_with_drift(gray(1.0, 0.0), 0.9, mode == 'SpecWall') == pytest.approx(exact, abs=2e-4)


def test_without_normal_collisions_nothing_changes():
    resistive = NormalSpectrum(*MODES, [0, 0, 0], [1.0, 0.6, 0.3])
    run = drift_conductivity(resistive, table('DiffWall', 0.9, 2000), 1.0)
    before = multigray_conductivity(resistive, suppression_table('DiffWall', 0.9, KN, 2000, rng=1), 1.0)
    assert (run.kappa, run.kappa_se) == pytest.approx(before)
    assert (run.without, run.gain, run.gain_se) == pytest.approx((before[0], 0, 0), abs=1e-9)
    pores = pore_drift_table(PoreLattice(1.0, 0.4, 0.16), [0.3, 1], 1000, thermalization=0.5, rng=1)
    before = pore_suppression_table(PoreLattice(1.0, 0.4, 0.16), [0.3, 1], 1000, thermalization=0.5, rng=1)
    assert pores.flights.moments == pytest.approx(before.moments)
    time = np.linspace(0, 4, 41)
    run = drift_acf(resistive, 'DiffWall', 0.9, 1.0, time, 200, rng=1)
    assert run.acf == pytest.approx(run.without)


@pytest.mark.parametrize('mode', ['SpecWall', 'DiffWall', 'SpecCyli', 'DiffCyli'])
def test_closed_rows_let_no_heat_through(mode):
    run = drift_conductivity(MIXED, table(mode, 1.0, 2000), 1.0)
    assert run.kappa == pytest.approx(0, abs=1e-3)
    assert np.isnan(run.gain)


def carried_along(lattice, normal, num, rng):

    """
    Conductivity of a gray gas over the bulk one without drift and its error, from paths that know the momentum: a direction
    after a collision has the density (1 + 3 normal cos)/(4 pi) about the one before. That is not negative up to normal = 1/3
    """

    def trace(recorder, count):
        place, direction = prt._birth_places(count, lattice, rng), prt._isotropic(count, rng)
        left = rng.exponential(1.0, count)
        while not recorder.done:
            flight, is_hit, side, speed = prt._next_event(place, direction, lattice)
            inside = flight >= left
            duration = np.minimum(flight, left)
            recorder.record(duration, direction, direction, is_hit & ~inside)
            left -= duration
            place += speed*duration[:, None]
            cross, hit = np.flatnonzero(~is_hit & ~inside), np.flatnonzero(is_hit & ~inside)
            place[cross, side[cross]] = -0.5*np.sign(speed[cross, side[cross]])
            start = place[hit] - speed[hit]*flight[hit, None]
            place[hit], normals = prt._touch(start, direction[hit], flight[hit], lattice)
            direction[hit] = _emit(normals, 'cosine', rng)
            again = np.flatnonzero(inside)
            cosine = rng.uniform(-1, 1, len(again))
            forward = rng.random(len(again)) < 3*normal
            cosine[forward] = np.sqrt(2*cosine[forward] + 2) - 1  # Density (1 + cos)/2
            across = np.cross(direction[again], prt._isotropic(len(again), rng))
            across /= np.linalg.norm(across, axis=1, keepdims=True)
            direction[again] = cosine[:, None]*direction[again] + np.sqrt(1 - cosine**2)[:, None]*across
            left[again] = rng.exponential(1.0, len(again))

    run = average(trace, num, 5000, 15.0, 0.0, 0)
    return 3*run.kappa[0][0], 3*run.kappa[1][0]


@pytest.mark.parametrize('layout', LAYOUTS)
def test_pores_agree_with_paths_that_carry_the_momentum(layout):
    kappa, error = carried_along(PoreLattice(1.0, 0.4, 0.16, layout), 1/3, 10000, np.random.default_rng(2))
    run = drift_conductivity(gray(1.0, 1/3), pore_table(layout), 1.0)
    assert abs(run.kappa - kappa) < 4*np.hypot(run.kappa_se, error)
    assert error < 0.06*kappa
    if layout == 'staggered':
        assert kappa - run.without > 4*np.hypot(run.without_se, error)


def test_correlation_in_the_bulk_decays_with_the_umklapp_rate():
    time = np.linspace(0, 12, 301)
    run = drift_acf(gray(1.0, 0.5), 'DiffWall', 0.0, 1.0, time, 4000, rng=1)
    assert np.all(np.abs(run.acf - np.exp(-time/2))[5::20] < 4*run.acf_se[5::20] + 0.01)
    assert np.all(np.abs(run.without - np.exp(-time))[5::20] < 4*run.without_se[5::20] + 0.01)


def test_correlation_integrates_to_the_conductivity():
    time = np.linspace(0, 12, 241)
    runs = [(drift_acf(spectrum, 'DiffWall', 0.9, 1.0, time, 3000, rng=2), walls_with_drift(spectrum, 0.9, False))
            for spectrum in (gray(1.0, 0.5), MIXED)]
    pores = PoreLattice(1.0, 0.4, 0.16)
    runs.append((pore_drift_acf(gray(0.3, 0.8), pores, time, 1500, rng=3),
                 drift_conductivity(gray(0.3, 0.8), pore_table('aligned'), 1.0).kappa))
    for run, kappa in runs:
        assert integral(run.acf, time) == pytest.approx(kappa, abs=0.03)
        assert run.acf.min() < -5*run.acf_se[np.argmin(run.acf)]  # Anticorrelated
    # The drift makes the dip deeper, and the conductivity larger
    assert runs[2][0].acf.min() < 1.5*runs[2][0].without.min()
    assert integral(runs[2][0].acf, time) > integral(runs[2][0].without, time) + 0.02


def test_correlation_without_drift_is_that_of_the_spectrum():
    time = np.linspace(0, 6, 61)
    run = drift_acf(MIXED, 'SpecCyli', 0.8, 1.0, time, 2000, rng=4)
    other, error = spectrum_acf(MIXED, 'SpecCyli', 0.8, 1.0, time, 2000, rng=5)
    assert np.all(np.abs(run.without - other)[::5] < 5*np.hypot(run.without_se, error)[::5])


def test_errors_cover_the_scatter_between_seeds():
    runs = [drift_conductivity(MIXED, drift_table('DiffCyli', 0.8, [0.03, 0.3, 3], 1000, rng=seed), 1.0)
            for seed in range(60)]
    for name in ('kappa', 'gain'):
        scatter = np.std([getattr(run, name) for run in runs], ddof=1)
        assert scatter == pytest.approx(np.mean([getattr(run, name + '_se') for run in runs]), rel=0.4)


def test_phono3py_file_with_normal_collisions(tmp_path):
    h5py = pytest.importorskip('h5py')
    stored = json.loads((Path(__file__).parent/'data'/'phono3py-si-m222.json').read_text())
    path, cell = tmp_path/'kappa.hdf5', 2.716*(1 - np.eye(3))
    with h5py.File(path, 'w') as file:
        for name, values in stored.items():
            if name != 'comment':
                file[name] = values
    with pytest.raises(ValueError, match='--nu'):
        load_phono3py_normal(path, 300, cell)
    with h5py.File(path, 'a') as file:
        file['gamma_N'] = 0.25*file['gamma'][:]
        file['qpoint'] = [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 1.0]]  # The last one is X, plus a reciprocal vector
        velocity = file['group_velocity'][:]
        velocity[1, 0] = [10.0, 0, 0]
        file['group_velocity'][...] = velocity
        frequency = file['frequency'][:]
    spectrum = load_phono3py_normal(path, 300, cell)
    live = spectrum.lifetime > 0
    assert np.all((spectrum.normal[live] > 0) & (spectrum.normal[live] <= 0.25 + 1e-9))  # The rest are isotopes
    q = np.repeat(2e10*np.pi/5.432*np.array([0, np.sqrt(3)/2, 1]), 6)  # Gamma, L and X [rad/m]
    total = np.hypot(spectrum.momentum, spectrum.aside)
    assert total[live] == pytest.approx((q/(2e12*np.pi*frequency.ravel()))[live])
    assert abs(spectrum.momentum[6]) == pytest.approx(total[6]/np.sqrt(3))  # (1, 1, 1) against (1, 0, 0)


def test_what_does_not_work_is_refused():
    with pytest.raises(ValueError, match='between 0 and 1'):
        gray(1.0, 1.5)
    with pytest.raises(ValueError, match='needs'):
        NormalSpectrum([1], [1], [1])
    with pytest.raises(ValueError, match='one entry'):
        NormalSpectrum([1], [1], [1], [0.5, 0.5], [1])
    with pytest.raises(ValueError, match='alpha'):
        drift_table('DiffWall', 1.5, [1])
    with pytest.raises(ValueError, match='spacing'):
        drift_conductivity(MIXED, table('DiffWall', 0.0), 0.0)
    with pytest.raises(ValueError, match='evenly'):
        drift_acf(MIXED, 'DiffWall', 0.5, 1.0, [0, 1, 3])
    with pytest.raises(ValueError, match='phonons'):
        drift_acf(MIXED, 'DiffWall', 0.5, 1.0, [0, 1], 10)
