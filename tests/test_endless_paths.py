"""Phonons that are emitted again where they scatter in the crystal, the default, against exact results. Values over the bulk"""

import numpy as np
import pytest

from interfacephonons import endless_paths
from interfacephonons.confined_conductivity import film_in_plane, stack_cross_plane
from interfacephonons.phonon_ensemble import MODES, simulate_ensemble
from interfacephonons.pore_ray_tracing import LAYOUTS, PoreLattice, simulate_pores
from interfacephonons.scattering_limits import wall_conductivity

by_layout = pytest.mark.parametrize('layout', LAYOUTS)


def walls(mode, kn, alpha, num=4000, emission='cosine', **options):
    return simulate_ensemble(mode, 1, 1, 1 / kn, alpha, num, emission, rng=1, time_step=0.05, **options)


def pores(lattice, num=4000, **options):
    return simulate_pores(lattice, 1, 1, num, rng=1, **{'emission': 'cosine', 'time': [], **options})


def planes(kn, alpha, mirror, cells=200):
    """
    Exact conductivity through planes from the Boltzmann equation, by linear algebra and without random numbers

    The energy in a unit gradient is x + h(x, mu), with x over the distance of the planes. Energy conservation makes the
    emitted energy the mean of h over angles, and h(1 - x, -mu) = -h(x, mu) leaves mu > 0 to solve for.
    """
    mu, weights = np.polynomial.legendre.leggauss(40)
    mu, weights = (mu + 1) / 2, weights / 2
    size = 1 / cells
    flown = size / (kn * mu)
    decay = np.exp(-flown)
    mean = (1 - decay) / flown  # Average over a cell of what enters it
    lag = np.arange(cells)[:, None] - np.arange(cells)
    # h in the cells and at the far plane, per unit emission in each cell, without what enters at x = 0
    inside = np.where(lag > 0, decay[:, None, None]**np.maximum(lag - 1, 0) * ((1 - decay) * mean)[:, None, None],
                      np.eye(cells) * (1 - mean)[:, None, None])
    end = decay[:, None]**np.arange(cells)[::-1] * (1 - decay)[:, None]
    entry = decay[:, None]**np.arange(cells) * mean[:, None]
    through = decay**cells
    # What enters: (1 - alpha) h(1, mu) + alpha h(0, -mu), and the last is -h(1, mu), or its mean for a diffuse plane
    back = np.eye(len(mu)) if mirror else np.tile(2 * mu * weights, (len(mu), 1))
    pass_on = (1 - alpha) * np.eye(len(mu)) - alpha * back
    enters = np.linalg.solve(np.eye(len(mu)) - pass_on * through, pass_on @ end)
    source = -kn * mu  # The gradient acts like an emission, the same in all cells
    enters_0 = np.linalg.solve(np.eye(len(mu)) - pass_on * through, pass_on @ (end.sum(axis=1) * source))
    h = inside + entry[:, :, None] * enters[:, None, :]
    h_0 = inside.sum(axis=2) * source[:, None] + entry * enters_0[:, None]
    average = np.einsum('m,mij->ij', weights, h)
    average = (average - average[::-1]) / 2
    average_0 = weights @ h_0
    emitted = np.linalg.solve(np.eye(cells) - average, (average_0 - average_0[::-1]) / 2)
    return -3 / kn * np.sum(weights * mu * np.mean(h @ emitted + h_0, axis=1))


def test_the_exact_solution_has_its_own_limits():
    """And agrees with the one in interfacephonons.scattering_limits, which takes the temperature as linear in each cell"""
    for kn, alpha in ((0.3, 0.9), (1, 0.5), (10, 0.9)):
        for mirror, reflection in ((True, 'specular'), (False, 'cosine')):
            assert wall_conductivity(kn, alpha, reflection)[0] == pytest.approx(planes(kn, alpha, mirror), abs=5e-5)
    assert planes(1, 0, True) == pytest.approx(1)
    assert planes(1, 1, True) == pytest.approx(0, abs=2e-5)  # Error of the cells
    assert planes(1, 1, False) == pytest.approx(0, abs=2e-5)  # Error of the cells
    assert planes(1e3, 0.3, True) == pytest.approx(wall_conductivity(1e3, 0.3, 'specular', re_emission=False)[0], rel=2e-3)
    for mirror in (True, False):
        assert planes(1, 0.9, mirror) == pytest.approx(stack_cross_plane(1, 1, 0.9), rel=0.05)


@pytest.mark.parametrize('mode', MODES)
def test_without_scatterers_everything_is_bulk(mode):
    run = simulate_ensemble(mode, v_g=5.0, tau_mean=0.5, L=1.0, alpha=0.0, num_phonons=4000, rng=2)
    bulk = 5.0**2 * 0.5 / 3
    assert np.all(np.abs(run.kappa - bulk) < 4 * run.kappa_se)
    assert run.kappa_cv == pytest.approx(np.full(3, bulk))  # Free paths are their own control variate
    decay = np.exp(-run.time / 0.5)
    assert np.all(np.abs(run.acf - 5.0**2 / 3 * decay)[::20] < 5 * run.acf_se[::20])
    assert run.spectrum[0] / 2 == pytest.approx(run.kappa_time[-1], rel=0.01)


@pytest.mark.parametrize('mode', ['SpecWall', 'DiffWall'])
@pytest.mark.parametrize('kn', [0.3, 1, 5])
def test_closed_walls_let_no_heat_through(mode, kn):
    run = walls(mode, kn, 1.0)
    assert abs(run.kappa[0]) < 4 * run.kappa_se[0] + 1e-4
    assert run.kappa_se[0] < 0.001
    ends = simulate_ensemble(mode, 1, 1, 1 / kn, 1.0, 4000, rng=1, time_step=0.5, re_emission=False)
    assert ends.kappa[0] > 10 * ends.kappa_se[0]


@pytest.mark.parametrize('mode', ['SpecWall', 'DiffWall'])
@pytest.mark.parametrize('kn, alpha', [(1, 0.9), (1, 0.5), (0.3, 0.9)])
def test_planes_match_the_boltzmann_equation(mode, kn, alpha):
    run = walls(mode, kn, alpha, 10000)
    exact = planes(kn, alpha, mode == 'SpecWall')
    assert abs(3 * run.kappa_cv[0] - exact) < 4 * 3 * run.kappa_cv_se[0]
    assert 3 * run.kappa_cv_se[0] < 0.06 * exact
    assert wall_conductivity(kn, alpha, 'specular' if mode == 'SpecWall' else 'cosine', re_emission=False)[0] > 1.1 * exact


def test_nothing_changes_along_diffuse_walls():
    """The place where a phonon scatters does not favour a direction along the walls. Exact for the cosine law"""
    run = walls('DiffWall', 1, 1.0, 10000)
    assert np.all(np.abs(3 * run.kappa_cv[1:] - film_in_plane(1, 1)) < 4 * 3 * run.kappa_cv_se[1:])
    assert np.all(np.abs(3 * run.v_squared - 1) < 4 * 3 * run.v_squared_se)


def test_nothing_changes_for_long_mean_free_paths():
    run = walls('SpecWall', 30, 0.5, 10000)
    assert abs(3 * run.kappa[0] - wall_conductivity(30, 0.5, 'specular', re_emission=False)[0]) < 4 * 3 * run.kappa_se[0]


def test_correlation_integrates_to_the_conductivity():
    """And half the window gives the same conductivity, so the default window is long enough"""
    for run in (walls('DiffWall', 1, 0.9, max_lag=8), pores(PoreLattice(1, 0.4, 0.15), time=np.linspace(0, 8, 401))):
        kappa_x = np.atleast_2d(run.kappa_time.T)[0, -1]
        assert kappa_x == pytest.approx(run.kappa[0], abs=4 * run.kappa_se[0] + 0.005)
        assert np.all(np.abs(run.kappa_half - run.kappa) < 4 * np.hypot(run.kappa_half_se, run.kappa_se))


@pytest.mark.parametrize('specularity', [0.0, 1.0])
def test_short_mean_free_paths_follow_fouriers_law(specularity):
    """
    A square array of insulating cylinders, by the series of Perrins, McKenzie, McPhedran, Proc. R. Soc. A 369, 207 (1979).
    Paths that end give 1 there. The tolerance of 0.02 is for corrections of the order of Kn
    """
    lattice = PoreLattice(1 / 0.05, 1 / 0.05, 0.35 / 0.05)
    f = lattice.porosity
    solid = 1 - 2 * f / (1 + f - 0.305827 * f**4 / (1 - 1.402958 * f**8) - 0.013362 * f**8)
    run = pores(lattice, 1000, specularity=specularity)
    across = 3 * run.kappa_cv[:2].mean()
    assert across == pytest.approx(solid / (1 - f), abs=4 * 3 * np.hypot(*run.kappa_cv_se[:2]) / 2 + 0.02)
    assert 3 * simulate_pores(lattice, 1, 1, 1000, specularity, rng=1, time=[], re_emission=False).kappa_cv[0] > 0.9


@by_layout
def test_pores_keep_detailed_balance_and_nothing_changes_along_them(layout):
    lattice = PoreLattice(0.8, 0.3, 0.12, layout)
    run = pores(lattice, 10000)
    assert np.all(np.abs(run.v_squared - 1 / 3) < 4 * run.v_squared_se)
    assert abs(run.collisions - lattice.surface_to_volume / 4) < 4 * run.collisions_se
    ends = simulate_pores(lattice, 1, 1, 10000, rng=2, time=[], re_emission=False)
    assert abs(run.kappa_cv[2] - ends.kappa_cv[2]) < 4 * np.hypot(run.kappa_cv_se[2], ends.kappa_cv_se[2])
    assert run.kappa_cv[0] < ends.kappa_cv[0] + 2 * ends.kappa_cv_se[0]
    if layout == 'aligned':
        assert run.kappa_cv[0] < 0.8 * ends.kappa_cv[0]


def test_specular_pores_leave_the_motion_along_them_alone():
    assert 3 * pores(PoreLattice(0.8, 0.3, 0.12), 500, specularity=1.0).kappa_cv[2] == pytest.approx(1)


def test_units_seeds_and_chunks():
    lattice = PoreLattice(8, 3, 1.2)
    run = simulate_pores(lattice, 5.0, 2.0, 300, rng=3, time=[0, 0.5, 1.0])
    same = simulate_pores(PoreLattice(0.8, 0.3, 0.12), 1, 1, 300, rng=3, time=[0, 0.25, 0.5])
    assert run.kappa == pytest.approx(50 * same.kappa)
    assert run.kappa_half == pytest.approx(50 * same.kappa_half)
    assert run.kappa_time == pytest.approx(50 * same.kappa_time)
    assert run.acf == pytest.approx(25 * same.acf)
    assert run.window == pytest.approx(2 * same.window)
    assert simulate_pores(lattice, 5.0, 2.0, 301, rng=3, time=[], chunk=100).kappa.shape == (3,)
    assert walls('SpecCyli', 2, 0.8, 301, chunk=100, window=5.0).window == 5


def test_standard_errors_match_the_scatter_between_seeds():
    runs = [simulate_pores(PoreLattice(1, 0.4, 0.15), 1, 1, 100, rng=seed, time=[0, 0.5])
            for seed in range(60)]
    for name in ('kappa', 'kappa_cv', 'kappa_half', 'acf', 'v_squared', 'collisions'):
        scatter = np.std([getattr(run, name) for run in runs], axis=0, ddof=1)
        quoted = np.mean([getattr(run, name + '_se') for run in runs], axis=0)
        assert scatter == pytest.approx(quoted, rel=0.4), name


def test_grid_records_straight_flights():
    grid = endless_paths._Grid(1, 0.5, 0.25, 4)  # 0.5 to 1.5
    velocity = np.array([[1.0, -2.0, 0.0]])
    for now, duration in ((0.0, 0.6), (0.6, 0.05), (0.65, 1.0)):
        grid.record(np.array([now]), np.array([duration]), now * velocity, velocity)
    assert grid.position[0] == pytest.approx(np.arange(0.5, 1.51, 0.25)[:, None] * velocity)


@pytest.mark.parametrize('wrong', [dict(thermalization=1.5), dict(time=[0, 1, 3]), dict(window=0.0)])
def test_wrong_options_are_refused(wrong):
    with pytest.raises(ValueError):
        pores(PoreLattice(1, 0.4, 0.15), 10, **wrong)
