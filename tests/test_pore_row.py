"""Rows of pores that scatter waves: the S matrix against closed forms, and the ray tracing against the Boltzmann equation"""

import numpy as np
import pytest
from test_interface_conductance import SPRING, A, cubic, exact, mass_step

from interfacephonons.interface_conductance import Interface, crystal_from_hessian
from interfacephonons.palisade import meet_row, mirror
from interfacephonons.phonon_ensemble import _isotropic, simulate_ensemble
from interfacephonons.pore_row import (
    RayRow,
    RowTable,
    WaveRow,
    balance,
    random_signs,
    row_acf,
    row_conductivity,
    row_table,
)
from interfacephonons.scattering_limits import wall_conductivity

UNIT = np.sqrt(SPRING)  # [rad/s]


def drilled(removed=((3, 0), (4, 0)), cells=3, layers=8):
    """Simple cubic crystal with a period of "cells" atoms along x and one along y. The atoms (layer, x) are left out"""
    matrix, positions, box = cubic(4, 6, np.ones(6))
    crystal = crystal_from_hessian(matrix, positions, box, 1, 16, 2)
    corner = np.stack(np.meshgrid(range(layers), range(cells), indexing='ij'), -1).reshape(-1, 2)
    kept = np.array([tuple(c) not in removed for c in corner])
    index = {tuple(c): n for n, c in enumerate(corner[kept])}
    count, copies = len(index), 4  # Along y
    force = np.zeros((copies * count,) * 2)
    for (layer, x), n in index.items():
        for copy in range(copies):
            i = copy * count + n
            for other in ((layer, (x + 1) % cells), (layer, (x - 1) % cells), (layer + 1, x), (layer - 1, x)):
                if other in index:
                    force[i, copy * count + index[other]] -= SPRING
                    force[i, i] += SPRING
                elif not 0 <= other[0] < layers:  # The crystal goes on
                    force[i, i] += SPRING
            for step in (1, -1):
                force[i, (copy + step) % copies * count + n] -= SPRING
                force[i, i] += SPRING
    places = A * np.array([[x, copy, layer] for copy in range(copies) for layer, x in index], dtype=float)
    points = A * np.array([[x, 0] for x in range(cells)], dtype=float)
    return Interface(crystal, crystal, np.kron(force, np.eye(3)), places, A * np.diag([cells, copies]),
                     A * np.diag([cells, 1.0]), count, points, points)


def test_waves_of_a_crystal():
    """Every in-plane wave vector gives a chain along z, with three waves up and three down"""
    crystal = mass_step(1).crystals[0]
    plane, omega = np.array([0.23, 0.11]), 1.5 * UNIT
    k, velocity, vectors = crystal.waves(plane, omega)
    phase = np.arccos(1 - (omega ** 2 / SPRING - 4 + 2 * np.cos(plane * A).sum()) / 2)
    assert np.sort(k[:, 2] * A) == pytest.approx(np.repeat([-phase, phase], 3), abs=1e-6)
    assert velocity == pytest.approx(1e-12 * SPRING * A * np.sin(k * A) / omega, rel=1e-5)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1)
    assert crystal.waves(plane, 4 * UNIT)[0].shape == (0, 3)


def test_scattering_at_a_mass_step():
    """All energy of a wave goes on or back, in the same polarization, with the closed form of a chain"""
    wave_vector, omega = np.array([0.23, 0.11]), 1.3 * UNIT
    result = mass_step(1).scattering(wave_vector, omega)
    share = result.probability
    assert share.sum(axis=0) == pytest.approx(1, abs=1e-3)
    assert share.sum(axis=1) == pytest.approx(1, abs=1e-3)
    passes = exact(omega, wave_vector)[0] / 3
    for side in (0, 1):
        through = share[np.ix_(result.side_out != side, result.side_in == side)]
        assert through.sum(axis=0) == pytest.approx(passes, abs=1e-4)
    assert np.all((result.velocity_in[:, 2] > 0) == (result.side_in == 0))
    assert np.all((result.velocity_out[:, 2] > 0) == (result.side_out == 1))


@pytest.mark.parametrize('omega', [0.4, 1.3, 2.6])
def test_scattering_at_pores(omega):
    """Energy is conserved, the row looks the same from both sides, and the sum is the trace formula"""
    interface = drilled()
    wave_vector = np.array([0.06, 0.13])
    result = interface.scattering(wave_vector, omega * UNIT)
    share = result.probability
    assert share.sum(axis=0) == pytest.approx(1, abs=1e-3)
    assert share.sum(axis=1) == pytest.approx(1, abs=1e-3)
    total = interface.transmission(wave_vector, np.array([omega * UNIT]))[0]
    up = share[np.ix_(result.side_out == 1, result.side_in == 0)].sum()
    down = share[np.ix_(result.side_out == 0, result.side_in == 1)].sum()
    assert (up, down) == pytest.approx((total, total), abs=1e-3)
    assert 0 < total < 0.98 * interface.modes(0, wave_vector, np.array([omega * UNIT]))[0]


def test_long_waves_do_not_see_small_pores():
    interface = drilled()
    passes = [interface.transmission(np.zeros(2), np.array([w * UNIT]))[0] / 3 for w in (0.3, 0.1, 0.03)]
    assert passes[0] < passes[1] < passes[2]
    assert passes[2] == pytest.approx(1, abs=0.01)


@pytest.fixture(scope='module')
def table():
    return row_table(drilled(), 1e-12 * UNIT * np.arange(0.1, 3.5, 0.2), (2, 5))


def test_table_counts_the_modes(table):
    """Three modes for each atom, and their mean squared velocity is the same along x and y"""
    assert table.density.sum() == pytest.approx(3 / (0.1 * A) ** 3, rel=0.1)
    mean = np.average(table.velocity ** 2, axis=0, weights=table.density)
    assert mean == pytest.approx(np.full(3, mean.mean()), rel=0.08)
    assert table.heat_capacity(300.0, classical=True).sum() == pytest.approx(3 / (0.1 * A) ** 3 * 1.380649e4, rel=0.1)


def test_table_in_equilibrium(table):
    """What arrives in each mode of a gas in equilibrium also leaves in it, and rough cylinders do the same"""
    rng = np.random.default_rng(1)
    flux = table.density * np.abs(table.velocity[:, 0])
    mode = rng.choice(len(flux), 200000, p=flux / flux.sum())
    for row in (WaveRow(table), RayRow(table, 0.6)):
        after, sign = row.meet(mode, random_signs(len(mode), rng), rng)
        assert np.allclose(table.omega[after], table.omega[mode])
        for values in (np.abs(table.velocity), table.velocity ** 2):
            expected = np.average(values, axis=0, weights=flux)
            error = np.sqrt(np.average((values - expected) ** 2, axis=0, weights=flux) / len(mode))
            assert np.all(np.abs(values[after].mean(axis=0) - expected) < 4.5 * error)
        assert np.abs((table.velocity[after] * sign).mean(axis=0)).max() < 0.02 * np.abs(table.velocity).max()


def test_table_draws_the_shares(table):
    rng = np.random.default_rng(2)
    one = int(np.argmax(table.size))
    begin = np.concatenate([[0], np.cumsum(table.size)])[one]
    drawn = table.scatter(np.full(100000, one), rng) - table.first[one]
    share = table.shares[begin:begin + table.size[one]]
    found = np.bincount(drawn, minlength=table.size[one]) / 100000
    assert found == pytest.approx(share, abs=0.008)
    leaving = table.velocity[table.first[one] + np.arange(table.size[one]), 0]
    assert table.transmission()[one] == pytest.approx(share[leaving * table.velocity[one, 0] > 0].sum())


def test_save_and_join(table, tmp_path):
    omega = 1e-12 * UNIT * np.arange(0.1, 3.5, 0.2)
    points = 10 * len(omega)
    parts = [row_table(drilled(), omega, (2, 5), slice(*ends)) for ends in ((0, 77), (77, points))]
    RowTable.join(parts).save(tmp_path / 'table.npz')
    loaded = RowTable.load(tmp_path / 'table.npz')
    for name in ('omega', 'velocity', 'density', 'first', 'size', 'shares', 'pitch'):
        assert np.allclose(getattr(loaded, name), getattr(table, name))


def test_balance():
    shares = balance(np.random.default_rng(0).uniform(0.5, 1, (6, 6)))
    assert shares.sum(axis=0) == pytest.approx(1)
    assert shares.sum(axis=1) == pytest.approx(1)


def walls(alpha, num=400):
    """A gray gas with the speed 1 whose phonons are turned back with the probability alpha"""
    mu = (np.arange(num) + 0.5) / num
    phi = np.pi / 2 * ((np.arange(num) * 0.618034) % 1)
    side = np.sqrt(1 - mu ** 2)
    velocity = np.column_stack([mu, side * np.cos(phi), side * np.sin(phi)])
    both = np.stack([velocity, velocity * [-1, 1, 1]], axis=1).reshape(-1, 3)
    pair = np.array([1 - alpha, alpha, alpha, 1 - alpha])
    return RowTable(np.full(2 * num, 1.0), both, np.full(2 * num, 1.0), np.repeat(2 * np.arange(num), 2),
                    np.full(2 * num, 2), np.tile(pair, num), 1.0)


@pytest.mark.parametrize('alpha, kn', [(0.5, 1.0), (0.9, 0.5), (0.3, 20.0)])
def test_conductivity_between_walls(alpha, kn):
    """The Boltzmann equation, solved directly in scattering_limits.py"""
    result = row_conductivity(WaveRow(walls(alpha)), 1.0, 1 / kn, ranges=1, rng=3)
    expected = wall_conductivity(kn, alpha, 'specular')[0]
    assert result.kappa / result.bulk == pytest.approx(expected, abs=4 * result.kappa_se / result.bulk + 1e-3)
    assert result.kappa_se < 0.03 * result.kappa
    assert result.kappa_omega.sum() == pytest.approx(result.kappa, rel=0.02)


def test_rows_that_scatter_nothing():
    """With alpha = 0 both rows leave the conductivity of the crystal"""
    for row in (WaveRow(walls(0.0)), RayRow(walls(0.5), 0.0)):
        result = row_conductivity(row, 1.0, 0.7, num_phonons=4000, ranges=1, rng=1)
        assert result.kappa == pytest.approx(result.bulk, abs=4 * result.kappa_se + 1e-3 * result.bulk)
        assert result.kappa_se < 0.01 * result.bulk


def test_correlation_between_walls():
    """The integral of the autocorrelation is the conductivity"""
    time = np.linspace(0, 12, 241)
    table = walls(0.5)
    acf, acf_se = row_acf(WaveRow(table), 1.0, 1.0, time, num_phonons=20000, rng=5)
    result = row_conductivity(WaveRow(table), 1.0, 1.0, ranges=1, rng=6)
    integral = np.sum((acf[1:, 0] + acf[:-1, 0]) / 2) * time[1]
    assert integral == pytest.approx(result.kappa, rel=0.05)
    assert acf[0] == pytest.approx(result.bulk * np.ones(3), rel=0.05)  # Lifetime 1


def test_rough_cylinders_in_a_gray_gas():
    """The ray model for the modes of a crystal is the palisade model if the speed is the same in all directions"""
    result = row_conductivity(RayRow(walls(0.0), 0.6), 1.0, 1.0, num_phonons=20000, ranges=1, rng=8)
    other = simulate_ensemble("DiffCyli", 1.0, 1.0, 1.0, 0.6, num_phonons=8000, rng=9)
    error = np.hypot(result.kappa_se / result.bulk, 3 * other.kappa_cv_se[0])
    assert result.kappa / result.bulk == pytest.approx(3 * other.kappa_cv[0], abs=4 * error)


def test_meet_row_hands_on_columns():
    """The reflection knows which phonon it is"""
    direction = _isotropic(500, np.random.default_rng(1))
    seen = []

    def reflect(before, normal):
        seen.extend(before[:, 3])
        return np.column_stack([mirror(before[:, :3], normal), before[:, 3]])

    out = meet_row(np.column_stack([direction, np.arange(500)]), 0.7, reflect, np.random.default_rng(2))
    plain = meet_row(direction, 0.7, mirror, np.random.default_rng(2))
    assert np.allclose(out[:, :3], plain)
    assert np.array_equal(out[:, 3], np.arange(500))
    assert set(seen) == set(np.flatnonzero(np.any(plain != direction, axis=1)))
