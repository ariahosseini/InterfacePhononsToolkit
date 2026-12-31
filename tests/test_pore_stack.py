"""Rows of pores one behind the other: harmonic motion against closed forms, energy balance and the S matrix of one row"""

import numpy as np
import pytest
from test_interface_conductance import SPRING, A
from test_pore_row import UNIT, drilled

from interfacephonons.hole_scattering import absorbing_layers
from interfacephonons.pore_row import RowTable
from interfacephonons.pore_stack import (
    PoreStack,
    current_correlation,
    evolve,
    follow_rays,
    ray_correlation,
    thermal_correlation,
)

FASTEST = np.sqrt(12 * SPRING) * 1e-12  # [rad/ps]
STEP = 0.1 / FASTEST
Z = (0, 0, 1)


def ideal():
    return drilled(removed=())


def crossing(gaps, q=0.9, sigma=0.06, start=0.0, layers=170, interface=None):
    """A packet and the run in which it covers a number of layers"""
    stack = PoreStack(interface or drilled(), gaps)
    u, v, omega, speed, weight = stack.packet((0, 0, q / A), Z, sigma / A, start or stack.positions[0, 2] + 100 * A)
    duration = layers * A / speed[len(speed) // 2]
    return stack, omega, speed, weight, evolve(stack, u, v, duration, step=STEP, every=10)


def test_packet_in_a_crystal():
    """The energy stays, moves with the group velocity, and the heat current is the energy times this velocity"""
    stack, omega, speed, weight, run = crossing([140, 140], layers=60, interface=ideal())
    k = 0.9 / A
    assert omega[200] == pytest.approx(2e-12 * UNIT * np.sin(k * A / 2), rel=1e-6)
    assert speed[200] == pytest.approx(1e-12 * UNIT * A * np.cos(k * A / 2), rel=1e-4)
    assert run.energy.sum(axis=1) == pytest.approx(1, abs=1e-3)
    mean = weight @ speed
    assert run.current == pytest.approx(mean, rel=2e-3)
    middle = run.energy @ (np.arange(run.energy.shape[1]) * A)
    assert (middle[-1] - middle[0]) / run.time[-1] == pytest.approx(mean, rel=3e-3)


def test_current_moves_the_energy():
    """Over any time, also at the pores, the current adds up to the change of sum_i z_i e_i, less the local part"""
    stack, *_ = crossing([120, 5, 60], layers=1)
    u, v, _, speed, _ = stack.packet((0, 0, 0.9 / A), Z, 0.06 / A, 100 * A)
    matrix, local, z = stack.matrix(), stack._local(), np.repeat(stack.positions[:, 2], 3)
    assert abs(local).max() > 0.1 * abs(matrix).max()  # Otherwise this would not test it

    def moment(u, v):
        return z @ (v ** 2 + u * (matrix @ u)) / 2 - u @ (local @ u) / 4

    run = evolve(stack, u, v, 32 * A / speed[200], step=STEP / 2, every=2)
    assert not np.allclose(run.current, run.current[0], rtol=0.1)
    assert np.trapezoid(run.current, run.time) == pytest.approx(moment(run.u, run.v) - moment(u, v), rel=1e-3)


def test_no_current_if_all_atoms_move_together():
    stack = PoreStack(drilled(), [2, 0], periodic=True)
    together = np.tile([0.3, 0.5, 0.7], len(stack.positions))
    assert stack.matrix() @ together == pytest.approx(0, abs=1e-9 * abs(stack.matrix()).max())
    across = stack.matrix(current=True)
    assert np.abs(across @ together).max() > 0.1 * abs(across).max()
    assert (across - stack._local()) @ together == pytest.approx(0, abs=1e-9 * abs(across).max())


def test_one_row_against_the_s_matrix():
    """A row passes the share of a packet that the S matrix says, for waves and for particles"""
    stack, omega, _, weight, run = crossing([170, 170], start=130 * A, layers=100)
    upper = np.arange(run.energy.shape[1]) * A > stack.rows[0]
    passes = 0
    chosen = np.arange(80, 321, 10)
    for n in chosen:
        result = stack.interface.scattering(np.zeros(2), omega[n] * 1e12)
        incoming = np.flatnonzero((result.side_in == 0) & (np.abs(np.array(result.vectors_in)[:, 2]) > 0.99) &
                                  (np.abs(result.wave_vector_in[:, :2]).max(axis=1) < 1e-6))
        passes += weight[n] / weight[chosen].sum() * result.probability[result.side_out == 1][:, incoming].sum()
    assert 0.05 < passes < 0.95
    assert run.energy[-1, upper].sum() == pytest.approx(passes, abs=0.01)
    rays = follow_rays(stack, (0, 0, 0.9 / A), Z, 0.06 / A, 130 * A, run.time, num=2000, rng=1)
    assert np.mean(rays.place[-1] > stack.rows[0]) == pytest.approx(passes, abs=0.012)


def test_two_rows_hold_energy():
    """Particles in a gap between rows that pass the share T: the energy falls to 1 - T at each row"""
    stack = PoreStack(drilled(), [60, 200, 60])
    start = stack.rows.mean()
    speed = stack.packet((0, 0, 0.9 / A), Z, 0.06 / A, start)[3][200]
    time = np.linspace(0, 170 * A / speed, 50)
    u, v, *_ = stack.packet((0, 0, 0.9 / A), Z, 0.06 / A, start)
    damping = absorbing_layers(stack.positions, np.array([1e9, 1e9, stack.height]), 50 * A, speed, axes=(2,))
    run = evolve(stack, u, v, time[-1], step=STEP, every=10, damping=damping)
    z = np.arange(run.energy.shape[1]) * A
    held = run.energy[-1, (z > stack.rows[0]) & (z < stack.rows[1])].sum()
    rays = follow_rays(stack, (0, 0, 0.9 / A), Z, 0.06 / A, start, time, num=2000, rng=2)
    inside = np.mean((rays.place > stack.rows[0]) & (rays.place < stack.rows[1]), axis=1)
    assert inside[0] == 1 and 0.05 < inside[-1] < 0.95
    assert held == pytest.approx(inside[-1], abs=0.015)  # Only one row was met: nothing interferes
    assert run.energy[-1].sum() + run.absorbed[-1].sum() == pytest.approx(1, abs=2e-3)
    assert run.absorbed[-1, 1] > 20 * run.absorbed[-1, 0]


def test_correlation_of_a_crystal():
    """Without pores every wave keeps its velocity: the correlation is the mean of v_z^2, times exp(-t/lifetime)"""
    stack = PoreStack(ideal(), [2, 0], periodic=True)
    k, time = np.array([0.05, 0.11, 0.03]) / A, np.linspace(0, 3, 7)
    folds = 2 * np.pi / A * np.stack(np.meshgrid(np.arange(3) / 3, [0], np.arange(10) / 10, indexing='ij'), -1)
    waves = k + folds.reshape(-1, 3)
    omega = 1e-12 * UNIT * np.sqrt(np.sum(2 - 2 * np.cos(waves * A), axis=1))
    speed = 1e-24 * SPRING * A * np.sin(waves[:, 2] * A) / omega
    acf = current_correlation(stack, [k], [1.0], time, decay=lambda omega: 0.2 * omega)[:, 0]
    assert acf == pytest.approx(3 * np.exp(-0.2 * np.outer(time, omega)) @ speed ** 2, rel=1e-6)


def test_random_states_and_normal_modes():
    """Two ways to the same correlation of a crystal with pores"""
    stack = PoreStack(drilled(), [1, 0], periodic=True)
    k = np.array([[0.2, 0.7, 0.1], [0.5, 1.3, 0.2]]) / A
    time = 20 * STEP * np.arange(40)
    exact = current_correlation(stack, k, [0.4, 0.6], time)[:, 0]
    acf, error = thermal_correlation(stack, k, [0.4, 0.6], time, samples=200, step=STEP, rng=1)
    assert np.all(error < 0.05 * exact[0])
    assert np.sqrt(np.mean(((acf - exact) / error) ** 2)) < 1.8
    parts = current_correlation(stack, k, [0.4, 0.6], time, edges=np.linspace(0, 1.01 * FASTEST, 5))
    assert parts.sum(axis=1) == pytest.approx(exact)


def test_ray_correlation_of_walls():
    """Rows that send back the share r of every phonon multiply the mean velocity by 1 - 2 r"""
    r, speed = 0.7, 5.0
    table = RowTable(np.array([1.0, 1.0]), np.array([[speed, 0, 0], [-speed, 0, 0]]), np.array([2.0, 2.0]),
                     np.zeros(2, dtype=int), np.full(2, 2), np.array([1 - r, r, r, 1 - r]), 1.0)
    time = np.linspace(0, 5, 21)  # The rows are 80 angstrom apart, and phonons fly 50 in 1 ps
    acf, error = ray_correlation(table, [10.0, 90.0], 160.0, time, 100000, rng=1)
    met = 50 * time / 80
    exact = (1 - 2 * r) ** np.floor(met) * (1 - 2 * r * (met % 1))
    assert acf / (0.004 * 50 ** 2) == pytest.approx(exact, abs=0.015)
    assert error.max() < 0.01 * 0.004 * 50 ** 2
    uneven, _ = ray_correlation(table, [10.0, 50.0], 160.0, time, 100000, rng=1)
    assert uneven[3] / uneven[0] == pytest.approx(1 - 2 * r * 2 * 37.5 / 160, abs=0.015)  # Before anyone meets two rows
    damped, _ = ray_correlation(table, [10.0, 90.0], 160.0, time, 100000, decay=lambda omega: 0.3 * omega, rng=1)
    assert damped == pytest.approx(acf * np.exp(-0.3 * time))


def test_layers_that_do_not_fit_are_refused():
    interface = drilled()
    interface.points = interface.points[0], interface.points[1] + [0.5 * A, 0]
    with pytest.raises(ValueError, match='do not fit'):
        PoreStack(interface, [1, 2, 1])
