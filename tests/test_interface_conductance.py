"""Interfaces with any periodic cell, against closed forms for a simple cubic crystal and general conservation laws"""

import numpy as np
import pytest

from interfacephonons.interface_conductance import (
    BOLTZMANN,
    EV,
    HBAR,
    Interface,
    crystal_from_hessian,
    crystal_mode_energy,
    interface_resistance,
    landauer_conductance,
    normal_bands,
    normal_packet,
    plane_mesh,
    smooth_spectrum,
)

A = 3.0  # Lattice constant [angstrom]
SPRING = 1e26  # Force constant over a mass of 1 [1/s^2]


def cubic(cells, layers, masses):
    """Simple cubic crystal of cells x cells x layers atoms with equal springs along x, y and z to the 6 neighbors,
    periodic. masses holds one for each layer"""
    corner = np.stack(np.meshgrid(range(layers), range(cells), range(cells), indexing='ij'), -1).reshape(-1, 3)
    positions = A * corner[:, ::-1].astype(float)
    masses = np.repeat(masses, cells ** 2)
    size = np.array([cells, cells, layers])
    index = {tuple(c): i for i, c in enumerate(corner[:, ::-1])}
    matrix = np.zeros((len(corner),) * 2)
    for i, c in enumerate(corner[:, ::-1]):
        for step in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)]):
            j = index[tuple((c + step) % size)]
            matrix[i, i] += SPRING
            matrix[i, j] -= SPRING
    matrix /= np.sqrt(np.outer(masses, masses))
    return np.kron(matrix, np.eye(3)), positions, A * np.diag(size.astype(float))


def mass_step(cells, heavy=2.0, copies=None, change=None):
    """Interface between masses 1 and "heavy" with a supercell of cells x cells atoms"""
    copies = copies or max(1, 4 // cells)
    wide = cells * copies
    crystals = []
    for mass in (1.0, heavy):
        matrix, positions, box = cubic(4, 6, np.full(6, mass))
        crystals.append(crystal_from_hessian(matrix, positions, box, 1, 16, 2))
    matrix, positions, box = cubic(wide, 12, np.repeat([1.0, heavy], 6))
    # Sort the atoms by copy of the supercell and leave out the ends, where the masses meet again
    inside = np.flatnonzero((positions[:, 2] > 2.5 * A) & (positions[:, 2] < 8.5 * A))
    copy = (positions[inside, 0] // (cells * A)) * copies + positions[inside, 1] // (cells * A)
    order = inside[np.argsort(copy, kind='stable')]
    pick = (3 * order[:, None] + np.arange(3)).ravel()
    number = cells ** 2 * 6
    points = positions[order[:cells ** 2], :2]
    part = matrix[np.ix_(pick, pick)]
    masses = None
    if change:
        part[0, 0] *= change
        masses = np.repeat([1.0, heavy], number // 2)
    return Interface(*crystals, part, positions[order], box[:2, :2], cells * A * np.eye(2), number, points, points,
                     masses=masses)


def exact(omega, wave_vector, heavy=2.0):
    """Every in-plane wave vector turns the crystal into three chains, with the phases a and b from layer to layer"""
    side = 4 - 2 * np.cos(wave_vector * A).sum()
    cosines = [1 - (mass * omega ** 2 / SPRING - side) / 2 for mass in (1.0, heavy)]
    a, b = (np.arccos(np.clip(c, -1, 1)) for c in cosines)
    travels = [np.abs(c) < 1 for c in cosines]
    value = np.sin(a) * np.sin(b) / np.sin((a + b) / 2).clip(1e-9) ** 2
    return 3 * np.where(travels[0] & travels[1], value, 0), [3.0 * t for t in travels]


def folded(omega, wave_vector, cells):
    """The same for a supercell: the sum over the wave vectors that it folds onto each other"""
    shifts = [2 * np.pi / (cells * A) * np.array([i, j]) for i in range(cells) for j in range(cells)]
    parts = [exact(omega, wave_vector + shift) for shift in shifts]
    return sum(part[0] for part in parts), [sum(part[1][side] for part in parts) for side in (0, 1)]


@pytest.mark.parametrize('cells', [1, 2])
def test_total_transmission(cells):
    interface = mass_step(cells)
    omega = np.sqrt(SPRING) * np.linspace(0.21, 3.4, 12)
    wave_vector = np.array([0.23, 0.11]) / cells
    value, travels = folded(omega, wave_vector, cells)
    assert interface.transmission(wave_vector, omega) == pytest.approx(value, abs=2e-3)
    assert interface.transmission(wave_vector, omega, -1) == pytest.approx(value, abs=2e-3)
    for side in (0, 1):
        assert interface.modes(side, wave_vector, omega) == pytest.approx(travels[side], abs=2e-3)


@pytest.mark.parametrize('direction, mass', [(1, 1.0), (-1, 2.0)])
def test_single_modes_add_up_to_the_trace(direction, mass):
    """The Caroli formula is the sum over the incoming modes, here one along each of x, y and z"""
    interface = mass_step(1)
    phase = np.linspace(0.2, 1.2, 5)
    frequency = np.sqrt(SPRING / mass * (2 - 2 * np.cos(phase)))
    single = [interface.mode_transmission(frequency, np.tile(np.eye(3)[:, [axis]], 5), direction * phase, direction)
              for axis in range(3)]
    assert sum(single) == pytest.approx(interface.transmission(np.zeros(2), frequency, direction), abs=1e-4)


def test_perfect_crystal():
    """The transmission is the number of modes, and nothing is left of the resistance"""
    interface = mass_step(2, heavy=1.0)
    omega = np.sqrt(SPRING) * np.arange(0.025, 3.6, 0.05)
    transmission, modes = np.zeros((2, len(omega)))
    for point, weight in zip(*plane_mesh(interface.supercell, 2)):
        value, travels = folded(omega, point, 2)
        found = interface.transmission(point, omega)
        assert found == pytest.approx(travels[0], abs=1e-2)
        transmission += weight * found
        modes += weight * interface.modes(0, point, omega)
    conductance = [landauer_conductance(omega, x, interface.area, 300.0) for x in (transmission, modes)]
    assert abs(interface_resistance(conductance[0], conductance[1], conductance[1])) * conductance[0] < 1e-3


@pytest.mark.parametrize('direction', [1, -1])
def test_single_modes(direction):
    """One transverse mode at normal incidence, whose layers move with the phase of the closed form"""
    interface = mass_step(2)
    source, drain = (1.0, 2.0) if direction > 0 else (2.0, 1.0)
    phase = np.linspace(0.2, 2.4 if direction < 0 else 1.2, 7)
    frequency = np.sqrt(SPRING / source * (2 - 2 * np.cos(phase)))
    waves = np.zeros((12, len(phase)))
    waves[0::3] = 1.0  # All four atoms along x
    value = interface.mode_transmission(frequency, waves, direction * phase, direction)
    other = np.arccos(1 - drain * frequency ** 2 / SPRING / 2)
    assert value == pytest.approx(np.sin(phase) * np.sin(other) / np.sin((phase + other) / 2) ** 2, abs=1e-3)


@pytest.mark.parametrize('direction', [1, -1])
def test_single_modes_at_an_angle(direction):
    """The in-plane wave vector may lie outside of the zone of the supercell"""
    interface = mass_step(2)
    k = np.array([0.31, -0.17])
    source = 1.0 if direction > 0 else 2.0
    side = 4 - 2 * np.cos(k * A).sum()
    phase = np.linspace(0.2, 2.4, 7)
    frequency = np.sqrt(SPRING / source * (2 - 2 * np.cos(phase) + side))
    lateral = np.exp(1j * interface.points[0 if direction > 0 else 1] @ k)
    waves = np.zeros((12, len(phase)), dtype=complex)
    waves[1::3] = lateral[:, None]
    value = interface.mode_transmission(frequency, waves, direction * phase, direction, k)
    expected = exact(frequency, k)[0] / 3
    assert value == pytest.approx(expected, abs=1e-3)


def test_long_waves_pass():
    """A force constant that is a little off holds an atom in place, which the masses allow to correct"""
    phase = np.array([2e-3])
    frequency = np.sqrt(SPRING * (2 - 2 * np.cos(phase)))
    waves = np.zeros((48, 1))
    waves[0::3] = 1.0
    impedance = np.sqrt(2.0)
    limit = 4 * impedance / (1 + impedance) ** 2
    corrected = mass_step(4, change=1.05)
    assert corrected.mode_transmission(frequency, waves, phase, 1) == pytest.approx(limit, abs=1e-4)
    corrected._links[3][0, 0, 0] *= 1.05
    assert corrected.mode_transmission(frequency, waves, phase, 1) < 0.5 * limit


def test_misfit_supercell_is_refused():
    interface = mass_step(2)
    with pytest.raises(ValueError, match='does not fit'):
        points = A * np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        Interface(*interface.crystals, np.eye(72), np.zeros((24, 3)), 7 * np.eye(2), 7 * np.eye(2), 24, points, points)


def test_mode_energy_and_packet():
    """The modes hold all of the energy, whatever moves, and a packet goes one way with the group velocity"""
    layers, cells, mass = 64, 2, 1.7
    matrix, positions, box = cubic(cells, layers, np.full(layers, mass))
    small, xyz, small_box = cubic(4, 6, np.full(6, mass))
    crystal = crystal_from_hessian(small, xyz, small_box, 1, 16, 2)
    points = positions[:, :2].reshape(layers, 4, 2)
    folds = np.pi / A * np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    rng = np.random.default_rng(3)
    u, v = rng.normal(size=(2, len(positions), 3))
    w = np.sqrt(mass) * u.ravel()
    energy = EV / 2 * (mass * np.sum(v ** 2) + 1e-24 * w @ matrix @ w)
    _, _, found = crystal_mode_energy(u, v, np.array([mass]), crystal, points, folds, A, padding=1)
    assert found.sum() == pytest.approx(energy)

    q = np.linspace(0, np.pi / A, 201)
    frequency = np.sqrt(SPRING / mass * (2 - 2 * np.cos(q * A)))
    polarization = np.zeros((2, 3, len(q)))
    polarization[0, 1] = 1
    for direction in (1, -1):
        u, v = normal_packet(frequency, polarization, q, positions[:, 2], np.zeros(len(positions), dtype=int),
                             np.full(len(positions), mass), 0.4, 0.05, 96.0, direction, 1e-3)
        omega, speed, found = crystal_mode_energy(u, v, np.array([mass]), crystal, points, folds, A)
        assert np.abs(u).max() == pytest.approx(1e-3)
        assert found[direction * speed > 0].sum() > 0.9999 * found.sum()
        inside = smooth_spectrum(np.array([np.interp(0.4, q, frequency)]), omega, found, 0.1 * np.sqrt(SPRING))
        assert inside > 10 * smooth_spectrum(np.array([np.interp(0.8, q, frequency)]), omega, found,
                                             0.1 * np.sqrt(SPRING))


def test_normal_bands():
    """A simple cubic crystal seen as rock salt with equal atoms, which has two lattice planes less"""
    matrix, positions, box = cubic(4, 8, np.ones(8))
    sublattice = np.round(positions.sum(axis=1) / A).astype(int) % 2
    frequency, polarization, q = normal_bands(matrix, positions, box, sublattice, 2 * 16, A, 21)
    chain = np.sqrt(SPRING * (2 - 2 * np.cos(q * A)))
    assert frequency[:3] == pytest.approx(np.tile(chain, (3, 1)), rel=1e-6, abs=1e-3 * chain.max())
    assert np.abs(polarization[0, :, 0]) == pytest.approx(np.full((2, 21), np.sqrt(0.5)), abs=1e-6)
    assert polarization[2, 0] == pytest.approx(polarization[2, 1], abs=1e-6)  # The phase is all in exp(i q z)


def test_landauer_limits():
    omega = np.linspace(1e9, 2e14, 200001)
    one = np.ones(len(omega))
    quantum = landauer_conductance(omega, one, 100.0, np.array([5.0, 10.0]))
    assert quantum * 1e-18 == pytest.approx(np.pi * BOLTZMANN ** 2 * np.array([5, 10]) / (6 * HBAR), rel=1e-2)
    top = landauer_conductance(omega, one, 100.0, 3e4)
    assert top == pytest.approx(landauer_conductance(omega, one, 100.0, 3e4, classical=True), rel=1e-3)
    assert top == pytest.approx(BOLTZMANN * omega[-1] / (2 * np.pi) / 1e-18, rel=1e-3)


def test_plane_mesh():
    """The mesh integrates a function with the symmetry of time reversal as the full mesh does"""
    supercell = np.array([[4.0, 0], [2.0, 3.5]])
    points, weights = plane_mesh(supercell, 5)
    assert len(points) == 13 and weights.sum() == pytest.approx(1)
    assert weights @ np.cos(points @ supercell[0]) == pytest.approx(0, abs=1e-12)
