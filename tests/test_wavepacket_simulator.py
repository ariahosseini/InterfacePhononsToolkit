import numpy as np
import pytest
from conftest import DATAFILES, W2_L, W2_T, A, omega, simple_cubic

from util import dynam
from util.wavepacket_simulator import wavepacket_simulator_lg, wavepacket_simulator_tr

RAD_TO_THZ = 1 / (2 * np.pi * 1e12)
SIMULATORS = [(wavepacket_simulator_lg, 21), (wavepacket_simulator_tr, 1)]  # With a valid nshift for 21 K-points


@pytest.mark.parametrize('simulator, nshift', SIMULATORS)
def test_dispersion_of_one_atom_cell(simulator, nshift):
    freq, _, _ = simulator(21, A, 3, *simple_cubic(3), [2], [1e-3], nshift, num_atoms_unit_cell=1)
    k = np.linspace(0, np.pi / A, 21)
    expected = np.column_stack([omega(W2_T, k), omega(W2_T, k), omega(W2_L, k)]) * RAD_TO_THZ
    assert freq == pytest.approx(expected, abs=1e-6 * expected.max())


@pytest.mark.parametrize('simulator, nshift', SIMULATORS)
def test_dispersion_of_eight_atom_cell_is_folded(simulator, nshift):
    freq, _, _ = simulator(21, 2 * A, 3, *simple_cubic(3, basis=2), [2], [1e-3], nshift)
    k = np.linspace(0, np.pi / (2 * A), 21)
    # The 2 x 2 x 2 cell folds the wave vectors that differ by pi/A along each axis onto the same k
    exact = []
    for x in (0, np.pi / A):
        for y in (0, np.pi / A):
            for z in (k, k + np.pi / A):
                sines = [omega(1, x) ** 2, omega(1, y) ** 2, omega(1, z) ** 2]
                exact += [np.sqrt(sum((W2_L if i == j else W2_T) * sines[j] for j in range(3))) + 0 * k
                          for i in range(3)]
    exact = np.sort(np.array(exact).T, axis=1) * RAD_TO_THZ
    assert freq == pytest.approx(exact, abs=1e-6 * exact.max())


def test_displacements_of_one_atom_cell():
    hessian, pos = simple_cubic(3)
    _, wave = simple_cubic(4)  # A larger box than the hessian's, in shuffled order
    shuffled = np.random.default_rng(0).permutation(wave)
    k = np.linspace(0, np.pi / A, 21)
    peaks = np.array([1e-3, 2e-3]) / (np.sqrt(2 * np.pi) * 0.005)
    expected = np.array([p * np.cos(k[i] * wave[:, 4]) for p, i in zip(peaks, (10, 15))])

    for (simulator, nshift), axis in zip(SIMULATORS, (2, 0)):
        _, _, u = simulator(21, A, 3, hessian, pos, [2, 3], [1e-3, 2e-3], nshift, num_atoms_unit_cell=1,
                            pos_wave=shuffled)
        assert u.shape == (2, 64, 3)
        assert u[:, :, axis] == pytest.approx(expected)
        assert np.abs(np.delete(u, axis, axis=2)).max() < 1e-9 * peaks.max()


@pytest.fixture(scope='module')
def example_data():
    return (np.loadtxt(DATAFILES / 'Si-hessian-mass-weighted-hessian.d'),
            np.loadtxt(DATAFILES / 'data.Si-unwrapped', skiprows=9))


def test_longitudinal_wave_agrees_with_dynam(example_data):
    hessian, pos = example_data
    # lc is half the lattice constant so that the K-points run to 2 pi / 5.432, as in util.dynam
    freq, _, u = wavepacket_simulator_lg(41, 5.432 / 2, 3, hessian, pos, [2], [5e-4], 41, num_atoms_unit_cell=2)
    single = dynam.single_wave(DATAFILES / 'Si-hessian-mass-weighted-hessian.d',
                               [DATAFILES / 'data.Si-unwrapped'] * 2, [54, 54], num_atoms_unit_cell=2,
                               central_unit_cell=14, lattice_parameter=5.432, frq_mode=2, idx_ko=10, amplitude=5e-4,
                               sigma=0.005, replication=[3, 3, 3], origin_unit_cell=1, num_qpoints=41)
    assert freq[1:, 2] == pytest.approx(single['frequency'][2, 1:] * RAD_TO_THZ, rel=1e-6)
    # Equal up to the overall sign of the eigenvector
    sign = np.sign(u[0, 0, 2] * single['wave'][2, 0])
    assert u[0].T == pytest.approx(sign * single['wave'], abs=1e-6 * np.abs(u).max())


def test_transverse_polarization_is_a_normalized_eigenvector(example_data):
    hessian, pos = example_data
    freq, vectors, _ = wavepacket_simulator_tr(41, 5.432 / 2, 3, hessian, pos, [2], [5e-4], 1, num_atoms_unit_cell=2)
    assert np.linalg.norm(vectors, axis=0) == pytest.approx(1)
    assert np.abs(vectors[1::3].sum(axis=0)).max() < 1e-12
    assert freq[1:, 0] == pytest.approx(freq[1:, 1], rel=1e-3)
