import numpy as np
import pytest
from conftest import DATAFILES, W2_L, W2_T, A, omega

from util import dynam

CELL = dict(num_atoms_unit_cell=1, central_unit_cell=14, lattice_parameter=A, num_qpoints=41)


def test_dispersion_of_simple_cubic_crystal(cubic_files):
    eig_vector, frequency, points = dynam.dynamical_matrix(*cubic_files, num_atoms=27, skip_lines=0, **CELL)
    k = points[2]
    expected = np.column_stack([omega(W2_T, k), omega(W2_T, k), omega(W2_L, k)])
    assert frequency == pytest.approx(expected, abs=1e-6 * expected.max())
    vectors = eig_vector.reshape(-1, 3, 3)
    assert np.abs(vectors[1:-1, 2, 2]) == pytest.approx(1)  # The top branch is polarized along k


def test_wavepacket_at_time_zero_is_the_gaussian_sum(cubic_files):
    hessian, positions = cubic_files
    # A weak spring along z, 1e-9 of the bonds, keeps the longitudinal mode apart at k = 0 and at the last k. Without
    # it the three branches are degenerate there and dynam.wavepacket divides 0 by 0.
    matrix = np.loadtxt(hessian)
    matrix[np.arange(2, 81, 3), np.arange(2, 81, 3)] -= 1e-9 * W2_L
    np.savetxt(hessian, matrix)
    packet = dynam.wavepacket(hessian, [positions, positions], [27, 27], amplitude=1e-3, sigma=0.05, frq_mode=2,
                              idx_ko=12, replication=[3, 3, 3], origin_unit_cell=1, skip_lines=[0, 0], **CELL)
    single = dynam.single_wave(hessian, [positions, positions], [27, 27], amplitude=1e-3, sigma=0.05, frq_mode=2,
                               idx_ko=12, replication=[3, 3, 3], origin_unit_cell=1, skip_lines=[0, 0], **CELL)
    k = np.linspace(0, 2 * np.pi / A, 41)
    weights = 1e-3 / (np.sqrt(2 * np.pi) * 0.05) * np.exp(-(k - k[12]) ** 2 / (2 * 0.05 ** 2))
    z = packet['lattice_points'][:, 2]
    expected = (weights * np.exp(-1j * np.outer(z, k))).sum(axis=1)
    # The sign of an eigenvector is arbitrary, and dynam leaves it in the result
    sign = np.sign((packet['wavepacket'][2] / expected).real[0])
    assert packet['wavepacket'][2] == pytest.approx(sign * expected)
    assert np.abs(packet['wavepacket'][:2]).max() < 1e-10 * weights.max()
    assert single['wave'][2] == pytest.approx(sign * weights[12] * np.cos(k[12] * z))


def test_dynamical_matrix_of_the_example_data():
    """Structure of the bands only: the frequencies of this file are too low for Si, see the project notes"""
    _, frequency, _ = dynam.dynamical_matrix(DATAFILES / 'Si-hessian-mass-weighted-hessian.d',
                                             DATAFILES / 'data.Si-unwrapped', num_atoms=54, num_atoms_unit_cell=2,
                                             central_unit_cell=14, lattice_parameter=5.432, skip_lines=9,
                                             num_qpoints=11)
    top = frequency.max()
    assert np.all(frequency[0, :3] < 2e-3 * top)  # Three acoustic modes at k = 0
    assert np.all(frequency[0, 3:] > 0.99 * top)  # Degenerate optical modes at k = 0
    assert frequency[:, 0] == pytest.approx(frequency[:, 1], abs=1e-3 * top)  # Degenerate transverse branches
