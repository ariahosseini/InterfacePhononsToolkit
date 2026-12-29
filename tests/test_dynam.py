import numpy as np
import pytest
from conftest import DATAFILES, W2_L, W2_T, A, omega, simple_cubic

from util import dynam

CELL = dict(num_atoms_unit_cell=1, central_unit_cell=14, lattice_parameter=A, num_qpoints=41)


def test_dispersion_of_simple_cubic_crystal(cubic_files):
    eig_vector, frequency, points = dynam.dynamical_matrix(*cubic_files, num_atoms=27, skip_lines=0, **CELL)
    k = points[2]
    expected = np.column_stack([omega(W2_T, k), omega(W2_T, k), omega(W2_L, k)])
    assert frequency == pytest.approx(expected, abs=1e-6 * expected.max())
    vectors = eig_vector.reshape(-1, 3, 3)
    assert np.abs(vectors[1:-1, 2, 2]) == pytest.approx(1)  # The top branch is polarized along k


def cubic_wave(function, files, **settings):
    hessian, positions = files
    return function(hessian, [positions, positions], [27, 27], amplitude=1e-3, sigma=0.05, replication=[3, 3, 3],
                    skip_lines=[0, 0], **(CELL | dict(idx_ko=12) | settings))


@pytest.mark.parametrize('mode, w2', [(0, W2_T), (1, W2_T), (2, W2_L)])
@pytest.mark.parametrize('time', [0, 2.5e-13])
def test_wavepacket_of_simple_cubic_crystal(cubic_files, mode, w2, time):
    """The noise-free hessian has degenerate modes at both ends of the path"""
    packet = cubic_wave(dynam.wavepacket, cubic_files, frq_mode=mode, time=time)
    single = cubic_wave(dynam.single_wave, cubic_files, frq_mode=mode, time=time)
    k = np.linspace(0, 2 * np.pi / A, 41)
    weights = 1e-3 / (np.sqrt(2 * np.pi) * 0.05) * np.exp(-(k - k[12]) ** 2 / (2 * 0.05 ** 2))
    phase = np.outer(packet['lattice_points'][:, 2], k) - omega(w2, k) * time  # Travels towards +z
    waves = weights * np.cos(phase)
    rates = weights * omega(w2, k) * np.sin(phase) * 1e-12  # angstrom/ps
    size, speed = weights.max(), np.abs(rates).max()
    assert packet['wavepacket'][mode] == pytest.approx(waves.sum(axis=1), abs=1e-6 * size)
    assert packet['velocity'][mode] == pytest.approx(rates.sum(axis=1), abs=1e-6 * speed)
    assert single['wave'][mode] == pytest.approx(waves[:, 12], abs=1e-6 * size)
    assert single['velocity'][mode] == pytest.approx(rates[:, 12], abs=1e-6 * speed)
    others = np.arange(3) != mode
    assert np.abs(packet['wavepacket'][others]).max() < 1e-6 * size
    assert np.abs(packet['velocity'][others]).max() < 1e-6 * speed


def test_sum_over_wave_vectors_of_the_box(cubic_files):
    box_length = 130.0  # Not a multiple of the lattice parameter
    packet = cubic_wave(dynam.wavepacket, cubic_files, frq_mode=2, box_length=box_length)
    q = packet['qpoints'][2]
    assert q * box_length / (2 * np.pi) == pytest.approx(np.arange(44))  # q <= 2 pi / A
    assert np.argmax(packet['gaussian_dist']) == 12


@pytest.mark.parametrize('settings', [dict(frq_mode=3), dict(frq_mode=2, origin_unit_cell=0),
                                      dict(frq_mode=2, replication=[3, 3, 2])])
def test_wrong_input_is_refused(cubic_files, settings):
    hessian, positions = cubic_files
    arguments = dict(amplitude=1e-3, sigma=0.05, idx_ko=12, replication=[3, 3, 3], skip_lines=[0, 0]) | CELL | settings
    with pytest.raises(ValueError):
        dynam.wavepacket(hessian, [positions, positions], [27, 27], **arguments)


def test_acoustic_modes_of_a_folded_cell(tmp_path):
    """In a 2 x 2 x 2 cell, the acoustic branches carry on past the zone boundary of that cell at pi / (2 A)"""
    hessian, pos = simple_cubic(3, basis=2)
    np.savetxt(tmp_path / 'hessian.d', hessian)
    np.savetxt(tmp_path / 'positions', pos)
    frequency, vectors, points = dynam.acoustic_phonon(
        tmp_path / 'hessian.d', tmp_path / 'positions', num_atoms=216, num_atoms_unit_cell=8, central_unit_cell=14,
        lattice_parameter=A, skip_lines=0, num_qpoints=20)
    expected = np.array([omega(w2, points[2]) for w2 in (W2_T, W2_T, W2_L)])
    assert frequency == pytest.approx(expected, abs=1e-6 * expected.max())
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1)


HESSIAN, POSITIONS = DATAFILES / 'Si-hessian-mass-weighted-hessian.d', DATAFILES / 'data.Si-unwrapped'
SILICON = dict(num_atoms_unit_cell=2, central_unit_cell=14, lattice_parameter=5.432)


def test_sound_speeds_of_the_silicon_hessian():
    """v = sqrt(C / rho) along [001], with C11 and C44 of this potential from Tersoff, Phys. Rev. B 39, 5566 (1989)"""
    frequency, _, points = dynam.acoustic_phonon(HESSIAN, POSITIONS, 54, num_qpoints=1000, skip_lines=9, **SILICON)
    speed = frequency[:, 5] / points[2, 5] * 1e-10  # [m/s]
    density = 8 * 28.08 * 1.66053907e-27 / 5.432e-10 ** 3  # [kg/m^3]
    assert speed == pytest.approx(np.sqrt(np.array([69e9, 69e9, 143e9]) / density), rel=0.01)


@pytest.mark.parametrize('mode', [0, 1, 2])
def test_wave_in_silicon_obeys_the_equation_of_motion(mode):
    """H u = -omega^2 u in the 3 x 3 x 3 crystal, for a q = 4 pi / (3 a) that fits in it"""
    wave = dynam.single_wave(HESSIAN, [POSITIONS, POSITIONS], [54, 54], frq_mode=mode, idx_ko=2, amplitude=1,
                             sigma=0.005, replication=[3, 3, 3], num_qpoints=4, **SILICON)
    for u in (wave['wave'].T.ravel(), wave['velocity'].T.ravel()):
        expected = -wave['frequency'][mode, 2] ** 2 * u
        assert np.linalg.norm(np.loadtxt(HESSIAN) @ u - expected) < 1e-4 * np.linalg.norm(expected)


def test_acoustic_modes_of_silicon_are_separate_and_continuous():
    _, vectors, points = dynam.acoustic_phonon(HESSIAN, POSITIONS, 54, num_qpoints=401, skip_lines=9, **SILICON)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1)
    assert np.einsum('icq,jcq->ijq', vectors.conj(), vectors)[0, 1] == pytest.approx(0, abs=1e-5)
    # Net motion of the cell, seen from the plane wave: along x, y and z, real and positive at every q
    phase = np.exp(-1j * np.array([0, 1.358])[:, np.newaxis] * points[2])
    net = np.einsum('mjxq,jq->mxq', vectors.reshape(3, 2, 3, -1), phase)
    for mode in range(3):
        assert net[mode, mode].real.min() > 0.9
        assert np.abs(net[mode, mode].imag).max() < 1e-5
        assert np.abs(np.delete(net[mode], mode, axis=0)).max() < 1e-4


def test_dynamical_matrix_of_the_example_data():
    _, frequency, _ = dynam.dynamical_matrix(HESSIAN, POSITIONS, num_atoms=54, num_atoms_unit_cell=2,
                                             central_unit_cell=14, lattice_parameter=5.432, skip_lines=9,
                                             num_qpoints=11)
    top = frequency.max()
    assert np.all(frequency[0, :3] < 2e-3 * top)  # Three acoustic modes at k = 0
    assert np.all(frequency[0, 3:] > 0.99 * top)  # Degenerate optical modes at k = 0
    assert frequency[:, 0] == pytest.approx(frequency[:, 1], abs=1e-3 * top)  # Degenerate transverse branches


@pytest.mark.parametrize('nq', [500, 2000])
def test_density_of_states_integrates_to_the_number_of_modes(tmp_path, nq):
    # The end frequencies carry half a Gaussian each, so two oscillators at the ends count as one mode
    frequency = np.concatenate([[0], np.linspace(40e12, 60e12, 20), [100e12]])  # [rad/s]
    np.savetxt(tmp_path / 'hessian.d', np.diag(-frequency ** 2))
    _, _, density_state, omg = dynam.vibrational_density_state(tmp_path / 'hessian.d', eps_o=3e12, nq=nq)
    assert np.sum((density_state[0, 1:] + density_state[0, :-1]) / 2 * np.diff(omg[0])) == pytest.approx(21)


def test_brillouin_zone_modes_of_a_rotated_simple_cubic_crystal(tmp_path):
    # Closed form: branch a has omega^2 = 4 sum_b w2_ab sin^2(k_b A / 2). The rotation takes away the luck that the
    # eigenvectors of crossing branches are the Cartesian axes
    rotation = np.linalg.qr(np.array([[1.0, 2.0, 0.5], [-1.0, 0.3, 2.0], [0.7, -1.0, 1.0]]))[0]
    hessian, positions = simple_cubic(3)
    turn = np.kron(np.eye(27), rotation)
    np.savetxt(tmp_path / 'hessian.d', turn @ hessian @ turn.T)
    positions[:, 2:] = positions[:, 2:] @ rotation.T
    np.savetxt(tmp_path / 'positions', positions)
    mesh = 6
    frequency, velocity, volume = dynam.brillouin_zone_modes(
        tmp_path / 'hessian.d', tmp_path / 'positions', 27, 1, 14, A * rotation.T, mesh, normal=rotation[:, 2],
        skip_lines=0)

    k = 2 * np.pi / A * (np.arange(mesh) + 0.5) / mesh
    k = np.stack(np.meshgrid(k, k, k, indexing='ij'), axis=-1).reshape(-1, 3)
    w2 = np.where(np.eye(3) == 1, W2_L, W2_T)
    expected = np.sqrt(4 * np.sin(k * A / 2) ** 2 @ w2)
    along_normal = w2[2] * np.sin(k[:, 2:] * A) * A / expected * 1e-10  # d omega / d k_z [m/s]
    assert np.sort(frequency) == pytest.approx(np.sort(expected), rel=1e-5)
    assert np.sort(velocity @ rotation[:, 2]) == pytest.approx(np.sort(along_normal), abs=0.1)
    assert volume == pytest.approx(27e-30)


def test_brillouin_zone_modes_rejects_wrong_lattice_vectors(cubic_files):
    with pytest.raises(ValueError, match='lattice'):
        dynam.brillouin_zone_modes(*cubic_files, 27, 1, 14, 1.1 * A * np.eye(3), skip_lines=0)
