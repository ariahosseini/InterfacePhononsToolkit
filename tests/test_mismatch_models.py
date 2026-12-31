import numpy as np
import pytest
from conftest import DATAFILES, fcc
from scipy.constants import Boltzmann, hbar

from interfacephonons.dynam import brillouin_zone_modes
from interfacephonons.mismatch_models import acoustic_mismatch, diffuse_mismatch, full_band_diffuse_mismatch

SPEED = np.array([5400.0, 8433.0])  # [m/s]
DENSITY = np.array([5323.0, 2329.0])  # [kg/m^3]


def test_acoustic_mismatch_at_normal_incidence():
    z = SPEED * DENSITY
    expected = 4 * z[0] * z[1] / (z[0] + z[1]) ** 2
    for order in (slice(None), slice(None, None, -1)):
        output = acoustic_mismatch(SPEED[order], DENSITY[order])
        assert output['transmission_coeff'][-1] == pytest.approx(expected)
        assert 0 < output['angle_independent_transmission_coeff'] < 1


def test_acoustic_mismatch_critical_angle():
    mu = acoustic_mismatch(SPEED, DENSITY)['mu_critical']
    assert np.sqrt(1 - mu ** 2) == pytest.approx(SPEED[0] / SPEED[1])  # Snell's law


@pytest.mark.parametrize('speed, density', [
    (SPEED, DENSITY),
    ([3000.0, 9000.0], [2000.0, 2000.0]),
    ([3000.0, 9000.0], [6000.0, 2000.0]),  # same impedance
])
def test_acoustic_mismatch_detailed_balance(speed, density):
    speed, density = np.array(speed), np.array(density)
    forward = acoustic_mismatch(speed, density)['angle_independent_transmission_coeff']
    backward = acoustic_mismatch(speed[::-1], density[::-1])['angle_independent_transmission_coeff']
    assert forward / speed[0] ** 2 == pytest.approx(backward / speed[1] ** 2, rel=1e-5)


def test_acoustic_mismatch_of_identical_materials():
    output = acoustic_mismatch(SPEED[[0, 0]], DENSITY[[0, 0]])
    assert output['mu_critical'] == 0
    assert output['transmission_coeff'] == pytest.approx(1, abs=1e-12)
    assert output['angle_independent_transmission_coeff'] == pytest.approx(1, abs=1e-8)
    assert output['suppression'] == pytest.approx(1, abs=1e-8)


def test_acoustic_mismatch_of_equal_speeds_does_not_depend_on_angle():
    output = acoustic_mismatch(SPEED[[0, 0]], np.array([1000.0, 3000.0]))
    assert output['transmission_coeff'] == pytest.approx(0.75)  # 4 * 1 * 3 / (1 + 3)^2
    assert output['angle_independent_transmission_coeff'] == pytest.approx(0.75)
    assert output['suppression'] == pytest.approx(1)


def test_acoustic_mismatch_suppression_is_finite_in_both_directions():
    for order in (slice(None), slice(None, None, -1)):
        output = acoustic_mismatch(SPEED[order], DENSITY[order])
        assert 0 < output['suppression'] < 1


SI_HESSIAN = DATAFILES / 'Si-hessian-mass-weighted-hessian.d'
WIDTH = [3e12, 3e12]  # [rad/s]


def write_hessian(path, copies=1):
    """Independent oscillators, 0 to 90e12 rad/s, each repeated `copies` times"""
    frequency = np.repeat(np.linspace(0, 90e12, 90), copies)
    np.savetxt(path, np.diag(-frequency ** 2))
    return path


def transmission(*args):
    return np.array(diffuse_mismatch(*args)).T[1]


@pytest.mark.parametrize('grids', [[500, 500], [10000, 5000], [5000, 10000]])
def test_diffuse_mismatch_of_identical_materials(grids):
    with pytest.warns(UserWarning, match='too small'):  # 54 atoms
        pairs = diffuse_mismatch([SI_HESSIAN, SI_HESSIAN], np.array([6000.0, 6000.0]), WIDTH, grids, 50, [1.0, 1.0])
    omg, trs = np.array(pairs).T
    assert omg[0] == 0 and np.all(np.diff(omg) > 0)
    assert trs == pytest.approx(0.5, abs=1e-4)


def test_diffuse_mismatch_of_identical_materials_in_boxes_of_different_size(tmp_path):
    hessians = [write_hessian(tmp_path / 'small.d'), write_hessian(tmp_path / 'large.d', copies=3)]
    trs = transmission(hessians, np.array([6000.0, 6000.0]), WIDTH, [1000, 1000], 50, [1.0, 3.0])
    assert trs == pytest.approx(0.5)


def test_diffuse_mismatch_detailed_balance(tmp_path):
    # Same spectrum in both, so v * D is proportional to v * copies / volume at every frequency
    hessians = [write_hessian(tmp_path / 'i.d'), write_hessian(tmp_path / 'j.d', copies=2)]
    speed, volume = np.array([8000.0, 5000.0]), [1.0, 4.0]
    flux_i, flux_j = 8000.0 * 1 / 1.0, 5000.0 * 2 / 4.0
    trs_ij = transmission(hessians, speed, WIDTH, [2000, 1000], 50, volume)
    trs_ji = transmission(hessians[::-1], speed[::-1], WIDTH, [1000, 2000], 50, volume[::-1])
    assert flux_i * trs_ij == pytest.approx(flux_j * trs_ji, rel=1e-3)
    assert trs_ij == pytest.approx(flux_j / (flux_i + flux_j), rel=1e-3)
    assert trs_ij + trs_ji == pytest.approx(1)


def test_diffuse_mismatch_does_not_warn_about_a_dense_spectrum(tmp_path, recwarn):
    hessian = write_hessian(tmp_path / 'dense.d')
    transmission([hessian, hessian], np.array([6000.0, 6000.0]), WIDTH, [1000, 1000], 50, [1.0, 1.0])
    assert not recwarn


def fcc_modes(tmp_path, mass, mesh):
    """Atoms of a mass [u] with central springs of 42.2 N/m between neighbours, a = 5.54 angstrom"""
    hessian, positions, cell = fcc(mass, 42.2, 5.54)
    np.savetxt(tmp_path / 'hessian.d', hessian)
    np.savetxt(tmp_path / 'positions', positions)
    return brillouin_zone_modes(tmp_path / 'hessian.d', tmp_path / 'positions', 27, 1, 14, cell, mesh, skip_lines=0)


def example_modes(name, lattice_parameter, mesh=16):
    cell = lattice_parameter / 2 * np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    hessian = next(DATAFILES.glob(f'{name}-hessian-mass-weighted-hessian.d*'))
    return brillouin_zone_modes(hessian, DATAFILES / f'data.{name}-unwrapped', 54, 2, 14, cell, mesh, skip_lines=9)


def conductance(output, temperature):
    """Landauer conductance [W/(m^2 K)] from the emitted flux"""
    omg = output['omg'][1:]
    x = hbar * omg / (Boltzmann * temperature)
    capacity = Boltzmann * x ** 2 * np.exp(x) / np.expm1(x) ** 2
    return np.sum(capacity * (output['flux_i'] * output['transmission_coeff'])[1:]) * omg[0]


def test_full_band_diffuse_mismatch_reproduces_a_published_conductance(tmp_path):
    # Kakodkar & Feser, arXiv:1607.08572: 163 MW/(m^2 K) for this fcc model of Si and Ge, one atom per cell with the
    # mass of two. They do not give the temperature; 300 K is assumed. At 200 K the model gives 159, at 500 K 171
    modes = [fcc_modes(tmp_path, mass, mesh=24) for mass in (56.2, 145.2)]
    output = full_band_diffuse_mismatch(*zip(*modes), eps_o=5e11)
    assert conductance(output, 300) == pytest.approx(163e6, rel=0.04)


def test_full_band_diffuse_mismatch_low_frequency_limit(tmp_path):
    # Crystals that differ in mass only: v^2 goes as 1/m, and so t_ij = v_j^-2 / (v_i^-2 + v_j^-2) = m_j / (m_i + m_j)
    modes = [fcc_modes(tmp_path, mass, mesh=40) for mass in (56.2, 145.2)]
    output = full_band_diffuse_mismatch(*zip(*modes), eps_o=2e12)
    low = (output['omg'] > 2e12) & (output['omg'] < 6e12)
    assert output['transmission_coeff'][low] == pytest.approx(145.2 / (56.2 + 145.2), rel=0.02)


def test_full_band_diffuse_mismatch_of_silicon_and_germanium():
    si, ge = example_modes('Si', 5.432), example_modes('Ge', 5.6567)
    forward, backward = full_band_diffuse_mismatch(*zip(si, ge)), full_band_diffuse_mismatch(*zip(ge, si))
    # Detailed balance, mode for mode and for the heat
    assert forward['flux_i'] * forward['transmission_coeff'] == pytest.approx(
        backward['flux_i'] * backward['transmission_coeff'])
    assert conductance(forward, 300) == pytest.approx(conductance(backward, 300))
    # The mesh is fine enough
    fine = full_band_diffuse_mismatch(*zip(example_modes('Si', 5.432, 24), example_modes('Ge', 5.6567, 24)))
    assert conductance(forward, 300) == pytest.approx(conductance(fine, 300), rel=2e-3)


def test_full_band_diffuse_mismatch_of_identical_materials():
    # Different meshes, so the two sides are not the same numbers
    output = full_band_diffuse_mismatch(*zip(example_modes('Si', 5.432, 16), example_modes('Si', 5.432, 20)))
    inside = output['omg'] > 3e12
    assert output['transmission_coeff'][inside] == pytest.approx(0.5, abs=0.02)


def test_full_band_diffuse_mismatch_rejects_speeds_in_place_of_velocities():
    with pytest.raises(ValueError, match='shape'):
        full_band_diffuse_mismatch([np.ones((5, 3))] * 2, [np.ones((5, 3))] * 2, [1.0, 1.0])
