import numpy as np
import pytest
from conftest import DATAFILES

from util.mismatch_models import acoustic_mismatch, diffuse_mismatch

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
