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


def test_diffuse_mismatch_of_identical_materials():
    hessian = DATAFILES / 'Si-hessian-mass-weighted-hessian.d'
    pairs = diffuse_mismatch([hessian, hessian], np.array([6000.0, 6000.0]), [3e12, 3e12], [500, 500], 50)
    omg, transmission = np.array(pairs).T
    assert omg[0] == 0 and np.all(np.diff(omg) > 0)
    assert transmission == pytest.approx(0.5)
