"""HCACF from a heat current, against processes with a known auto-correlation"""

import numpy as np
import pytest
from scipy.constants import k

from interfacephonons.green_kubo import correlate, heat_current_acf, read_current


def decaying_noise(num, columns, tau, rng):
    """Gaussian process with the auto-correlation exp(-lag/tau)"""
    keep = np.exp(-1/tau)
    noise = rng.normal(size=(num, columns))*np.sqrt(1 - keep**2)
    noise[0] /= np.sqrt(1 - keep**2)
    for i in range(1, num):
        noise[i] += keep*noise[i - 1]
    return noise


def test_correlate_is_the_mean_over_pairs():
    values = np.random.default_rng(1).normal(size=(50, 2))
    expected = [[np.mean(values[:50 - lag, i]*values[lag:, i]) for i in range(2)] for lag in range(50)]
    assert correlate(values, 50) == pytest.approx(np.array(expected))


def test_conductivity_of_a_decaying_current():
    """<J J> = s^2 exp(-t/tau) has the conductivity V s^2 tau/(k_B T^2), from Green-Kubo"""
    sampling, tau, volume, temperature, size = 2e-14, 1e-12, 1e-24, 300.0, 1e-20
    runs = [size*decaying_noise(40000, 3, tau/sampling, np.random.default_rng(seed)) for seed in range(4)]
    result = heat_current_acf(runs, sampling, volume, temperature, 8e-12, 5e-13, unit=1.0)
    start = size**2/(volume*k*temperature**2)

    # Averaged over a step h, exp(-t/tau) becomes exp(-t/tau) (2 tau/h sinh(h/(2 tau)))^2 for t >= h
    h = 0.5
    expected = start*np.exp(-result.time/tau)*(2/h*np.sinh(h/2))**2
    expected[0] = start*2/h**2*(h - 1 + np.exp(-h))
    assert result.num_segments == 40
    assert np.all(np.abs(result.acf - expected[:, None]) < 5*result.acf_se)
    kappa = start*tau*(1 - np.exp(-result.time/tau))
    assert np.all(np.abs(result.kappa - kappa[:, None])[1:] < 5*result.kappa_se[1:])
    assert result.kappa_se[-1].max() < 0.2*kappa[-1]


def test_fast_oscillation_is_averaged_out():
    """An oscillation with the period of the step changes the plain start of the auto-correlation but not the averaged one"""
    slow = decaying_noise(20000, 1, 100, np.random.default_rng(2))
    fast = 3*np.cos(2*np.pi*np.arange(20000)/25)[:, None]
    options = dict(sampling=1.0, volume=1/k, temperature=1.0, max_time=200, unit=1.0)
    plain, both = (heat_current_acf([values], step=25, **options).acf for values in (slow, slow + fast))
    assert both == pytest.approx(plain, abs=0.05)
    assert heat_current_acf([slow + fast], step=1, **options).acf[0, 0] > 4


def test_parts_of_a_run(tmp_path):
    rows = np.column_stack([np.arange(0, 100, 10), np.random.default_rng(3).normal(size=(10, 2))])
    for name, part in (("a", rows[:5]), ("b", rows[4:])):  # The step 40 is in both
        np.savetxt(tmp_path/name, part, header="Time-averaged data\nTimeStep x y")
    step, current = read_current([tmp_path/"a", tmp_path/"b"])
    assert step.tolist() == list(range(0, 100, 10))
    assert current == pytest.approx(rows[:, 1:])
    np.savetxt(tmp_path/"b", rows[6:])
    with pytest.raises(ValueError, match="after step 40"):
        read_current([tmp_path/"a", tmp_path/"b"])


def test_run_must_be_long_enough():
    with pytest.raises(ValueError, match="longer"):
        heat_current_acf([np.ones((100, 1))], 1.0, 1.0, 1.0, max_time=100, step=10)
