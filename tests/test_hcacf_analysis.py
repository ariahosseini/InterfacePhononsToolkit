import numpy as np
import pytest

from interfacephonons.hcacf_analysis import find_dip, fit_dip_power_law, scattering_strength


def test_find_dip():
    time = np.linspace(0, 5, 1001)
    acf = np.cos(np.pi*time)*np.exp(-time)
    # Minimum where tan(pi t) = -1/pi
    exact = 1 - np.arctan(1/np.pi)/np.pi
    t, depth = find_dip(time, acf, np.full(1001, 0.01))
    assert t == pytest.approx(exact, abs=0.005)
    assert depth == pytest.approx(np.cos(np.pi*exact)*np.exp(-exact), abs=1e-4)
    assert np.all(np.isnan(find_dip(time, acf, np.full(1001, 0.1))))


def test_scattering_strength_inverts_matthiessen():
    c, error = scattering_strength(1/(1 + 0.7*2.5), 2.5, 0.01)
    assert c == pytest.approx(0.7)
    assert error == pytest.approx(0.01*(1 + 0.7*2.5)**2/2.5)


def test_power_law_fit_recovers_its_parameters():
    rng = np.random.default_rng(0)
    tau, a = rng.uniform(1, 3, 80), rng.uniform(0.005, 0.2, 80)
    p, error, rms = fit_dip_power_law(tau, a, 0.1 + 0.9*tau**0.63*a**0.22 + rng.normal(0, 1e-3, 80))
    assert np.all(np.abs(p - [0.1, 0.9, 0.63, 0.22]) < 4*error)
    assert rms == pytest.approx(1e-3, rel=0.3)
