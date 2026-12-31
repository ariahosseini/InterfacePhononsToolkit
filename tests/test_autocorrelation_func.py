import warnings

import numpy as np
import pytest

from interfacephonons.autocorrelation_func import acf, acf_fft, acf_numpy


def test_constant_flux_decays_linearly():
    n = 50
    time = np.linspace(0, 7, n)
    flux = np.array([[2.0], [-1.0], [0.5]]) * np.ones(n)
    expected = flux[:, :1] ** 2 * (n - np.arange(n)) * 7 / n
    assert acf(time, flux) == pytest.approx(expected)


def test_three_methods_agree():
    time = np.linspace(0, 5, 64)
    flux = np.random.default_rng(3).normal(size=(3, 64))
    direct = acf(time, flux)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert acf_fft(time, flux) == pytest.approx(direct)
    assert acf_numpy(flux) * 5 / 64 == pytest.approx(direct)
