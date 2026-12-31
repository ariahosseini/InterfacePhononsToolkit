"""
Sums over a spectrum against exact results. The two spectra made up here are for testing only, not a real material

Here every mode is a gray gas of its own (re_emission=False), as in P3. Modes that exchange energy, the default, are in
test_temperature_field.py.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from interfacephonons.phonon_ensemble import simulate_ensemble
from interfacephonons.phonon_spectrum import (
    BOLTZMANN,
    PhononSpectrum,
    SuppressionTable,
    cumulative_conductivity,
    fit_matthiessen,
    load_phono3py,
    matthiessen_suppression,
    mode_suppression,
    multigray_acf,
    multigray_conductivity,
    suppression_table,
)
from interfacephonons.scattering_limits import specular_wall_acf, wall_conductivity

SPACING = 100e-9  # [m]
STORED = json.loads((Path(__file__).parent / "data" / "phono3py-si-m222.json").read_text())


@pytest.fixture(scope="module")
def spectrum():
    """40 modes with mean free paths from 0.1 nm to 0.6 mm, beyond both ends of the default table"""
    rng = np.random.default_rng(1)
    return PhononSpectrum(rng.uniform(1e3, 1e4, 40), rng.uniform(1e3, 9e3, 40), np.logspace(-13, -7.2, 40))


def ended_table(*arguments, **options):
    return suppression_table(*arguments, re_emission=False, **options)


def exact_kappa(spectrum, reflection, alpha):
    kn = spectrum.mean_free_path/SPACING
    return sum(k*wall_conductivity(x, alpha, reflection, re_emission=False)[0] for k, x in zip(spectrum.kappa, kn))


@pytest.mark.parametrize("mode, reflection, alpha", [("SpecWall", "specular", 0.85), ("SpecWall", "specular", 0.1),
                                                     ("DiffWall", "uniform", 0.85), ("DiffWall", "cosine", 0.5)])
def test_conductivity_matches_the_exact_sum(spectrum, mode, reflection, alpha):
    law = "uniform" if reflection == "specular" else reflection
    table = ended_table(mode, alpha, num_phonons=4000, emission=law, rng=2, correlation=False)
    kappa, error = multigray_conductivity(spectrum, table, SPACING)
    exact = exact_kappa(spectrum, reflection, alpha)
    assert error < 0.03*exact
    assert abs(kappa - exact) < 4*error + 0.002*exact
    # The table itself. 0.002 because the standard error is unreliable where only a handful of phonons meet a wall
    single = np.array([wall_conductivity(kn, alpha, reflection, re_emission=False)[0] for kn in table.kn])
    assert np.all(np.abs(table.suppression - single) < 5*table.suppression_se + 0.002)


def test_interpolation_and_ends_without_monte_carlo_noise(spectrum):
    kn = np.logspace(-2, 3, 41)
    exact = np.array([wall_conductivity(x, 0.85, "specular", re_emission=False)[0] for x in kn])
    table = SuppressionTable(kn, exact, 0*exact, np.zeros((41, 1)), np.ones((41, 1)), np.zeros((41, 1)))
    kappa, error = multigray_conductivity(spectrum, table, SPACING)
    assert error == 0
    assert kappa == pytest.approx(exact_kappa(spectrum, "specular", 0.85), rel=2e-3)
    ends = PhononSpectrum(np.ones(2), np.ones(2), SPACING*np.array([1e-3, 1e4]))
    limits = [wall_conductivity(x, 0.85, "specular", re_emission=False)[0] for x in (1e-3, 1e4)]
    assert mode_suppression(ends, table, SPACING) == pytest.approx(limits, rel=2e-3)


def test_error_covers_the_scatter_between_seeds(spectrum):
    runs = [multigray_conductivity(spectrum, ended_table("DiffCyli", 0.6, [0.1, 1, 10, 100], 500, rng=seed,
                                                               correlation=False), SPACING) for seed in range(60)]
    kappa, error = np.array(runs).T
    assert np.std(kappa, ddof=1) == pytest.approx(error.mean(), rel=0.4)  # 9 % is the error of a deviation of 60


def test_correlation_matches_the_exact_sum(spectrum):
    table = ended_table("SpecWall", 0.85, np.logspace(-2, 2, 9), num_phonons=4000, rng=3)
    time = np.linspace(0, 100e-12, 40)
    acf, error = multigray_acf(spectrum, table, SPACING, time)
    exact = np.zeros(len(time))
    amplitude = spectrum.heat_capacity*spectrum.speed**2/3
    kn = np.minimum(spectrum.mean_free_path/SPACING, 100)  # Longest mean free path in the table
    for a, x, v in zip(amplitude, kn, spectrum.speed):
        exact += a*specular_wall_acf(time*v/(x*SPACING), x, 0.85)
    assert exact.min() < -0.02*exact[0]  # There is an anticorrelation to find
    assert np.all(error < 0.03*exact[0])
    # 1 % for the average over a time bin at the start, where the correlation has a corner
    assert np.all(np.abs(acf - exact) < 4*error + 0.01*exact[0])


@pytest.mark.parametrize("mode", ["DiffWall", "DiffCyli"])
def test_one_mode_is_the_gray_gas(mode):
    """At a Knudsen number between two rows, against a run at that Knudsen number"""
    speed, lifetime = 6e3, 35e-12  # Kn = 2.1
    one = PhononSpectrum([1e6], [speed], [lifetime])
    table = ended_table(mode, 0.8, [1.8, 2.4], num_phonons=20000, rng=4)
    gray = simulate_ensemble(mode, speed, lifetime, SPACING, 0.8, num_phonons=20000, rng=5, re_emission=False)
    kappa, error = multigray_conductivity(one, table, SPACING)
    assert abs(kappa - 1e6*gray.kappa[0]) < 4*np.hypot(error, 1e6*gray.kappa_se[0]) + 0.003*kappa
    acf, acf_se = multigray_acf(one, table, SPACING, gray.time)
    assert np.all(np.abs(acf - 1e6*gray.acf) < 5*np.hypot(acf_se, 1e6*gray.acf_se) + 0.003*acf[0])


def test_without_scatterers_everything_is_bulk(spectrum):
    table = ended_table("DiffCyli", 0.0, [0.1, 1, 10], num_phonons=2000, rng=6, correlation=False)
    kappa, _ = multigray_conductivity(spectrum, table, SPACING)
    assert kappa == pytest.approx(spectrum.kappa.sum(), rel=1e-9)
    free_path, cumulative = cumulative_conductivity(spectrum)
    assert np.all(np.diff(free_path) >= 0)
    assert cumulative[-1] == pytest.approx(spectrum.kappa.sum())
    assert cumulative_conductivity(spectrum, table, SPACING)[1] == pytest.approx(cumulative)


def test_control_variate_changes_the_noise_and_not_the_mean():
    runs = [simulate_ensemble("SpecWall", 2.0, 3.0, 600.0, 0.85, num_phonons=1000, rng=seed, time_step=0.5,
                              re_emission=False)
            for seed in range(40)]  # Kn = 0.01
    means = np.array([run.kappa_cv[0] for run in runs])
    exact = 4*wall_conductivity(0.01, 0.85, "specular", re_emission=False)[0]  # Bulk value v^2 tau/3 = 4
    assert abs(means.mean() - exact) < 4*means.std(ddof=1)/np.sqrt(40)
    assert means.std() < 0.5*np.std([run.kappa[0] for run in runs])
    assert np.mean([run.kappa_cv_se[0] for run in runs]) == pytest.approx(means.std(ddof=1), rel=0.5)


@pytest.fixture
def kappa_file(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "kappa-m222.hdf5", "w") as file:
        for name, values in STORED.items():
            if name != "comment":
                file[name] = values
    return tmp_path / "kappa-m222.hdf5"


def test_phono3py_file_gives_the_conductivity_of_phono3py(kappa_file):
    spectrum = load_phono3py(kappa_file, 300)
    assert spectrum.kappa.sum() == pytest.approx(np.mean(STORED["kappa"][0][:3]), rel=1e-6)
    # Classical: 3 k_B per atom, 8 atoms in the cubic cell of 5.432 angstrom
    classical = load_phono3py(kappa_file, 300, classical=True)
    assert classical.heat_capacity.sum() == pytest.approx(24*BOLTZMANN/5.432e-10**3, rel=1e-4)
    assert spectrum.heat_capacity.sum() < classical.heat_capacity.sum()
    with pytest.raises(ValueError, match="no temperature"):
        load_phono3py(kappa_file, 250)


def test_matthiessen_forms():
    kn = np.logspace(-3, 3, 50)
    # Aligned pores of P3: beta crosses over from 0.92 to 0.17
    aligned = matthiessen_suppression(kn, 0.92, 0.17, 0.19)
    assert aligned[0] == pytest.approx(1, abs=2e-3)
    assert aligned[-1]*kn[-1] == pytest.approx(0.17, rel=2e-3)
    assert matthiessen_suppression(0.62, 0.62) == pytest.approx(0.5)
    table = SuppressionTable(kn, aligned, 0*kn, np.zeros((50, 1)), np.ones((50, 1)), np.zeros((50, 1)))
    parameters, _, rms = fit_matthiessen(table, crossover=True)
    assert parameters == pytest.approx([0.92, 0.17, 0.19], rel=1e-4)
    assert rms < 1e-6
    assert fit_matthiessen(table)[2] > 0.01  # One constant beta does not fit


def test_wrong_input_is_refused(spectrum):
    with pytest.raises(ValueError, match="lengths"):
        PhononSpectrum([1.0, 2.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="negative"):
        PhononSpectrum([1.0], [1.0], [-1.0])
    with pytest.raises(ValueError, match="positive"):
        ended_table("SpecWall", 0.5, [0, 1])
    with pytest.raises(ValueError, match="together"):
        matthiessen_suppression(1.0, 0.9, beta_b=0.2)
    table = SuppressionTable(np.ones(1), np.ones(1), np.ones(1), np.zeros((1, 1)), np.ones((1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError, match="spacing"):
        multigray_conductivity(spectrum, table, 0)
    table = ended_table("SpecWall", 0.5, [1], num_phonons=100, rng=1, correlation=False)
    with pytest.raises(ValueError, match="without"):
        multigray_acf(spectrum, table, SPACING, 0.0)
