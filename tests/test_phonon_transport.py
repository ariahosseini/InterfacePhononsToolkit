"""The spectrum of silicon that comes with the toolkit, one mean free path in its place, and heat over the spectrum"""

import numpy as np
import pytest

from interfacephonons.phonon_ensemble import simulate_ensemble
from interfacephonons.phonon_spectrum import (
    BOLTZMANN,
    PhononSpectrum,
    distribution,
    load_phono3py,
    load_silicon,
    multigray_conductivity,
)
from interfacephonons.phonon_transport import PoreRows, transport
from interfacephonons.pore_ray_tracing import PoreLattice, pore_suppression_table, simulate_pores
from interfacephonons.ray_tracing import PUBLISHED

NM = 1e-9
PORES = PoreLattice(54.3*NM, 13.03*NM, 5.43*NM)  # P3 Fig. 7


@pytest.fixture(scope="module")
def silicon():
    return load_silicon(300)


@pytest.fixture(scope="module")
def run(silicon):
    return transport(PORES, silicon, num_phonons=4000, rng=1)


def test_silicon():
    """Conductivity, heat capacity and highest frequency against known values, and their change with temperature"""
    kappa, capacity = [], []
    for temperature in (100, 200, 300, 400, 500, 600):
        spectrum = load_silicon(temperature)
        kappa.append(spectrum.kappa.sum())
        capacity.append(spectrum.heat_capacity.sum())
        assert 15 < spectrum.frequency.max() < 16  # Raman mode, measured at 15.6 THz
    assert kappa[2] == pytest.approx(123.9, abs=0.1)
    assert np.all(np.diff(kappa) < 0) and np.all(np.diff(capacity) > 0)
    assert capacity[2] == pytest.approx(1.66e6, rel=0.03)  # Measured: 0.71 J/(g K) times 2.33 g/cm^3
    limit = 24*BOLTZMANN/(2*2.71678e-10)**3  # 3 k_B for each of the 8 atoms of the cubic cell
    assert load_silicon(300, classical=True).heat_capacity.sum() == pytest.approx(limit, rel=1e-4)
    assert capacity[-1] < limit
    with pytest.raises(ValueError, match="no temperature"):
        load_silicon(250)


def test_one_mean_free_path(silicon):
    one = silicon.gray()
    assert len(one.speed) == 1
    assert one.kappa.sum() == pytest.approx(silicon.kappa.sum())
    assert one.heat_capacity.sum() == pytest.approx(silicon.heat_capacity.sum())
    assert one.mean_free_path[0] == pytest.approx(87*NM, rel=0.01)
    other = silicon.gray(300*NM)
    assert other.mean_free_path[0] == pytest.approx(300*NM) and other.kappa[0] == pytest.approx(one.kappa[0])
    assert other.speed[0] == pytest.approx(one.speed[0])
    with pytest.raises(ValueError, match="mean_free_path"):
        silicon.gray(-1.0)

    # The same as the ray tracing of a gas with one speed and one lifetime
    result = transport(PORES, one, num_phonons=20000, rng=2)
    assert result.table.kn == pytest.approx(one.mean_free_path/PORES.spacing)
    gray = simulate_pores(PORES, one.speed[0], one.lifetime[0], 5000, rng=3, time=[])
    expected, error = (values[0]*one.heat_capacity[0] for values in (gray.kappa_cv, gray.kappa_cv_se))
    assert result.kappa == pytest.approx(expected, abs=4*np.hypot(error, result.kappa_se))


def test_transport_is_the_table_and_the_sum(silicon, run):
    table = pore_suppression_table(PORES, np.logspace(-2, 2, 25), 4000, rng=4)
    for spacing in (54.3*NM, 1000*NM):
        kappa, error = multigray_conductivity(silicon, table, spacing)
        scaled = run.scaled(spacing)
        assert scaled.kappa == pytest.approx(kappa, abs=4*np.hypot(error, scaled.kappa_se))
    assert run.scaled(PORES.spacing).kappa == run.kappa
    assert 0 < run.kappa < 0.1*run.kappa_bulk


def test_redistribution(silicon, run):
    """All heat is in the bins. Pores take most of it from the low frequencies and the long mean free paths"""
    for over in ("frequency", "mean_free_path"):
        edges, bulk, left = run.redistribution(over)
        assert len(edges) == len(bulk) + 1
        assert bulk.sum() == pytest.approx(run.kappa_bulk)
        assert left.sum() == pytest.approx(np.sum(silicon.kappa*run.suppression))
        assert left.sum() == pytest.approx(run.kappa, abs=3*run.kappa_se)
        half = [np.interp(0.5, np.cumsum(heat)/heat.sum(), edges[1:]) for heat in (bulk, left)]
        assert half[1] > 1.2*half[0] if over == "frequency" else half[1] < 0.3*half[0]
    edges, bulk, left = run.redistribution("frequency", [0, 2, 6, 20])
    assert np.all(np.diff(left/bulk) > 0)
    assert np.all(run.mean_free_path <= silicon.mean_free_path*1.05)

    with pytest.raises(ValueError, match="over"):
        distribution(silicon, "wavelength")
    with pytest.raises(ValueError, match="no frequencies"):
        distribution(PhononSpectrum([1.0], [1.0], [1.0]))
    with pytest.raises(ValueError, match="frequency"):
        PhononSpectrum([1.0], [1.0], [1.0], frequency=[1.0, 2.0])


def test_without_pores_nothing_moves(silicon):
    result = transport(PoreRows("DiffCyli", 0.0, 100*NM), silicon, num_phonons=1000, rng=5)
    assert result.kappa == pytest.approx(result.kappa_bulk, rel=1e-4)
    _, bulk, left = result.redistribution()
    assert left == pytest.approx(bulk, rel=0.01)


def test_correlation(silicon):
    """At time 0 it is that of the bulk, and dense rows make it negative"""
    start = np.sum(silicon.heat_capacity*silicon.speed**2)/3
    for pores in (PORES, PoreRows("DiffCyli", 0.9, 54.3*NM)):
        # The flux is averaged over a time step, so the first one is short
        result = transport(pores, silicon, [0, 1e-15], num_phonons=1000, acf_phonons=30000, rng=6)
        assert result.acf_se[0] < 0.02*start
        assert result.acf[0] == pytest.approx(start, abs=4*result.acf_se[0])
        result = transport(pores, silicon, np.linspace(0, 40e-12, 101), num_phonons=1000, acf_phonons=3000, rng=6)
        lowest = np.argmin(result.acf)
        assert result.acf[lowest] < -5*result.acf_se[lowest]
    assert transport(PoreRows("SpecWall", 0.5, 1e-7), silicon.gray(), num_phonons=1000).acf is None


def test_published_model_and_wrong_input(silicon, run):
    published = transport(PORES, silicon, num_phonons=2000, rng=7, **PUBLISHED)
    assert published.kappa > 1.5*run.kappa
    with pytest.raises(ValueError, match="multigray_acf"):
        transport(PORES, silicon, [0, 1e-12], **PUBLISHED)
    with pytest.raises(ValueError, match="spacing"):
        transport(PoreRows("DiffCyli", 0.5, 0.0), silicon)
    with pytest.raises(ValueError, match="no heat"):
        transport(PORES, PhononSpectrum([1.0], [1.0], [0.0]))


def test_gray_rows_match_the_ensemble(silicon):
    one = silicon.gray(100*NM)
    result = transport(PoreRows("DiffWall", 0.8, 100*NM), one, num_phonons=20000, rng=8)
    gray = simulate_ensemble("DiffWall", 1.0, 1.0, 1.0, 0.8, 5000, rng=9, time_step=0.05)
    ratio = result.kappa/result.kappa_bulk
    assert ratio == pytest.approx(3*gray.kappa_cv[0], abs=4*np.hypot(3*gray.kappa_cv_se[0], result.kappa_se/result.kappa_bulk))


def test_frequencies_come_from_the_file(silicon):
    from interfacephonons.phonon_spectrum import SILICON
    again = load_phono3py(SILICON, 300)
    assert again.frequency == pytest.approx(silicon.frequency)
    assert again.kappa == pytest.approx(silicon.kappa)
