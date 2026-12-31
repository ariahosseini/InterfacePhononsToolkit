"""
Superlattices with the waves of the crystals and their S matrix: a cubic lattice of equal springs in which the mass changes,
where the transmission and the velocities are known in closed form
"""

import numpy as np
import pytest
from test_interface_conductance import SPRING, A, exact, mass_step

from interfacephonons.composite_ray_tracing import Inclusions, Layers, composite_transport, path_conductivity
from interfacephonons.interface_conductance import BOLTZMANN
from interfacephonons.interface_crossing import Crossing
from interfacephonons.phonon_spectrum import PhononSpectrum
from interfacephonons.wave_crossing import WaveCrossing, WaveTable, _mirrored, lifetimes, wave_table

UNIT, MESH, LIFE = np.sqrt(SPRING), 8, 1e-12
OMEGA = (np.arange(14) + 0.5)*0.25*UNIT  # Up to the top of the band of the light mass, sqrt(12)
THZ = UNIT/(2e12*np.pi)


def spectrum(mass, count=40):
    """The three equal bands of the lattice on a grid, with one lifetime"""
    angle = 2*np.pi*((np.stack(np.meshgrid(*[np.arange(count)]*3), -1).reshape(-1, 3) + 0.5)/count - 0.5)
    omega = np.sqrt(np.sum(2 - 2*np.cos(angle), axis=1)/mass)
    speed = np.linalg.norm(np.sin(angle), axis=1)/(mass*omega)*UNIT*A*1e-10
    one = np.full(len(omega), 1.0)
    return PhononSpectrum(3*BOLTZMANN/(count**3*(A*1e-10)**3)*one, speed, LIFE*one, frequency=omega*THZ,
                          wave_number=np.linalg.norm(angle, axis=1)/(A*1e-10), band=0*one.astype(int))


@pytest.fixture(scope="module")
def tables():
    """For a mass of 1 (the same crystal) and 2 above the interface"""
    return {heavy: wave_table(mass_step(1, heavy), OMEGA, MESH, rng=1) for heavy in (1.0, 2.0)}


@pytest.fixture(scope="module")
def step(tables):
    return WaveCrossing(tables[2.0], spectrum(1.0), spectrum(2.0), classical=True)


def test_table(tables):
    """Transmission of the closed form, for crystals whose bands are known"""
    table = tables[2.0]
    assert np.all(table.first + table.size > np.arange(len(table.size)))
    block = np.flatnonzero(np.diff(table.first, prepend=-1))
    assert np.sum(table.size[block]**2) == len(table.shares)
    sine = table.velocity*1e13*np.where(table.side == 0, 1, 2)[:, None]*table.frequency[:, None]*2e12*np.pi/(SPRING*A)
    square = np.sum(np.arcsin(np.clip(sine[:, 1:], -1, 1))**2, axis=1)
    small = (table.frequency < 0.6*THZ) & (table.side == 0)  # Below this no wave vector is beyond the maximum of the sine
    assert small.sum() > 50
    plane = np.arcsin(sine[small, 1:])/A
    value = [exact(np.array([nu*2e12*np.pi]), k)[0][0]/3 for nu, k in zip(table.frequency[small], plane)]
    assert table.transmission[small] == pytest.approx(np.array(value), abs=2e-3)
    assert table.refracted == pytest.approx(table.transmission)
    assert np.all(np.sqrt(square[small])/(A*1e-1) < table.wave_number[small])


def test_conductance(step, tables):
    """The sum over the modes of either crystal is that of the closed form over the same mesh and frequencies"""
    passes = step.flux*step.table.transmission
    assert passes[step.side == 0].sum() == pytest.approx(passes[step.side == 1].sum(), rel=1e-3)
    fraction = (np.arange(32) + 0.5)/32 - 0.5
    points = np.stack(np.meshgrid(fraction, fraction), -1).reshape(-1, 2)*2*np.pi/A
    total = sum(np.mean([exact(np.array([w]), k)[0][0] for k in points]) for w in OMEGA)*(OMEGA[1] - OMEGA[0])/(2*np.pi)
    assert step.conductance == pytest.approx(BOLTZMANN*total/(A*1e-10)**2, rel=0.05)
    assert WaveCrossing(tables[1.0], spectrum(1.0), spectrum(1.0), classical=True).resistance == pytest.approx(0, abs=1e-12)


def test_equilibrium_stays(step):
    """What leaves the interface in equilibrium is what arrives, mode by mode, with the right side and sign"""
    rng = np.random.default_rng(3)
    mode = np.searchsorted(np.cumsum(step.flux), rng.uniform(0, step.flux.sum(), 300000))
    sign = 1.0 - 2*step.side[mode]
    direction = step.directions(mode, rng)
    direction[:, 0] = sign*np.abs(direction[:, 0])
    assert np.mean(direction, axis=0)[1:] == pytest.approx(0, abs=0.01)  # No heat along the layers
    after, new, passed = step.cross(mode, direction, sign[:, None]*[1.0, 0, 0], rng)
    assert np.all(passed == (step.side[after] != step.side[mode]))
    assert np.all((new[:, 0] > 0) == (step.side[after] == 1))
    assert np.all(step.frequency[after] == step.frequency[mode])
    before, later = (np.bincount(which, minlength=len(step.side)) for which in (mode, after))
    seen = before + later > 50
    assert np.mean((before - later)[seen]**2/(before + later)[seen]) < 1.1


def test_no_interface(tables):
    """Layers of the same crystal have its conductivity, from a sum over the zone, whatever their thickness"""
    crystal = spectrum(1.0)
    contact = WaveCrossing(tables[1.0], crystal, crystal, classical=True)
    run = composite_transport(Layers(1e-9, 3e-9), contact, 20000, 4)
    assert run.kappa == pytest.approx(run.bulk, abs=4*run.kappa_se + 1e-3*run.bulk)
    assert run.bulk == pytest.approx(crystal.kappa.sum(), rel=0.03)


def test_long_paths(step):
    """Single flights, with their set of functions for the temperature, agree with paths that need none"""
    layers = Layers(4e-9, 6e-9)
    run = composite_transport(layers, step, 40000, 5)
    kappa, error = path_conductivity(layers, step, 2e-11, 4000, 6)
    assert run.kappa < 0.6*run.bulk
    assert run.kappa == pytest.approx(kappa[0], abs=4*np.hypot(error[0], run.kappa_se))
    assert run.kappa_along == pytest.approx(kappa[1], abs=4*np.hypot(error[1], run.kappa_along_se))


def test_angles(step):
    """The table for the other kind of interface has the same conductance, in as many rows for each cell as asked for"""
    table = step.table
    for copies in (1, 3):
        rows = table.angles(copies, width=0.25*THZ)
        flux = table.density*table.velocity[:, 0]
        for side in (0, 1):
            own = rows[rows[:, 0] == side]
            assert own[:, 4].sum() == pytest.approx(flux[table.side == side].sum())
            assert own[:, 4] @ own[:, 5] == pytest.approx((flux*table.transmission)[table.side == side].sum())
            assert np.all(np.diff(own[:, 5].reshape(-1, copies), axis=1) >= -1e-12)
        crossing = Crossing.from_table(spectrum(1.0), spectrum(2.0), rows)
        assert len(crossing.side) == 2*copies*40**3
        assert crossing.conductance == pytest.approx(step.conductance, rel=0.06)
    with pytest.raises(ValueError, match="same number of rows"):
        Crossing.from_table(spectrum(1.0), spectrum(2.0), rows[1:])


def test_files(step, tables, tmp_path):
    """Tables of different frequencies make one, and files keep them"""
    parts = [wave_table(mass_step(1), OMEGA[place], 3, rng=1) for place in (slice(0, 2), slice(2, 4))]
    both = WaveTable.join(parts)
    both.save(tmp_path/"table.npz")
    again = WaveTable.load(tmp_path/"table.npz")
    assert np.all(again.shares == np.concatenate([part.shares for part in parts]))
    assert again.transmission == pytest.approx(np.concatenate([part.transmission for part in parts]))
    assert np.all(again.frequency[again.first] == again.frequency)
    assert wave_table(mass_step(1), 5*OMEGA[-2:], 2, rng=1) is None


def test_lifetimes():
    crystal = PhononSpectrum([1.0, 3.0, 1.0], [1.0, 1.0, 1.0], [8.0, 4.0, 2.0], frequency=[1.1, 1.2, 3.25])
    assert lifetimes(crystal, [1.25, 3.25, 9.0, 0.625]) == pytest.approx([5, 2, 2, 20])


def test_limits(step):
    with pytest.raises(ValueError, match="flat layers"):
        composite_transport(Inclusions.cubic(10e-9, 2e-9), step, 100, 1)
    with pytest.raises(ValueError, match="two frequencies"):
        wave_table(mass_step(1), OMEGA[:1], 2)
    crystal = mass_step(1).crystals[0]
    up, down = np.array([[0.1, 0, 0.3]]), np.array([[0.1, 0, -0.3]])
    assert _mirrored(crystal, up, down, 1.0*up, 1.0*down) == [0]
    with pytest.raises(ValueError, match="mirror plane"):
        _mirrored(crystal, up, 0.8*down, 1.0*up, 1.0*down)
