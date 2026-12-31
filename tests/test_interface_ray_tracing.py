"""
Phonons at interfaces between two crystals: balance and Snell's law at one interface, exact results for mirror planes, thick
layers, and spheres and cylinders for short mean free paths, and single flights against long paths. All spectra but that of
silicon are made up for testing
"""

from pathlib import Path

import numpy as np
import pytest

from interfacephonons.composite_ray_tracing import (
    Inclusions,
    Layers,
    composite_acf,
    composite_transport,
    path_conductivity,
)
from interfacephonons.interface_crossing import Crossing, frequency_groups
from interfacephonons.phonon_spectrum import PhononSpectrum, load_silicon

TABLE = Path(__file__).parents[1]/"examples"/"Ex18-Transmission-Angle"/"Datafiles"/"angles.ge-001-cold.csv.gz"
SOFT, HARD = PhononSpectrum([3.0], [1.0], [1.0]), PhononSpectrum([2.0], [0.5], [3.0])  # kappa = 1 and 0.5


def heavy_silicon():
    """Silicon at 300 K and the same crystal with atoms 3 times as heavy: all frequencies and speeds are lower"""
    silicon, factor = load_silicon(300), 3**-0.5
    return silicon, PhononSpectrum(silicon.heat_capacity, factor*silicon.speed, silicon.lifetime/factor, band=silicon.band,
                                   frequency=factor*silicon.frequency, wave_number=silicon.wave_number)


def arriving(crossing, num, rng):
    """A gas in equilibrium that arrives at an interface normal to x, from both sides"""
    mode = np.searchsorted(np.cumsum(crossing.flux), rng.uniform(0, crossing.flux.sum(), num))
    sign, phi, square = 1.0 - 2*crossing.side[mode], rng.uniform(0, 2*np.pi, num), rng.random(num)
    direction = np.column_stack([sign*np.sqrt(1 - square), np.sqrt(square)*np.cos(phi), np.sqrt(square)*np.sin(phi)])
    return mode, direction, sign[:, None]*[1.0, 0, 0]


@pytest.mark.parametrize("keep", [None, 0.4, 0.0])
def test_equilibrium_stays(keep):
    """What leaves an interface in equilibrium is what arrives, for each side, frequency and angle, with the table of Si/Ge"""
    crossing = Crossing.from_table(*heavy_silicon(), TABLE, keep=keep)
    rng, count = np.random.default_rng(1), crossing.group.max() + 1
    mode, direction, normal = arriving(crossing, 400000, rng)
    after, new, passed = crossing.cross(mode, direction, normal, rng)
    assert np.linalg.norm(new, axis=1) == pytest.approx(1)
    assert np.all((crossing.side[after] != crossing.side[mode]) == passed)
    assert np.all((new[:, 0] > 0) == (crossing.side[after] == 1))
    assert np.all(crossing.group[after] == crossing.group[mode])

    def census(modes, directions):
        place = crossing.side[modes]*count + crossing.group[modes]
        return np.histogram2d(place, directions[:, 0]**2, [np.arange(2*count + 1), np.linspace(0, 1, 6)])[0]

    before, later = census(mode, direction), census(after, new)
    seen = before + later > 100
    assert np.mean((before - later)[seen]**2/(before + later)[seen]) < 1.3  # 1 for independent samples
    assert passed.mean() == pytest.approx(2*crossing.conductance/crossing.flux.sum(), abs=0.004)


def test_snell():
    """Two gray crystals with a mirror-like interface: total reflection beyond the critical angle, and sin(a)/v = sin(b)/w"""
    speed = np.array([1.0, 0.5])
    # Phase space goes as 1/v^2, so F ~ C v ~ 1/v^2 makes the wave vectors in the plane as dense on both sides
    fast, slow = (PhononSpectrum([4/v**3], [v], [1.0]) for v in speed)
    edges = np.array([0, 30, 90])  # The critical angle of the slow crystal is 30 degrees
    crossing = Crossing(fast, slow, [[[0.8, 0.8]], [[0.8, 0.0]]], edges)
    assert crossing.unbalanced[0] == pytest.approx(crossing.unbalanced[1])
    rng = np.random.default_rng(2)
    mode, direction, normal = arriving(crossing, 20000, rng)
    after, new, passed = crossing.cross(mode, direction, normal, rng)
    assert new[passed, 1:]/speed[after[passed], None] == pytest.approx(direction[passed, 1:]/speed[mode[passed], None])
    assert np.hypot(*direction[passed & (mode == 1), 1:].T).max() <= 0.5
    mirrored = direction[~passed]*[-1, 1, 1]
    assert new[~passed] == pytest.approx(mirrored)


def test_wave_vector_in_the_plane():
    """With many modes, a phonon that passes keeps k sin(theta) nearly, and exactly between two halves of one crystal"""
    silicon, heavy = heavy_silicon()
    rng = np.random.default_rng(3)
    for other, spread in ((silicon, 1e-9), (heavy, 0.5)):
        table = [np.full((len(silicon.speed), 6), 0.5)]*2
        crossing = Crossing(silicon, other, table, np.linspace(0, 90, 7))
        mode, direction, normal = arriving(crossing, 20000, rng)
        after, new, passed = crossing.cross(mode, direction, normal, rng)
        number = np.concatenate([silicon.wave_number, other.wave_number])
        before, later = (number[m]*np.hypot(d[:, 1], d[:, 2]) for m, d in ((mode, direction), (after, new)))
        ratio = np.log(later[passed]/before[passed])
        assert abs(np.median(ratio)) < 0.05
        assert np.quantile(abs(ratio), 0.6) < spread


def test_balance_of_the_transmission():
    """Both sides are set to the geometric mean, or to what the poorer side can pass. Nothing passes above its top"""
    silicon, heavy = heavy_silicon()
    crossing = Crossing.from_table(silicon, heavy, TABLE)
    heat = crossing.flux*(crossing.transmission @ crossing.width)
    first, second = (np.bincount(crossing.group[crossing.side == side], heat[crossing.side == side],
                                 minlength=len(crossing.keep)) for side in (0, 1))
    assert first == pytest.approx(second, rel=1e-9)
    most = np.sqrt(crossing.unbalanced[0]*crossing.unbalanced[1])
    assert np.all(first <= most*(1 + 1e-9))
    assert crossing.transmission[:len(silicon.speed)][silicon.frequency > heavy.frequency.max()].max() == 0
    assert crossing.keep.min() == pytest.approx(1)  # Si/Ge fits atom on atom

    swapped = Crossing.from_table(heavy, silicon, TABLE, swap=True)
    assert swapped.conductance == pytest.approx(crossing.conductance)
    diffuse = Crossing.diffuse(silicon, heavy)
    both = np.minimum(diffuse.transmission[:len(silicon.speed)], 1)
    assert np.all(both <= 1) and diffuse.unbalanced[0] == pytest.approx(diffuse.unbalanced[1])
    assert Crossing.diffuse(SOFT, HARD).transmission.ravel() == pytest.approx([0.25, 0.75])  # F = 3/4 and 1/4
    # The soft crystal has 3 times as much heat to send, so it can send a third of it at most
    assert Crossing.constant(SOFT, HARD, 0.9).transmission.ravel() == pytest.approx([1/3, 1])


def test_groups():
    first, second = heavy_silicon()
    one, two = frequency_groups(first, second)
    carries = second.speed*second.lifetime > 0
    top, last = second.frequency[carries].max(), two[carries].max()
    assert one[first.frequency > top].min() > last
    for group in range(last + 1):
        assert min(np.sum(one == group), np.sum(two == group)) >= 8
        assert np.ptp(first.frequency[one == group]) < 1.6


def test_wrong_input():
    silicon, heavy = heavy_silicon()
    heavy.wave_number = None
    with pytest.raises(ValueError, match="wave numbers"):
        Crossing.from_table(silicon, heavy, TABLE)
    Crossing.diffuse(silicon, heavy)  # Needs none
    with pytest.raises(ValueError, match="transmission"):
        Crossing.constant(SOFT, HARD, 1.2)
    with pytest.raises(ValueError, match="shape"):
        Crossing(SOFT, HARD, [[[0.5, 0.5]], [[0.5]]])
    with pytest.raises(ValueError, match="overlap"):
        Inclusions.cubic(1.0, 0.51)
    with pytest.raises(ValueError, match="thickness"):
        Layers(0, 1)


def test_no_interface():
    """An interface between equal crystals that lets all phonons through changes nothing"""
    crossing = Crossing.constant(SOFT, SOFT, 1.0)
    assert crossing.resistance == pytest.approx(0)
    for geometry in (Layers(1.0, 0.4), Inclusions.cubic(1.0, 0.4), Inclusions.random([2, 2, 1], 5, 0.3, "cylinder", rng=1)):
        run = composite_transport(geometry, crossing, 20000, rng=1)
        assert run.kappa == pytest.approx(1, abs=max(4*run.kappa_se, 1e-3))
        assert run.kappa_along is None or run.kappa_along == pytest.approx(1)


def test_mirror_planes():
    """Planes in one crystal that reflect 90 % at Kn = 1: 0.0762 of the bulk from a direct solution of the Boltzmann equation"""
    run = composite_transport(Layers(1.0, 1.0), Crossing.constant(SOFT, SOFT, 0.1), 400000, rng=2)
    assert run.kappa == pytest.approx(0.0762, abs=4*run.kappa_se)
    assert run.kappa_along == pytest.approx(1)


def test_thick_layers():
    """Layers much thicker than the mean free paths: their resistances and those of the interfaces add up"""
    crossing = Crossing.diffuse(SOFT, HARD)
    assert crossing.resistance == pytest.approx(1/0.1875 - (4/3 + 4)/2)
    layers = Layers(40.0, 60.0)
    run = composite_transport(layers, crossing, 400000, rng=3)
    assert run.kappa == pytest.approx(100/(40/1 + 60/0.5 + 2*crossing.resistance), abs=4*run.kappa_se)
    assert run.kappa_along == pytest.approx(run.bulk, rel=0.02)
    # The temperature: steep in the poor conductor, and a jump at the interface
    slope = [np.diff(run.temperature([[-0.3], [0.3]], [side]*2))[0]/(0.6*size) + 1 for side, size in ((0, 40), (1, 60))]
    assert slope[1]/slope[0] == pytest.approx(2, abs=0.2)


def in_order(own, inner, radius, resistance, fraction, shape):
    """
    Conductivity of spheres or cylinders on a square or cubic lattice, for Fourier's law: Lord Rayleigh, Phil. Mag. 34, 481
    (1892), with the resistance of the interface in the conductivity of the inclusion
    """
    inner = inner/(1 + inner*resistance/radius)
    if shape == "cylinder":
        contrast = (inner + own)/(inner - own)
        return own*(1 + 2*fraction/(contrast - fraction - 0.30583*fraction**4/contrast))
    return own*(1 + 3*fraction/((inner + 2*own)/(inner - own) - fraction
                                - 1.569*fraction**(10/3)*(inner - own)/(3*inner + 4*own)))


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
@pytest.mark.parametrize("transmission", [1.0, 0.05])
def test_large_inclusions(shape, transmission):
    """Inclusions much larger than the mean free paths, with 5 times the conductivity"""
    good = PhononSpectrum([3.0], [1.0], [5.0])
    crossing = Crossing.constant(SOFT, good, transmission, keep=0)
    geometry = Inclusions.cubic(200.0, 70.0, shape)
    run = composite_transport(geometry, crossing, 400000, rng=4)
    expected = in_order(1, 5, 70, crossing.resistance, geometry.fraction, shape)
    assert run.kappa == pytest.approx(expected, abs=4*run.kappa_se + 0.01*expected)


@pytest.mark.parametrize("geometry", [Layers(0.5, 1.0), Inclusions.cubic(3.0, 1.0), Inclusions.cubic(2.5, 1.0, "cylinder"),
                                      Inclusions.random([5, 5, 5], 5, 1.0, rng=2)])
def test_against_long_paths(geometry):
    """Sizes like the mean free paths: single flights and a temperature field against phonons that are followed for long"""
    crossing = Crossing.diffuse(SOFT, HARD)
    run = composite_transport(geometry, crossing, 100000, rng=5)
    kappa, error = path_conductivity(geometry, crossing, 40.0, 4000, rng=6)
    assert run.kappa == pytest.approx(kappa[0], abs=4*np.hypot(run.kappa_se, error[0]))
    if geometry.along is not None:
        assert run.kappa_along == pytest.approx(kappa[geometry.along], abs=4*np.hypot(run.kappa_along_se, error[geometry.along]))


def test_autocorrelation():
    """It starts at sum C v^2/3, turns negative across mirror planes, not along them, and its integral is the conductivity"""
    crossing, layers = Crossing.constant(SOFT, SOFT, 0.1), Layers(0.5, 0.5)
    time = np.linspace(0, 20, 401)
    acf, error = composite_acf(layers, crossing, time, 6000, rng=7)
    assert acf[0] == pytest.approx(1, abs=0.1)
    assert acf[:, 0].min() < -0.2
    assert np.all(acf[:, 1] > -5*error[:, 1])
    run = composite_transport(layers, crossing, 100000, rng=8)
    assert np.trapezoid(acf[:, 0], time) == pytest.approx(run.kappa, abs=0.03)


def test_distribution():
    """The heat at all frequencies adds up to the conductivity. Interfaces take most from the long mean free paths"""
    silicon, heavy = heavy_silicon()
    crossing = Crossing.from_table(silicon, heavy, TABLE)
    run = composite_transport(Layers(20e-9, 20e-9), crossing, 40000, rng=9)
    kappa, bulk = run.distribution(np.arange(0, 17, 4.0))
    assert kappa.sum() == pytest.approx(run.kappa, rel=0.02)
    assert bulk.sum() == pytest.approx(run.bulk)
    assert kappa[0]/bulk[0] < 0.5*kappa[1:].sum()/bulk[1:].sum()
    assert composite_transport(Layers(2e-9, 2e-9), crossing, 20000, rng=9).kappa < run.kappa
