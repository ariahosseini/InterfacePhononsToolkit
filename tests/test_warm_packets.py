import numpy as np
import pytest

from interfacephonons.warm_packets import (
    classical_lifetime,
    coherent_energy,
    even_part,
    fit_lifetime,
    odd_part,
    snapshot_mean,
    surviving_share,
)


def verlet(force, x, v, steps, dt=0.02, every=1):
    """Positions and velocities at the start and after each "every" steps, unit masses"""
    path, f = [(x, v)], force(x)
    for n in range(1, steps + 1):
        v = v + dt/2*f
        x = x + dt*v
        f = force(x)
        v = v + dt/2*f
        if n % every == 0:
            path.append((x, v))
    return np.array(path)


def chain(x):
    return np.roll(x, 1) + np.roll(x, -1) - 2*x


def test_harmonic_crystal_hides_nothing():
    """With harmonic forces the odd part is the packet at 0 K and the even part its energy, in a single snapshot"""
    rng = np.random.default_rng(0)
    n = np.arange(200)
    k = 2*np.pi*20/200
    shape = 0.01*np.exp(-(n - 60)**2/400)
    a, b = shape*np.cos(k*n), 2*np.sin(k/2)*shape*np.sin(k*n)
    x, v = rng.normal(size=(2, 200))
    plus, minus, rest = (verlet(chain, x + s*a, v + s*b, 2000) for s in (1, -1, 0))
    alone = verlet(chain, a, b, 2000)
    assert np.abs(odd_part(plus, minus) - alone).max() < 1e-12
    energy = even_part(plus[:, 1]**2/2, minus[:, 1]**2/2, rest[:, 1]**2/2)
    assert np.abs(energy - alone[:, 1]**2/2).max() < 1e-12
    # Without the packet of the other sign, the first order is left, which is larger than the energy of the packet
    assert np.abs(plus[:, 1]**2/2 - rest[:, 1]**2/2).max() > 10*(alone[:, 1]**2/2).max()


def test_linear_response():
    """Anharmonic oscillators: the odd part follows the formula of Kubo in the module, from the crystal without a packet"""
    rng = np.random.default_rng(1)
    temperature, number = 0.5, 20000

    def force(x):
        return -x - x**3

    x = rng.normal(size=8*number)*np.sqrt(temperature)
    x = x[rng.random(len(x)) < np.exp(-x**4/4/temperature)][:number]
    assert len(x) == number
    v = rng.normal(size=number)*np.sqrt(temperature)
    a, b = 0.004, -0.006
    plus, minus, rest = (verlet(force, x + s*a, v + s*b, 1500, every=10) for s in (1, -1, 0))
    odd, odd_se = snapshot_mean(odd_part(plus, minus)[:, 0].T)
    kubo, kubo_se = snapshot_mean((rest[:, 0]*(b*v - a*force(x))).T/temperature)
    assert np.all(np.abs(odd - kubo) < 5*np.hypot(odd_se, kubo_se) + 1e-5)
    assert np.abs(odd[-30:]).max() < 0.5*np.abs(odd[:30]).max()  # It decays, although every oscillator keeps its energy
    assert np.mean(odd_se[:10]) < np.mean(kubo_se[:10])/5  # The reason for the paired runs. The gain is lost at late times


def test_coherent_energy_has_no_bias():
    """Noise of 3 times the size of the wave: right on average, and the standard error covers the scatter of the results"""
    rng = np.random.default_rng(2)
    wave = np.array([1.0, -0.5, 0.0, 2.0])
    states = wave + 3*rng.normal(size=(3000, 16, 4))
    value, value_se = np.array([coherent_energy(one, lambda state: np.sum(state**2)) for one in states]).T
    mean, mean_se = snapshot_mean(value)
    assert abs(mean - np.sum(wave**2)) < 4*mean_se
    assert 0.95 < np.sqrt(np.mean(value_se**2))/value.std() < 1.2
    # Arrays, and no noise
    value, value_se = coherent_energy(np.tile(wave, (3, 1)), np.square)
    assert value == pytest.approx(wave**2)
    assert value_se == pytest.approx(0)
    with pytest.raises(ValueError, match='3 snapshots'):
        coherent_energy(states[0, :2], np.square)
    with pytest.raises(ValueError, match='2 snapshots'):
        snapshot_mean(states[0, :1])


def test_lifetimes():
    time = np.linspace(0, 10, 11)
    assert fit_lifetime(time, 0.7*np.exp(-time/12.2)) == pytest.approx(12.2)
    with pytest.raises(ValueError, match='positive'):
        fit_lifetime(time, time)

    # The same lifetime on both sides: only the total time counts. Phonons that live forever keep the shares of 0 K
    share = np.array([0.5, 0.3, 0.2])
    assert surviving_share(share, 5, 2, 7, np.full(3, 7)) == pytest.approx(share*np.exp(-5/7))
    assert surviving_share(share, 5, 2, np.inf, np.full(3, np.inf)) == pytest.approx(share)
    with pytest.raises(ValueError, match='arrives'):
        surviving_share(share, 1, 2, 7, 7)


def test_classical_lifetime():
    """The rate of a phonon that splits in two is 1 + n_1 + n_2 with quantum occupations, k_B T (1/e_1 + 1/e_2) with classical"""
    energy = np.array([[4.0, 8.0], [1.0, 11.0]])*6.62607015e-34*1e12  # [J], for frequencies in THz
    boltzmann = 1.380649e-23

    def rate(temperature):
        return 1 + np.sum(1/np.expm1(energy/(boltzmann*temperature)), axis=1)

    expected = 1/np.sum(boltzmann*300/energy, axis=1)
    assert classical_lifetime(1/rate(30000), 30000, 300) == pytest.approx(expected, rel=1e-4)
    assert np.all(1/rate(300) < expected)
