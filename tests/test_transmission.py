"""A chain of atoms with equal springs and two masses, for which the transmission is known in closed form"""

import numpy as np
import pytest

from interfacephonons import transmission as tr

A = 3.0  # Spacing [angstrom]
SPRINGS = np.array([4.0, 4.0, 9.0]) * 0.1  # x, y, z [eV/angstrom^2]
UNIT = 1.602176634e-19 / 1e-20 / 1.66053907e-27  # eV/angstrom^2 over g/mol [1/s^2]
LIGHT, HEAVY = 28.0, 72.0


def chain(num_light, num_heavy):
    """Mass weighted hessian [1/s^2], positions and masses of a chain along z with free ends"""
    masses = np.repeat([LIGHT, HEAVY], [num_light, num_heavy])
    count = len(masses)
    springs = np.diag(np.ones(count - 1), 1) + np.diag(np.ones(count - 1), -1)
    springs -= np.diag(springs.sum(axis=1))
    springs = springs / np.sqrt(np.outer(masses, masses)) * UNIT
    return np.kron(springs, np.diag(SPRINGS)), A * np.arange(count)[:, None] * [0, 0, 1], masses


def exact(omega, spring):
    """
    From the matching of 1 + r = t and exp(i a) + r exp(-i a) = t exp(i b), where a and b are the wave vectors times A
    """
    a, b = (2 * np.arcsin(np.clip(omega / 2 / np.sqrt(spring * UNIT / mass), 0, 1)) for mass in (LIGHT, HEAVY))
    with np.errstate(invalid='ignore'):  # 0 / 0 at q = 0
        return np.sin(a) * np.sin(b) / np.sin((a + b) / 2) ** 2


@pytest.mark.parametrize('atoms_per_layer', [1, 2])  # With 2, the bands are folded
@pytest.mark.parametrize('upwards', [True, False])
def test_green_function_of_a_mass_step(atoms_per_layer, upwards):
    hessian, positions, _ = chain(12, 12)
    layers = 24 // atoms_per_layer
    source, drain = (2, layers - 3) if upwards else (layers - 3, 2)
    frequency, vectors, _ = tr.layer_bands(hessian, positions, atoms_per_layer, source, 41)
    found = 0
    for band, omega in enumerate(frequency):
        shares = np.sum(np.abs(vectors[band].reshape(atoms_per_layer, 3, -1)) ** 2, axis=0)
        spring = SPRINGS[np.argmax(shares[:, 20])]
        result = tr.green_transmission(hessian, atoms_per_layer, source, drain, omega, vectors[band])
        inner = slice(1, -1)  # Without the ends, where the waves stop
        assert result[inner] == pytest.approx(exact(omega, spring)[inner], abs=1e-3)
        found += np.sum(result[inner] > 0.5)
    assert found > 20


def evolve(hessian, displacements, velocities, masses, time):
    """Exact harmonic motion, in angstrom and angstrom/ps"""
    omega2, modes = np.linalg.eigh(-hessian * 1e-24)
    omega = np.sqrt(np.clip(omega2, 1e-12, None))
    weight = np.sqrt(np.repeat(masses, 3))
    u, v = (modes.T @ (x.ravel() * weight) for x in (displacements, velocities))
    cos, sin = np.cos(omega * time), np.sin(omega * time)
    return tuple((modes @ x / weight).reshape(-1, 3) for x in (u * cos + v / omega * sin, v * cos - u * omega * sin))


@pytest.mark.parametrize('band', [0, 2])
@pytest.mark.parametrize('upwards', [True, False])
def test_spectrum_from_one_packet(band, upwards):
    hessian, positions, masses = chain(250, 250)
    heights, direction = positions[:, 2], 1 if upwards else -1
    sides = [slice(0, 250), slice(250, 500)]
    bands = [tr.layer_bands(hessian, positions, 1, layer, 1001) for layer in (100, 400)]
    if not upwards:
        sides, bands = sides[::-1], bands[::-1]
    here, there = sides
    frequency, vectors, q = bands[0]
    start = A * (250 - 60 * direction)
    u, v = np.zeros((2, 500, 3))
    u[here], v[here] = tr.layer_packet(frequency[band], vectors[band], q, heights[here], masses[here][:1], 0.35, 0.09,
                                       start, direction, max_displacement=1e-3)
    assert np.abs(u).max() == pytest.approx(1e-3)

    def energies(u, v):
        return [tr.mode_energy(u[side], v[side], masses[side][:1], heights[side], *modes)
                for side, modes in zip(sides, bands)]

    def total(energy):  # Trapezoidal rule over +q and -q
        return np.sum(energy[..., 1:] + energy[..., :-1]) / 2 * q[1]

    before = energies(u, v)
    weighted = u.ravel() * np.sqrt(np.repeat(masses, 3))
    mechanical = (np.sum(masses[:, None] * v ** 2) - weighted @ hessian @ weighted * 1e-24) / 2 * tr.EV
    assert total(before[0]) == pytest.approx(mechanical, rel=1e-3)

    speed = np.gradient(frequency[band], q)[np.argmin(np.abs(q - 0.35))] * 1e-12
    u, v = evolve(hessian, u, v, masses, (600 if upwards else 450) / speed)
    after = energies(u, v)
    omega = np.linspace(0.3, 0.9, 13) * min(modes[0][band].max() for modes in bands)
    incoming, reflected = (tr.energy_spectrum(e[0], frequency, q, omega, d).sum(axis=0)
                           for e, d in ((before, direction), (after, -direction)))
    outgoing = tr.energy_spectrum(after[1], bands[1][0], q, omega, direction)
    strong = incoming > 1e-2 * incoming.max()
    assert strong.sum() > 5
    expected = exact(omega, SPRINGS[band])[strong]
    assert (outgoing.sum(axis=0) / incoming)[strong] == pytest.approx(expected, abs=3e-3)
    assert (reflected / incoming)[strong] == pytest.approx(1 - expected, abs=3e-3)
    assert np.delete(outgoing, band, axis=0).max() < 1e-6 * outgoing.max()


def test_wrong_input_is_refused():
    hessian, positions, masses = chain(6, 6)
    with pytest.raises(ValueError, match='both sides'):
        tr.layer_bands(hessian, positions, 1, 0)
    with pytest.raises(ValueError, match='same layer'):
        tr.green_transmission(hessian, 1, 3, 3, np.ones(3), np.ones((3, 3)))
    frequency, vectors, q = tr.layer_bands(hessian, positions, 1, 2, 5)
    with pytest.raises(ValueError, match='repeats'):
        tr.layer_packet(frequency[2], vectors[2], q, positions[:, 2], masses[:1], 0.5, 0.1, 0)
    with pytest.raises(ValueError, match='too far apart'):
        tr.mode_energy(0 * positions, 0 * positions, masses[:1], positions[:, 2], frequency, vectors, q)
    far = hessian.copy()
    far[6:9, 12:15] = far[12:15, 6:9] = 0.1 * hessian[6:9, 9:12]
    with pytest.raises(ValueError, match='not neighbours'):
        tr.layer_bands(far, positions, 1, 2)
