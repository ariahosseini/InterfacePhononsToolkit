"""Mixed and rough interfaces: profiles, random surfaces, and transmission in the limits where it is known"""

import numpy as np
import pytest

from util.interface_conductance import Crystal, plane_mesh
from util.mixed_interface import (
    alloy_profile,
    diffuse_limit,
    elastic_limit,
    interdiffusion_profile,
    mass_interface,
    mix,
    rough_height,
)


def test_profiles():
    """10 and 90 % at the ends of the width, no atoms gained, and the flat interface as the limit"""
    assert interdiffusion_profile([-4, 0, 4], 8.0) == pytest.approx([0.1, 0.5, 0.9])
    even = np.arange(-20, 20) + 0.5
    for profile in (interdiffusion_profile(even, 7.0), alloy_profile(even, 9.0)):
        assert profile + profile[::-1] == pytest.approx(np.ones(40))
    assert np.array_equal(interdiffusion_profile(even, 0), alloy_profile(even, 0))


def test_mix_keeps_the_concentration():
    """Each plane has its share of sites, also on average where the share is not a whole number of atoms"""
    plane = np.repeat(np.arange(3), 16)
    concentration = np.array([0.0, 0.3, 1.0])[plane]
    rng = np.random.default_rng(3)
    samples = np.array([mix(concentration, plane, rng) for _ in range(4000)])
    count = samples.reshape(4000, 3, 16).sum(axis=2)
    assert np.all(count[:, 0] == 0) and np.all(count[:, 2] == 16) and set(count[:, 1]) == {4, 5}
    assert count[:, 1].mean() == pytest.approx(4.8, abs=0.03)
    assert samples[:, 16:32].mean(axis=0) == pytest.approx(np.full(16, 0.3), abs=0.03)


def test_rough_height():
    """The rms height, the period of the cell and the Gaussian correlation function"""
    cell = np.array([[60.0, 0.0], [12.0, 70.0]])
    corner = np.stack(np.meshgrid(range(20), range(20), indexing='ij'), -1).reshape(-1, 2) / 20
    points, rng = corner @ cell, np.random.default_rng(5)
    height = np.array([rough_height(points, cell, 2.0, 6.0, rng) for _ in range(300)])
    assert (height ** 2).mean(axis=1) == pytest.approx(np.full(300, 4.0), rel=2e-3)
    assert height.mean(axis=1) == pytest.approx(np.zeros(300), abs=2e-3)
    moved = [rough_height(points + shift, cell, 2.0, 6.0, 7) for shift in ([0, 0], cell[0] - 3 * cell[1])]
    assert moved[0] == pytest.approx(moved[1])
    steps = np.arange(4)
    found = [np.mean(height * height.reshape(300, 20, 20)[:, (np.arange(20) + n) % 20].reshape(300, -1)) for n in steps]
    # The mean over the cell is 0, which takes pi * 6^2 / (area of the cell) off
    assert found == pytest.approx(4 * np.exp(-(steps * 60 / 20) ** 2 / 36), abs=0.2)


A, SPRING = 3.0, 1e26  # Lattice constant [angstrom] and spring constant for a mass of 1 [1/s^2]


def cubic():
    """Simple cubic crystal with springs to the 6 neighbors that also hold atoms in place sideways, one atom in a cell"""
    steps = np.vstack([np.zeros((1, 3)), np.eye(3), -np.eye(3)])
    blocks = np.array([6 * SPRING] + [-SPRING] * 6)[:, None, None] * np.eye(3)
    return Crystal(blocks, A * steps, steps[:, 2].astype(int))


def interface(cells, layers, upper, heavy=2.5):
    return mass_interface(cubic(), np.zeros((1, 3)), A * np.eye(2), cells, layers, upper, (1.0, heavy))


def flat(cells, layers):
    return np.repeat(np.arange(layers) >= layers // 2, cells ** 2)


def mean(one, omega, mesh):
    """Transmission and number of modes on both sides, averaged over the wave vectors"""
    return sum(weight * np.array([one.transmission(k, omega), one.modes(0, k, omega), one.modes(1, k, omega)])
               for k, weight in zip(*plane_mesh(one.supercell, mesh)))


def test_mass_interface():
    """A flat interface against the closed form for a chain with a step in the mass, for each in-plane wave vector"""
    cells, omega = 3, np.sqrt(SPRING) * np.linspace(0.3, 2.0, 7)
    one, k = interface(cells, 6, flat(cells, 6)), np.array([0.07, 0.13])
    expected = np.zeros(len(omega))
    for i in range(cells):
        for j in range(cells):
            q = k + 2 * np.pi / (cells * A) * np.array([i, j])
            side = 4 - 2 * np.cos(q * A).sum()
            cosines = np.array([1 - (mass * omega ** 2 / SPRING - side) / 2 for mass in (1.0, 2.5)])
            a, b = np.arccos(np.clip(cosines, -1, 1))
            travels = np.all(np.abs(cosines) < 1, axis=0)
            expected += 3 * np.where(travels, np.sin(a) * np.sin(b) / np.sin((a + b) / 2).clip(1e-9) ** 2, 0)
    assert one.transmission(k, omega) == pytest.approx(expected, abs=2e-3)
    with pytest.raises(ValueError):
        interface(cells, 6, np.roll(flat(cells, 6), 40))


def test_mixing_opens_and_closes_channels():
    """Long waves do not see the mixing, a thin mixed layer helps short ones, and a thick one is worse than a thin one"""
    cells, rng = 5, np.random.default_rng(2)
    omega = np.sqrt(SPRING) * np.array([0.1, 1.2, 1.5, 1.8])
    result = {}
    for thickness in (0, 2, 16):
        layers = thickness + 4
        height = np.repeat(np.arange(layers) - (layers - 1) / 2, cells ** 2)
        upper = mix(alloy_profile(height, thickness), np.repeat(np.arange(layers), cells ** 2), rng)
        result[thickness], *modes = mean(interface(cells, layers, upper), omega, 2)
    assert np.all(result[2] < elastic_limit(*modes) + 1e-3) and np.all(result[16] < elastic_limit(*modes) + 1e-3)
    assert result[2][1:].sum() > 1.05 * result[0][1:].sum()
    assert result[16][1:].sum() < 0.8 * result[2][1:].sum()
    one = np.zeros((2, 1))
    for n, upper in enumerate((flat(cells, 6), None)):
        if upper is None:
            height = np.repeat(np.arange(6) - 2.5, cells ** 2)
            upper = mix(alloy_profile(height, 2), height, rng)
        one[n] = interface(cells, 6, upper).transmission(np.zeros(2), omega[:1])
    assert one[0] == pytest.approx(3 * 0.949, abs=0.01)  # Impedances 1 and sqrt(2.5)
    assert one[1] == pytest.approx(one[0], abs=0.01)


def test_limits():
    lower, upper = np.array([4.0, 0.0, 3.0, 0.0]), np.array([4.0, 2.0, 6.0, 0.0])
    assert diffuse_limit(lower, upper) == pytest.approx([2.0, 0.0, 2.0, 0.0])
    assert np.all(diffuse_limit(lower, upper) <= elastic_limit(lower, upper))
