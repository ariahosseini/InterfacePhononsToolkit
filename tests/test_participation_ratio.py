"""Participation ratio against modes that are known in closed form"""

import numpy as np
import pytest
from conftest import DATAFILES, simple_cubic

from interfacephonons.participation_ratio import (
    atomic_participation_ratio,
    atomic_share,
    local_sum,
    normal_modes,
    participation_ratio,
)


def chain(masses, spring=1.0):
    """Mass weighted hessian of a periodic chain, the same for the motion along x, y and z"""
    n = len(masses)
    force = spring * (np.roll(np.eye(n), 1, axis=0) + np.roll(np.eye(n), -1, axis=0) - 2 * np.eye(n))
    return np.kron(force / np.sqrt(np.outer(masses, masses)), np.eye(3))


def test_every_mode_of_a_perfect_crystal_is_extended():
    """All atoms of diamond Si are equivalent, so the share is 1/N. A single mixture of degenerate modes is not even"""
    hessian = np.loadtxt(DATAFILES / 'Si-hessian-mass-weighted-hessian.d')
    frequency, vectors = normal_modes(hessian)
    assert participation_ratio(atomic_share(frequency, vectors)) == pytest.approx(np.ones(162), abs=1e-4)
    assert participation_ratio(atomic_share(frequency, vectors, tolerance=0)).min() < 0.6


def test_result_does_not_depend_on_the_mixture_of_degenerate_modes():
    frequency, vectors = normal_modes(simple_cubic(3)[0])
    rng, mixed = np.random.default_rng(0), vectors.copy()
    for value in np.unique(np.round(frequency / 1e9)):
        same = np.flatnonzero(np.round(frequency / 1e9) == value)
        mixed[:, same] = vectors[:, same] @ np.linalg.qr(rng.normal(size=(len(same),) * 2))[0]
    assert atomic_share(frequency, mixed) == pytest.approx(atomic_share(frequency, vectors), abs=1e-10)


def test_standing_wave_and_single_atom():
    phase = 2 * np.pi * np.arange(12) / 12
    vectors = np.zeros((36, 2))
    vectors[::3, 0] = np.sin(phase) / np.sqrt(6)
    vectors[3, 1] = 1
    ratio = participation_ratio(atomic_share([1e12, 2e12], vectors))
    assert ratio == pytest.approx([2 / 3, 1 / 12])


@pytest.mark.parametrize('light', [0.4, 0.8])
def test_mode_localized_at_a_light_atom(light):
    """
    One atom of mass M' < M in a chain has a mode above the band, u_n = (-r)^|n| with r = (1 - eps) / (1 + eps),
    eps = 1 - M' / M and omega^2 = 4 K / M / (1 - eps^2)
    """
    masses = np.ones(101)
    masses[50] = light
    eps = 1 - light
    frequency, vectors = normal_modes(chain(masses, 1e26))
    assert frequency[-1] ** 2 == pytest.approx(4e26 / (1 - eps ** 2))

    share = atomic_share(frequency, vectors, masses)
    u2 = ((1 - eps) / (1 + eps)) ** (2 * np.abs(np.arange(101) - 50))
    assert share[:, -1] == pytest.approx(u2 / u2.sum(), abs=1e-6)
    assert participation_ratio(share)[-1] == pytest.approx(u2.sum() ** 2 / (101 * (u2 ** 2).sum()))
    energy = atomic_share(frequency, vectors)
    assert energy[:, -1] == pytest.approx(masses * u2 / (masses * u2).sum(), abs=1e-6)


def test_weights_of_a_uniform_translation():
    """All atoms move by the same amount, but the heavy ones hold more of the energy"""
    masses = np.tile([1.0, 3.0], 5)
    frequency, vectors = normal_modes(chain(masses, 1e26))
    assert participation_ratio(atomic_share(frequency, vectors, masses, tolerance=1e9))[0] == pytest.approx(1)
    energy = participation_ratio(atomic_share(frequency, vectors, tolerance=1e9))
    assert energy[0] == pytest.approx((1 + 3) ** 2 / (2 * (1 + 9)))


def test_atomic_and_local_participation_ratio():
    masses = np.random.default_rng(1).uniform(1, 3, 20)
    frequency, vectors = normal_modes(chain(masses, 1e26))
    share = atomic_share(frequency, vectors, masses)
    atomic = atomic_participation_ratio(share)

    weight = (vectors.reshape(20, 3, 60) ** 2).sum(axis=1)
    weight = (weight.reshape(20, 20, 3).mean(axis=2) / masses[:, None])  # The three directions are degenerate
    assert atomic[:, ::3] == pytest.approx(weight / np.sqrt(20 * (weight ** 2).sum(axis=0)))  # As printed

    assert atomic.sum(axis=0) ** 2 == pytest.approx(participation_ratio(share))
    region = np.arange(20) // 8
    local = local_sum(atomic, region, 4)
    assert local.shape == (4, 60)
    assert local[1] == pytest.approx(atomic[8:16].sum(axis=0))
    assert local[3] == pytest.approx(np.zeros(60))
    assert local.sum(axis=0) ** 2 == pytest.approx(participation_ratio(share))


def test_unstable_modes_are_negative():
    frequency, _ = normal_modes(np.diag([1e24, -4e24, -9e24]))
    assert frequency == pytest.approx([-1e12, 2e12, 3e12])


def test_errors():
    vectors = np.eye(6)
    with pytest.raises(ValueError, match='ascending'):
        atomic_share([2, 1, 3, 4, 5, 6], vectors)
    with pytest.raises(ValueError, match='do not fit'):
        atomic_share([1, 2], vectors)
    with pytest.raises(ValueError, match='masses'):
        atomic_share(np.arange(6), vectors, masses=[1.0])
    with pytest.raises(ValueError, match='region'):
        local_sum(np.ones((2, 6)), [0])
