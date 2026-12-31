"""Transmission against the angle, against closed forms for a cubic lattice and for elastic solids"""

import numpy as np
import pytest
from test_interface_conductance import SPRING, A, exact, mass_step

from interfacephonons.mismatch_models import acoustic_mismatch
from interfacephonons.transmission_angle import (
    angle_average,
    elastic_constants,
    elastic_transmission,
    incident_waves,
    wave_vector_range,
    waves_at,
)

UNIT = np.sqrt(SPRING)


def isotropic(longitudinal, transverse, density):
    """C_ijkl of an isotropic solid [Pa] from its speeds of sound [m/s]"""
    shear, unit = density * transverse ** 2, np.eye(3)
    first = density * longitudinal ** 2 - 2 * shear
    return (first * np.einsum('ij,km->ijkm', unit, unit)
            + shear * (np.einsum('ik,jm->ijkm', unit, unit) + np.einsum('im,jk->ijkm', unit, unit)))


@pytest.mark.parametrize('cells', [1, 2])
def test_waves_of_a_cubic_lattice(cells):
    """Every wave of the lattice with equal springs has the transmission and the group velocity of the closed form"""
    interface = mass_step(cells)
    wave_vector, omega = np.array([0.23, 0.11]), 1.1
    waves = waves_at(interface, wave_vector / cells, omega * UNIT)
    assert len(waves.side) and waves.error.max() < 1e-4
    for side, mass in ((0, 1.0), (1, 2.0)):
        own = waves.select(waves.side == side)
        speed = SPRING * A * np.sin(own.wave_vector * A) / (mass * omega * UNIT) * 1e-12
        assert own.velocity == pytest.approx(speed, abs=1e-3)
        assert own.angle == pytest.approx(np.degrees(np.arctan2(np.hypot(*speed[:, :2].T), abs(speed[:, 2]))), abs=1e-2)
        value = [exact(np.array([omega * UNIT]), k[:2])[0][0] / 3 for k in own.wave_vector]
        assert own.transmission == pytest.approx(np.array(value), abs=1e-3)
        assert own.refracted == pytest.approx(own.transmission, abs=1e-6)  # Nothing in this interface can diffract


def test_bands_that_touch_have_their_own_number():
    """The three bands of this lattice are the same, and the motion of two of them is across the wave vector"""
    waves = waves_at(mass_step(1), np.zeros(2), 0.3 * UNIT)
    for side in (0, 1):
        own = waves.select(waves.side == side)
        assert sorted(own.band) == [0, 1, 2]
        assert own.longitudinal.sum() == pytest.approx(1)


def test_angles_add_up_to_the_conductance():
    """Averages over the angles, with the modes in each interval, give back the transmission of the Caroli formula"""
    interface, omega = mass_step(1), 1.3 * UNIT
    waves = incident_waves(interface, omega, 6, share=1.0)
    fraction = (np.arange(6) + 0.5) / 6 - 0.5
    points = np.stack(np.meshgrid(fraction, fraction), -1).reshape(-1, 2) * 2 * np.pi / A
    expected = np.mean([interface.transmission(point, np.array([omega]))[0] for point in points])
    for side in (0, 1):
        average, modes = angle_average(waves.select(waves.side == side), np.arange(0, 91, 10))
        assert np.nansum(average * modes) == pytest.approx(expected, abs=1e-3)


def test_range_holds_long_waves():
    """The waves of one speed fill a disk: 3 pi (omega / speed)^2 / (zone area) modes"""
    interface, omega = mass_step(4), 0.05 * UNIT
    waves = incident_waves(interface, omega, 16)
    for side, mass in ((0, 1.0), (1, 2.0)):
        expected = 3 * np.pi * mass * 0.05 ** 2 / (2 * np.pi / 4) ** 2
        assert waves.weight[waves.side == side].sum() == pytest.approx(expected, rel=0.1)


def test_range_holds_all_waves():
    """Waves fill a part of the zone, and none is outside of it"""
    interface, omega = mass_step(1), 0.3 * UNIT
    share = float(wave_vector_range(interface, omega))
    radius = 2 * np.arcsin(np.sqrt(2.0) * 0.3 / 2) / (np.pi)  # Along x in the heavy crystal, as part of the zone
    assert radius <= share < radius + 0.1
    part = incident_waves(interface, omega, 24, rng=1)
    whole = incident_waves(interface, omega, 60, share=1.0, rng=1)
    assert part.weight.sum() == pytest.approx(whole.weight.sum(), rel=0.05)
    assert wave_vector_range(interface, np.array([1.9, 3.0]) * UNIT) == pytest.approx(1)


def test_elastic_constants_of_a_cubic_lattice():
    """Equal springs for all directions of motion: three waves with the speed a sqrt(K / m) along every axis"""
    crystal = mass_step(1).crystals[0]
    stiffness, density, _ = elastic_constants(crystal, [1.0])
    for direction in np.eye(3):
        squared = np.linalg.eigvalsh(np.einsum('ijkm,j,m->ik', stiffness, direction, direction) / density)
        assert np.sqrt(squared) == pytest.approx(A * 1e-10 * UNIT, rel=1e-3)
    assert density == pytest.approx(1.66053907e-27 / (A * 1e-10) ** 3)


def test_elastic_waves_across():
    """Waves that move along the interface are not converted: 4 a b / (a + b)^2 with a = density speed^2 / speed cos"""
    speeds, density = (6000.0, 3000.0), np.array([2000.0, 5000.0])
    solids = [isotropic(9000.0, speeds[0], density[0]), isotropic(5000.0, speeds[1], density[1])]
    theta = np.array([0.0, 20, 40, 60, 80])
    out = np.arcsin(np.sin(np.radians(theta)) * speeds[1] / speeds[0])
    a, b = density[0] * speeds[0] * np.cos(np.radians(theta)), density[1] * speeds[1] * np.cos(out)
    # Of the two transverse waves, any mix is a wave. The mean of a pair does not depend on the choice
    both = [elastic_transmission(solids, density, theta, 30.0, band)[0] for band in (0, 1)]
    vertical = 2 * np.mean(both, axis=0) - 4 * a * b / (a + b) ** 2
    assert np.all((vertical > 0) & (vertical < 1))
    assert both[0][0] == pytest.approx(4 * a[0] * b[0] / (a[0] + b[0]) ** 2)
    # At a right angle the longitudinal wave is not converted either, and follows the acoustic mismatch model
    value, angle = elastic_transmission(solids, density, [0.0, 50.0], 0.0, 2)
    expected = acoustic_mismatch(np.array([9000.0, 5000.0]), density)['transmission_coeff'][-1]
    assert value[0] == pytest.approx(expected)
    assert angle == pytest.approx([0, 50])


def test_total_reflection():
    """Beyond the critical angle of the fastest wave that it can turn into, nothing passes"""
    solids, density = [isotropic(5000.0, 3000.0, 5000.0), isotropic(9000.0, 6000.0, 2000.0)], np.array([5000.0, 2000.0])
    assert elastic_transmission(solids, density, [31.0, 60.0], 0.0, 0)[0] == pytest.approx(0, abs=1e-9)
    assert np.all(elastic_transmission(solids, density, [5.0, 15.0], 0.0, 0)[0] > 0.5)


def test_reciprocity_and_identical_solids():
    solid = isotropic(9000.0, 6000.0, 2000.0)
    for band in range(3):
        assert elastic_transmission([solid, solid], np.full(2, 2000.0), [0.0, 35, 80], 20.0, band)[0] == pytest.approx(1)


@pytest.mark.parametrize('direction', [0, 1])
def test_long_waves_are_elastic(direction):
    """The Green's function of the lattice goes to the elastic limit at any angle"""
    interface = mass_step(1)
    solids = [elastic_constants(crystal, [mass])[:2] for crystal, mass in zip(interface.crystals, (1.0, 2.0))]
    if direction:
        solids = solids[::-1]
    stiffness, density = zip(*solids)
    speed, omega = A * UNIT / np.sqrt((1.0, 2.0)[direction]), 0.01 * UNIT
    theta = np.array([10.0, 30.0, 40.0])
    expected, _ = elastic_transmission(stiffness, density, theta, 25.0, 2)
    for tilt, value in zip(np.radians(theta), expected):
        k = omega / speed * np.sin(tilt) * np.array([np.cos(np.radians(25)), np.sin(np.radians(25))])
        waves = waves_at(interface, k, omega)
        assert waves.transmission[waves.side == direction] == pytest.approx(value, abs=1e-3)
