"""Packets localized in three directions, against the equation of motion, closed forms and interfacephonons.dynam.wavepacket"""

import warnings

import numpy as np
import pytest
from conftest import DATAFILES, W2_L, W2_T, A
from test_interface_conductance import A as STEP_A
from test_interface_conductance import exact, mass_step

from interfacephonons.dynam import wavepacket
from interfacephonons.wavepacket_3d import (
    crystal_from_files,
    packet_moments,
    packet_transmission,
    wavepacket_3d,
)

SILICON = 5.432  # Lattice constant [angstrom]
FILES = dict(path_to_mass_weighted_hessian=DATAFILES / 'Si-hessian-mass-weighted-hessian.d', num_atoms_unit_cell=2,
             central_unit_cell=14)


@pytest.fixture(scope='module')
def silicon():
    return crystal_from_files(path_to_atoms_positions=DATAFILES / 'data.Si-unwrapped', num_atoms=54, skip_lines=9,
                              **FILES)


@pytest.fixture
def cubic(cubic_files):
    return crystal_from_files(*cubic_files, 27, 1, 14, 0)


def test_plane_wave_across_is_the_old_packet(silicon, tmp_path):
    """With a width of 0 across q_o, in a box of one primitive cell across, along [001]"""
    crystal, basis = silicon
    layers = 120
    cell = SILICON / 2 * np.array([[1, -1, 0], [1, 1, 0], [0, 0, 2]])
    box = layers * SILICON
    number = round(0.3 * box / (2 * np.pi))
    new = wavepacket_3d(crystal, basis, [28.08] * 2, cell, [1, 1, layers], [0, 0, 2 * np.pi * number / box], (0.03, 0), 2,
                        np.zeros(3), time=0.7)
    atoms = np.column_stack([np.arange(1, 4 * layers + 1), np.ones(4 * layers), new['positions']])
    np.savetxt(tmp_path / 'atoms', atoms)
    old = wavepacket(path_to_atoms_positions=[DATAFILES / 'data.Si-unwrapped', tmp_path / 'atoms'], sigma=0.03,
                     num_atoms=[54, 4 * layers], amplitude=1e-3, lattice_parameter=SILICON, frq_mode=2, time=0.7e-12,
                     idx_ko=number, replication=[2, 1, layers], skip_lines=[9, 0],
                     box_length=box, **FILES)
    scale = np.abs(new['velocities']).max() / np.abs(old['velocity']).max()
    for key, name in (('displacements', 'wavepacket'), ('velocities', 'velocity')):
        assert new[key] == pytest.approx(scale * old[name].T, abs=1e-2 * np.abs(new[key]).max())


@pytest.mark.parametrize('band', [0, 2, 4])
def test_equation_of_motion(silicon, band):
    """The accelerations are the forces of the crystal, also with two masses, and velocities are time derivatives"""
    crystal, basis = silicon
    masses, count = np.array([28.0, 12.0]), 8
    primitive = SILICON / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    step = 1e-4

    def at(time):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # The box is small
            return wavepacket_3d(crystal, basis, masses, primitive, [count] * 3, [0.1, 0.2, 0.5], (0.2, 0.2), band,
                                 np.zeros(3), time=time)

    before, now, after = (at(0.3 + shift) for shift in (-step, 0, step))
    rate = (after['displacements'] - before['displacements']) / (2 * step)
    assert rate == pytest.approx(now['velocities'], abs=1e-4 * np.abs(rate).max())

    root = np.repeat(np.sqrt(masses), 3)
    u = now['displacements'].reshape(count, count, count, 6) * root  # By the third, second and first vector
    force = np.zeros_like(u)
    for block, vector in zip(crystal.blocks, crystal.vectors):
        n = np.round(vector @ np.linalg.inv(primitive)).astype(int)
        force -= np.roll(u, tuple(-n[::-1]), axis=(0, 1, 2)) @ block.T * 1e-24
    acceleration = (after['velocities'] - before['velocities']) / (2 * step)
    assert acceleration.reshape(-1, 6) * root == pytest.approx(force.reshape(-1, 6), abs=2e-3 * np.abs(force).max())


@pytest.mark.parametrize(('band', 'center'), [(2, [0, 0, 0.4]), (0, [0, 0, 0.4]), (2, [0.25, 0.1, 0.3])])
def test_path_and_spreading(silicon, band, center):
    """The packet starts at the right place and as narrow as its spectrum allows, and moves with the group velocity"""
    crystal, basis = silicon
    size, start, sigma, time = [24, 24, 40], np.array([65.0, 65.0, 60.0]), 0.05, 0.8
    energy, box = [], np.diag(size) * SILICON
    for t in (0, time):
        packet = wavepacket_3d(crystal, basis, [28.08] * 2, SILICON * np.eye(3), size, center, (sigma, sigma), band,
                               start, time=t)
        energy.append(np.sum(packet['velocities'] ** 2, axis=1))
    velocity, covariance = packet['waves'].group_velocity()
    before, narrow = packet_moments(packet['positions'], energy[0], box, start)
    after, wide = packet_moments(packet['positions'], energy[1], box, start + velocity * time)
    assert before == pytest.approx(start, abs=0.05)
    assert np.sqrt(np.diag(narrow)) == pytest.approx(np.full(3, 1 / (np.sqrt(2) * sigma)), rel=0.1)
    assert (after - before) / time == pytest.approx(velocity, abs=0.01 * np.linalg.norm(velocity))
    assert np.diag(wide) == pytest.approx(np.diag(narrow + covariance * time ** 2), rel=0.05)


def test_group_velocity_of_a_simple_cubic_crystal(cubic):
    """In closed form, at a wave vector where energy and phase travel in different directions"""
    crystal, basis = cubic
    q = np.array([0.2, 0.35, 0.6])
    packet = wavepacket_3d(crystal, basis, [1.0], A * np.eye(3), [40, 40, 40], q, (0.06, 0.06), 2, np.zeros(3))
    waves = packet['waves']
    middle = np.argmin(np.linalg.norm(waves.points - q, axis=1))
    k = waves.points[middle]
    spring = np.array([W2_T, W2_T, W2_L])  # Band 2 moves along z
    omega = 2 * np.sqrt(np.sum(spring * np.sin(k * A / 2) ** 2))
    assert waves.frequency[middle, 0] == pytest.approx(omega)
    assert waves.velocity[middle, 0] == pytest.approx(1e-12 * A * spring * np.sin(k * A) / omega)


def test_linear_polarization_along_a_degenerate_axis(silicon):
    """Transverse waves along [001] need both bands. The motion at the center is along x, as in the band at q_o"""
    crystal, basis = silicon
    start = np.array([65.0, 65.0, 65.0])
    packet = wavepacket_3d(crystal, basis, [28.08] * 2, SILICON * np.eye(3), [24, 24, 24], [0, 0, 0.4], (0.05, 0.05), 0,
                           start)
    assert packet['waves'].frequency.shape[1] == 2
    share = np.sum(packet['velocities'] ** 2, axis=0) / np.sum(packet['velocities'] ** 2)
    assert share[0] > 0.94
    assert np.abs(packet['displacements']).max() == pytest.approx(1e-3)


def test_warnings_and_errors(silicon):
    crystal, basis = silicon
    arguments = dict(crystal=crystal, basis=basis, masses=[28.08] * 2, start=np.zeros(3), max_displacement=1e-3)
    with pytest.warns(RuntimeWarning, match='overlaps with its periodic images'):
        wavepacket_3d(cell=SILICON * np.eye(3), replication=[4, 24, 24], wave_vector=[0, 0, 0.4], sigma=(0.05, 0.05),
                      band=2, **arguments)
    with pytest.warns(RuntimeWarning, match='another band'):  # The transverse bands touch at an angle of 3 degrees
        wavepacket_3d(cell=SILICON * np.eye(3), replication=[24] * 3, wave_vector=[0.02, 0, 0.4], sigma=(0.05, 0.05),
                      band=0, **arguments)
    with pytest.raises(ValueError, match='cannot be q = 0'):
        wavepacket_3d(cell=SILICON * np.eye(3), replication=[4] * 3, wave_vector=[0, 0, 0], sigma=(0.05, 0.05), band=2,
                      **arguments)
    with pytest.raises(ValueError, match='not a cell of the lattice'):
        wavepacket_3d(cell=1.1 * SILICON * np.eye(3), replication=[24] * 3, wave_vector=[0, 0, 0.4],
                      sigma=(0.05, 0.05), band=2, **arguments)


@pytest.mark.parametrize('direction', [1, -1])
def test_transmission_of_a_packet(direction):
    """Step in mass between two simple cubic crystals, at an angle: the mean of the closed form over the packet"""
    interface = mass_step(1)
    crystal = interface.crystals[0 if direction > 0 else 1]
    mass, q = (1.0, 2.0)[direction < 0], np.array([0.25, 0.1, direction * 0.45])
    packet = wavepacket_3d(crystal, np.zeros((1, 3)), [mass], STEP_A * np.eye(3), [36] * 3, q, (0.07, 0.07), 2, np.zeros(3))
    waves = packet['waves']
    value, _ = packet_transmission(interface, waves, np.zeros((1, 3)), STEP_A, direction)
    single = [exact(omega, k)[0] / 3 for omega, k in zip(waves.frequency[:, 0], waves.points[:, :2])]
    energy = waves.energy().sum(axis=1)  # All three bands of this crystal coincide
    assert value == pytest.approx(energy @ single, abs=2e-3)
    assert 0.2 < value < 0.9
    # Turned around, no wave of the packet arrives
    assert packet_transmission(interface, waves, np.zeros((1, 3)), STEP_A, -direction)[0] < 1e-6


def test_atoms_are_exactly_on_the_lattice(silicon):
    """The vectors in the file are off by 1e-5 angstrom. The atoms must not be, or they swing as much as a packet does"""
    crystal, basis = silicon
    packet = wavepacket_3d(crystal, basis, [28.08] * 2, SILICON * np.eye(3), [24] * 3, [0, 0, 0.4], (0.05, 0.05), 2,
                           np.zeros(3))
    quarters = 4 * packet['positions'] / SILICON
    assert len(np.unique(np.round(quarters), axis=0)) == 8 * 24 ** 3
    assert quarters == pytest.approx(np.round(quarters), abs=1e-9)
