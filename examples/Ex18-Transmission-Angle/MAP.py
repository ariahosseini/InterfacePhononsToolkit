"""
Transmission of every phonon that arrives at an interface, against its frequency and angle

usage: MAP.py <case> [processes]        in the folder with the files of INTERFACE.py of Example 8

Writes four tables. The side is 0 for phonons from silicon and 1 for the other crystal. The group is 0 for the two
transverse acoustic bands, 1 for the longitudinal acoustic band and 2 for the optical bands, counted from below at each
wave vector.

angles.<case>.csv.gz    side, group, frequency [THz], angle of the energy to the normal [degrees, middle of the interval],
                        modes that arrive [1/nm^2], their mean transmission, and the part of it that keeps the in-plane
                        wave vector
plane.<case>.npz        maps over the in-plane wave vectors of the small cell at a few frequencies, as whole percents, 255
                        where no phonon arrives. The keys are <side>-<group>-<frequency in THz>. If several phonons of a
                        group have the same in-plane wave vector, the map has their mean
elastic.<case>.csv      limit of long waves from elasticity: side, wave (0 transverse, moving along the interface, 1 the
                        other transverse one, 2 longitudinal), angle of the wave vector and of the energy to the normal
                        [degrees], transmission, for wave vectors in a mirror plane of both crystals
long.<case>.csv         the same for a few waves of 0.05 THz, from the Green's function
"""

import sys
from functools import partial
from multiprocessing import Pool

import numpy as np
from CRYSTALS import SYSTEMS
from INTERFACE import load

from interfacephonons.transmission_angle import (
    angle_average,
    elastic_constants,
    elastic_transmission,
    incident_waves,
    wave_vector_range,
    waves_at,
)

THZ = 2e12 * np.pi
EDGES = np.arange(0, 91, 5.0)  # [degrees]
# Mesh of the supercell below 5 THz, where few phonons have a small angle, and above it, distance of the frequencies [THz]
# of the angles, and mesh of the maps. A Si/SiC supercell has 4 x 4 cells of silicon, so its mesh is 4 times finer in the
# zone of silicon
SETUP = {'ge': dict(mesh=(80, 50), step=0.2, plane=100), 'sic': dict(mesh=(20, 12), step=0.4, plane=30)}
TOP = 16.8  # Above all frequencies of silicon [THz]
PLANES = {'ge': (1, 2, 3, 4, 6), 'sic': (2, 4, 6, 9, 12)}  # [THz]
_shared = {}


def groups(band):
    return np.digitize(band, [2, 3])


def start(case):
    """Load the interface once in each process"""
    _shared['interface'] = load(case, 0)[0]


def angles(meshes, item):
    """Rows of angles.csv.gz for one frequency, and share of the phonons whose energy is lost by more than 1 %"""
    frequency, share, seed = item
    interface = _shared['interface']
    waves = incident_waves(interface, frequency * THZ, meshes[int(frequency > 5)], share, rng=seed)
    rows = []
    for side in (0, 1):
        for group in (0, 1, 2):
            own = waves.select((waves.side == side) & (groups(waves.band) == group))
            mean, modes = angle_average(own, EDGES)
            kept = angle_average(own, EDGES, own.refracted)[0]
            rows += [(side, group, frequency, angle, 100 * number / interface.area, value, part)
                     for angle, number, value, part in zip((EDGES[1:] + EDGES[:-1]) / 2, modes, mean, kept) if number]
    return rows, np.sum(waves.weight * (waves.error > 0.01)) / max(waves.weight.sum(), 1e-12)


def plane(cells, mesh, frequency):
    """Maps for one frequency, on the mesh of the small cell of each crystal"""
    interface = _shared['interface']
    waves = incident_waves(interface, frequency * THZ, mesh, 1.0)
    result = {}
    for side in (0, 1):
        size = mesh * cells[side]
        small = interface.supercell / cells[side]
        fraction = waves.wave_vector[:, :2] @ small.T / (2 * np.pi)
        x, y = np.floor((fraction - np.floor(fraction + 0.5) + 0.5) * size + 1e-6).astype(int).T % size
        for group in (0, 1, 2):
            own = (waves.side == side) & (groups(waves.band) == group)
            total, number = np.zeros((2, size, size))
            np.add.at(total, (x[own], y[own]), waves.transmission[own])
            np.add.at(number, (x[own], y[own]), 1)
            mean = np.divide(100 * total, number, out=np.full((size, size), 255.0), where=number > 0)
            if own.any():
                result[f'{side}-{group}-{frequency:g}'] = np.round(mean).astype(np.uint8)
    return result


def long_waves(interface, system, direction, frequency=0.05):

    """
    Rows of elastic.csv and of long.csv

    The wave vectors are in a mirror plane of both crystals, so one transverse wave moves across it and is not converted
    """

    setup, rows, points, solids = SYSTEMS[system], [], [], []
    for (_, kinds), crystal in zip(setup['crystals'], interface.crystals):
        masses = np.array(setup['masses'])[np.array(kinds) - 1]
        solids.append(elastic_constants(crystal, masses)[:2])
    phi = 90.0 if direction == '111' else 0.0
    turn = np.radians(phi)
    for side in (0, 1):
        stiffness, density = zip(solids[side], solids[1 - side])
        # The upper crystal sends its waves down. Elasticity does not change under inversion, so the wave -k from above is
        # the wave k from below, with the crystals exchanged
        for theta in np.arange(0, 90, 0.5):
            tilt = np.radians(theta)
            n = np.array([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt)])
            squared, vectors = np.linalg.eigh(np.einsum('ijkm,j,m->ik', stiffness[0], n, n) / density[0])
            across = np.abs(np.array([-np.sin(turn), np.cos(turn), 0]) @ vectors)
            for wave, band in enumerate((np.argmax(across[:2]), np.argmin(across[:2]), 2)):
                value, angle = elastic_transmission(stiffness, density, [theta], phi, band)
                if np.isnan(value[0]):
                    continue
                rows.append((side, wave, theta, angle[0], value[0]))
                if theta % 8 == 0:
                    sign = 1 - 2 * side
                    k = sign * n * frequency * THZ / np.sqrt(squared[band]) * 1e-10
                    waves = waves_at(interface, k[:2], frequency * THZ)
                    waves = waves.select(waves.side == side)
                    away = np.linalg.norm(waves.wave_vector - k, axis=1)
                    if away.min() > 0.01 * np.linalg.norm(k):  # Too close to grazing: dispersion already ends the wave
                        continue
                    nearest = np.flatnonzero(away < away.min() + 1e-7)
                    points.append((side, wave, theta, waves.angle[nearest[0]], waves.transmission[nearest].mean()))
    return rows, points


def write_long_waves(case, interface):
    for name, rows in zip(('elastic', 'long'), long_waves(interface, *case.split('-')[:2])):
        np.savetxt(f'{name}.{case}.csv', rows, delimiter=',', comments='', fmt=('%d', '%d', '%.1f', '%.3f', '%.4f'),
                   header='side,wave,angle_of_wave_vector,angle,transmission')


def main(case, processes=4):

    system, setup = case.split('-')[0], SETUP[case.split('-')[0]]
    start(case)
    interface = _shared['interface']
    frequency = np.arange(setup['step'] / 2, TOP, setup['step'])
    share = wave_vector_range(interface, frequency * THZ)
    with Pool(processes, start, (case,)) as pool:
        found = pool.map(partial(angles, setup['mesh']), list(zip(frequency, share, range(len(frequency)))), 1)
        maps = pool.map(partial(plane, SYSTEMS[system]['cells'], setup['plane']), PLANES[system], 1)
    print(case, 'phonons that lose or gain more than 1 % of their energy, at most', max(lost for _, lost in found))
    np.savetxt(f'angles.{case}.csv.gz', [row for rows, _ in found for row in rows], delimiter=',', comments='',
               fmt=('%d', '%d', '%.2f', '%.1f', '%.6f', '%.4f', '%.4f'),
               header='side,group,frequency_THz,angle,modes_1/nm2,transmission,refracted')
    np.savez_compressed(f'plane.{case}.npz', **{key: value for part in maps for key, value in part.items()})
    write_long_waves(case, interface)


if __name__ == '__main__':
    main(sys.argv[1], *(int(number) for number in sys.argv[2:]))
