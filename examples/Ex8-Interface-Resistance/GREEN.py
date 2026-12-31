"""
Transmission of an interface from the Green's function: single modes at normal incidence and all modes together

usage: GREEN.py <case> <0|1> [mesh]        in the folder with the files of INTERFACE.py

Writes modes.<case>-<0|1>.csv with the columns side of the source (0 silicon, 1 the other crystal), band (0 and 1
transverse along x and y, 2 longitudinal), frequency [THz], wave vector [1/nm] and transmission, for waves along the
normal. Writes total.<case>-<0|1>.csv with the average over a mesh x mesh grid of in-plane wave vectors of the
transmission of all modes and of the number of modes of perfect silicon and of the other crystal, all per nm^2, against
the frequency [THz].
"""

import sys
from pathlib import Path

import numpy as np
from CRYSTALS import SYSTEMS
from INTERFACE import contact_wave, load

from interfacephonons.interface_conductance import plane_mesh

THZ = 2e12 * np.pi
MESH, STEP = {'ge': 24, 'sic': 4}, {'ge': 0.1, 'sic': 0.2}  # In-plane mesh and distance of the frequencies [THz]


def normal(interface, bands, system, direction, which, every=4):
    """Rows of modes.csv, up to the frequency where a band turns back"""
    rows = []
    for position in (0, 1):
        side = position if which == 0 else 1 - position
        cells = SYSTEMS[system]['cells'][side]
        for band in range(3):
            frequency, waves, phase = contact_wave(band, bands[position], direction, cells)
            top = np.argmax(frequency)
            pick = np.arange(every, max(top, every + 1), every)
            waves, phase, way = (waves, phase, 1) if position == 0 else (waves.conj(), -phase, -1)
            values = interface.mode_transmission(frequency[pick], waves[:, pick], phase[pick], way)
            rows += [(side, band, frequency[i] / THZ, 10 * bands[position][2][i], value)
                     for i, value in zip(pick, values)]
    return np.array(rows)


def total(interface, which, mesh, step):
    """Rows of total.csv, over all frequencies of both crystals"""
    top = max(crystal_top(crystal) for crystal in interface.crystals)
    omega = THZ * np.arange(step / 2, top / THZ + 1, step)
    points, weights = plane_mesh(interface.supercell, mesh)
    result = np.zeros((3, len(omega)))
    for point, weight in zip(points, weights):
        lower, upper = (interface.modes(side, point, omega) for side in (0, 1))
        both = np.minimum(lower, upper) > 1e-3
        value = np.zeros(len(omega))
        if both.any():
            value[both] = interface.transmission(point, omega[both])
        result += weight * np.array([value, *((lower, upper) if which == 0 else (upper, lower))])
    return np.column_stack([omega / THZ, *(100 * result / interface.area)])


def crystal_top(crystal, number=500):
    """Highest frequency of a crystal on a few hundred wave vectors [rad/s]"""
    reciprocal = 2 * np.pi * np.linalg.pinv(crystal.vectors[np.argsort(np.linalg.norm(crystal.vectors, axis=1))][1:])
    k = np.random.default_rng(1).uniform(-1, 1, (number, 3)) * np.abs(reciprocal).max() * 4
    k[0] = 0
    return np.sqrt(np.linalg.eigvalsh(crystal.matrix(k)).max())


def main(case, which, mesh=None, folder=Path('.')):

    system, direction = case.split('-')[:2]
    interface, bands = load(case, which, folder)
    rows = normal(interface, bands, system, direction, which)
    np.savetxt(folder / f'modes.{case}-{which}.csv', rows, delimiter=',', fmt=('%d', '%d', '%.5f', '%.5f', '%.5f'),
               header='side,band,frequency_THz,wave_vector_1/nm,transmission', comments='')
    table = total(interface, which, mesh or MESH[system], STEP[system])
    np.savetxt(folder / f'total.{case}-{which}.csv', table, delimiter=',', fmt='%.6f', comments='',
               header='frequency_THz,transmission_1/nm2,modes_silicon_1/nm2,modes_other_1/nm2')

    return rows, table


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
