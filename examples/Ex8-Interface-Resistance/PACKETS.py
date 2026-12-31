"""
Send short packets of one acoustic band at an interface: write data.<case>-<side>-<band> for in.packet

usage: PACKETS.py <case> [side] [band]        in the folder with dump.<case>-long and the files of INTERFACE.py

side is 0 for silicon and 1 for the other crystal, band 0 and 1 transverse (x and y) and 2 longitudinal. The script
prints the name of each packet and the time it has to run [ps]: until just before the fastest waves come back from the
other interface. Lengths are in angstrom, wave vectors in 1/angstrom and velocities in angstrom/ps.
"""

import sys
from pathlib import Path

import numpy as np
from CRYSTALS import CELLS, SYSTEMS, write
from INTERFACE import load, read_box

from interfacephonons.interface_conductance import normal_packet

CENTER, SIGMA = 0.5, 0.18  # Of the packet [1/angstrom]
DISTANCE = {'ge': 300, 'sic': 120}  # From the start of the packet to the interface [angstrom]


def prepare(case, folder=Path('.')):

    """
    Positions, types and box of the long structure, the interface, and what a packet and its analysis need of each side
    """

    system, direction, positions, types, box, sides = read_box(f'{case}-long', folder)
    points = 2 * max(len(side.atoms) for side in sides) + 1
    interface, bands = load(case, 0, folder, points)
    cell, masses = CELLS[direction], np.array(SYSTEMS[system]['masses'])
    middle = (positions[sides[0].atoms[-1], 2].max() + positions[sides[1].atoms[0], 2].min()) / 2
    crystals = [dict(atoms=side.atoms.ravel(), side=side, bands=bands[i], masses=masses[types[side.atoms[0]] - 1],
                     sublattice=np.tile(cell['sublattice'], side.atoms.size // len(cell['sites'])))
                for i, side in enumerate(sides)]

    return positions, types, box, interface, crystals, middle


def initial(system, crystals, side, band, positions, middle):
    """Displacements [angstrom] and velocities [angstrom/ps] of a packet at the start"""
    crystal = crystals[side]
    direction = 1 if side == 0 else -1
    frequency, polarization, wave_vector, _ = crystal['bands']
    displacements, velocities = np.zeros((2,) + positions.shape)
    displacements[crystal['atoms']], velocities[crystal['atoms']] = normal_packet(
        frequency[band], polarization[band], wave_vector, positions[crystal['atoms'], 2], crystal['sublattice'],
        np.tile(crystal['masses'], len(crystal['side'].atoms)), CENTER, SIGMA, middle - direction * DISTANCE[system],
        direction)

    return displacements, velocities


def fastest(crystal, bands):
    """Largest group velocity of some bands [angstrom/ps]"""
    frequency, _, wave_vector, _ = crystal['bands']
    return max(np.abs(np.gradient(frequency[band], wave_vector)).max() for band in bands) * 1e-12


def duration(system, crystals, side, band):
    """Time until the fastest waves have almost crossed either crystal [ps]"""
    # A plain Si/Ge interface keeps transverse and longitudinal waves apart at normal incidence
    bands = (0, 1) if system == 'ge' and band < 2 else (0, 1, 2)
    arrival = DISTANCE[system] / fastest(crystals[side], [band])
    height = [crystal['side'].thickness * len(crystal['side'].atoms) for crystal in crystals]

    return arrival + 0.9 * min(h / fastest(crystal, bands) for h, crystal in zip(height, crystals))


def main(case, sides=(0, 1), bands=(0, 1, 2), folder=Path('.')):

    system = case.split('-')[0]
    positions, types, box, _, crystals, middle = prepare(case, folder)
    write(folder / f'data.{case}-rest', positions, types, box, SYSTEMS[system]['masses'], 0 * positions)
    for side in sides:
        for band in bands:
            displacements, velocities = initial(system, crystals, side, band, positions, middle)
            name = f'{case}-{side}-{band}'
            write(folder / f'data.{name}', positions + displacements, types, box, SYSTEMS[system]['masses'], velocities)
            print(name, f'{duration(system, crystals, side, band):.2f}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], *[[int(value)] for value in sys.argv[2:4]])
