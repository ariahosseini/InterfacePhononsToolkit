"""
Send short packets of one band at the Si/Ge interface: write data.<side>-<band> for LAMMPS

usage: PACKETS.py        in the folder with relaxed.long and hessian.bin

A packet that is short in space holds a whole spectrum. It starts 30 nm from the interface. The bands come from the
hessian of the interface structure itself, so they are those of the strained crystals.
Lengths are in angstrom, wave vectors in 1/angstrom, frequencies are angular [rad/s] and velocities in angstrom/ps.
"""

import numpy as np

from interfacephonons.lammps_io import box_from_bounds, read_dump, write_data
from interfacephonons.transmission import layer_bands, layer_packet

MASSES = np.array([28.08, 72.61])  # Si and Ge [g/mol]
AROUND = 20  # Layers on each side of the interface in hessian.bin
BULK = 3  # Layer in hessian.bin that is taken as bulk, counted from either end
DISTANCE = 300  # From the start of the packet to the interface [angstrom]
# Side of the source, band (0 transverse, 2 longitudinal) and time of the run [ps]: long enough for the slow waves to
# leave the interface, and too short for the fast ones to reach the other interface, 160 nm further on
CASES = {('si', 0): 34, ('si', 2): 23, ('ge', 0): 34, ('ge', 2): 23}


def read_structure(folder):
    """Box limits, tilt and positions of the relaxed structure"""
    frame = next(read_dump(folder / 'relaxed.long'))
    return *box_from_bounds(frame['bounds']), frame['atoms'][:, 2:5]


def sides(folder):
    """The hessian, and for each side its bulk layer, all bands, atoms, heights of the layers and masses"""
    hessian = -1e24 * np.fromfile(folder / 'hessian.bin')  # [1/s^2]
    hessian = hessian.reshape(12 * AROUND, 12 * AROUND)
    _, _, positions = read_structure(folder)
    half = len(positions) // 2
    near = positions[half - 2 * AROUND:half + 2 * AROUND]
    result = {}
    for side, layer, atoms, mass in (('si', BULK, slice(0, half), MASSES[0]),
                                     ('ge', 2 * AROUND - 1 - BULK, slice(half, 2 * half), MASSES[1])):
        result[side] = dict(layer=layer, bands=layer_bands(hessian, near, 2, layer, num_qpoints=half + 1), atoms=atoms,
                            heights=positions[atoms][::2, 2], masses=np.full(2, mass))
    return hessian, positions, result


def initial(side, band, positions, crystals, center=0.5, sigma=0.18):
    """Displacements [angstrom] and velocities [angstrom/ps] of the packet at the start"""
    crystal = crystals[side]
    frequency, vectors, q = crystal['bands']
    direction = 1 if side == 'si' else -1
    interface = positions[len(positions) // 2, 2]
    displacements, velocities = np.zeros((2,) + positions.shape)
    displacements[crystal['atoms']], velocities[crystal['atoms']] = layer_packet(
        frequency[band], vectors[band], q, crystal['heights'], crystal['masses'], center, sigma,
        interface - direction * DISTANCE, direction)
    return displacements, velocities


def main(folder):

    limits, tilt, _ = read_structure(folder)
    _, positions, crystals = sides(folder)
    types = np.repeat([1, 2], len(positions) // 2)
    for side, band in CASES:
        displacements, velocities = initial(side, band, positions, crystals)
        write_data(folder / f'data.{side}-{band}', limits, tilt, types, positions + displacements, velocities, MASSES)


if __name__ == '__main__':
    from pathlib import Path
    main(Path('.'))
