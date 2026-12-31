"""
Lengthen the relaxed Si/Ge structure of Example 1 along z and write it as the LAMMPS data file data.long

usage: STRUCTURE.py [relaxed structure] [output]

The structure is one primitive cell wide. Copies of a bulk layer are put in the middle of each half, so the strain and
the two interfaces stay as they are. Lengths are in angstrom.
"""

import sys

import numpy as np

from interfacephonons.lammps_io import box_from_bounds, read_dump, write_data

MASSES = np.array([28.08, 72.61])  # Si and Ge [g/mol]
LAYERS = 600  # Layers of 2 atoms in each half


def main(relaxed='data.relaxed', output='data.long', layers=LAYERS):

    frame = next(read_dump(relaxed))
    limits, tilt = box_from_bounds(frame['bounds'])
    positions = frame['atoms'][:, 2:5].reshape(-1, 2, 3)
    half = len(positions) // 2
    if len(positions) != 800:
        raise ValueError(f"{len(positions)} layers instead of 800: run STRUCTURE.py of Example 1 with 1 cell")

    # Take the first and last quarter of each half and fill up with bulk layers between them
    parts, shift = [], np.zeros(3)
    for start in (0, half):
        middle = start + half // 2
        step = (positions[middle + 20, 0] - positions[middle - 20, 0]) / 40
        extra = np.arange(1, layers - half + 1)[:, np.newaxis, np.newaxis] * step
        parts += [positions[start:middle] + shift, positions[middle - 1] + shift + extra]
        shift = shift + (layers - half) * step
        parts.append(positions[middle:start + half] + shift)
    positions = np.concatenate(parts).reshape(-1, 3)

    limits[2, 1] += shift[2]
    tilt[1:] += shift[:2]  # Of the third box vector
    types = np.repeat([1, 2], 2 * layers)
    write_data(output, limits, tilt, types, positions, np.zeros_like(positions), MASSES)

    return positions


if __name__ == '__main__':
    main(*sys.argv[1:])
