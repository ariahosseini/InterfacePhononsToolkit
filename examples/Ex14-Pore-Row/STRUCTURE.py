"""
Silicon with one row of cylindrical pores: the periodic box to relax, and the boxes for the force constants

usage: STRUCTURE.py row <case>       writes data.<case>, not yet relaxed
       STRUCTURE.py copies <case>    reads dump.<case> and writes data.<case>-region and data.crystal

The row lies along x = [110], the pores along y = [1-10], and the waves travel along z = [001]. The box is one lattice
period thick along y, so the Green's function is exact for pores that are long along y. A layer has the thickness a/2 and
two atoms for each step a/sqrt(2) along x. Lengths are in angstrom.
"""

import sys
from pathlib import Path

import numpy as np

from interfacephonons.hole_scattering import cut_holes
from interfacephonons.lammps_io import read_dump, write_data

LATTICE = 5.432  # Of silicon with the Tersoff potential Si(D)
STEP, LAYER = LATTICE / np.sqrt(2), LATTICE / 2
SITES = np.array([[0, 0, 0], [0, STEP / 2, LATTICE / 4]])
MASS = 28.08  # [g/mol]
COPIES = 3  # Of the thin box along y, to tell the images of an atom apart
CRYSTAL = (4, 4, 6)  # Cells and layers of the box of perfect crystal

# Steps from pore to pore, diameter of the pores in steps, and layers of crystal on each side of them
CASES = {'small': (10, 5, 8), 'narrow': (10, 7, 8), 'large': (20, 10, 14), 'none': (10, 0, 11)}


def crystal(cells_x, cells_y, layers):
    """Positions, sorted by layer, then cell, then site, and the in-plane lattice points of each layer"""
    corner = np.stack(np.meshgrid(range(cells_x), range(cells_y), indexing='ij'), -1).reshape(-1, 2) * STEP
    points = corner + (np.arange(layers) % 2)[:, None, None] * np.array([STEP, STEP]) / 2
    positions = np.empty((layers, len(corner), 2, 3))
    positions[..., :2] = points[:, :, None] + SITES[:, :2]
    positions[..., 2] = LAYER * np.arange(layers)[:, None, None] + SITES[:, 2]
    return positions.reshape(-1, 3), points


def row(case):
    """Positions of the atoms and edges of the box. The center of a pore is a center of inversion of the crystal"""
    pitch, diameter, buffer = CASES[case]
    layers = 2 * (buffer + int(np.ceil(diameter * STEP / LAYER / 2)))
    positions, _ = crystal(pitch, 1, layers)
    box = np.array([pitch * STEP, STEP, layers * LAYER])
    center = [pitch // 2 * STEP, layers // 2 * LAYER + LATTICE / 8]
    kept = cut_holes(positions, box, [center], diameter * STEP / 2, bond=2.6)
    return positions, kept, box


def blocked(case):
    """Diameter over distance of the pores, from the volume of the atoms that are missing"""
    positions, kept, box = row(case)
    area = np.sum(~kept) * LATTICE ** 3 / 8 / STEP
    return 2 * np.sqrt(area / np.pi) / box[0]


def write(path, positions, box):
    limits = np.column_stack([np.zeros(3), box])
    write_data(path, limits, np.zeros(3), np.ones(len(positions), dtype=int), positions, np.zeros_like(positions),
               np.array([MASS]))


def relaxed(case, folder=Path('.')):
    """Relaxed positions and edges of the box"""
    frame = next(read_dump(Path(folder) / f'dump.{case}'))
    return frame['atoms'][:, 2:5], np.diff(frame['bounds'][:, :2])[:, 0]


def main(task, case):
    if task == 'row':
        positions, kept, box = row(case)
        write(f'data.{case}', positions[kept], box)
        print(f'{case}: {kept.sum()} atoms, {np.sum(~kept)} removed, blocked fraction {blocked(case):.3f}')
        return
    positions, box = relaxed(case)
    shift = np.arange(COPIES)[:, None, None] * np.array([0, box[1], 0])
    write(f'data.{case}-region', (positions + shift).reshape(-1, 3), box * [1, COPIES, 1])
    write('data.crystal', crystal(*CRYSTAL)[0], np.array(CRYSTAL) * [STEP, STEP, LAYER])


if __name__ == '__main__':
    main(*sys.argv[1:])
