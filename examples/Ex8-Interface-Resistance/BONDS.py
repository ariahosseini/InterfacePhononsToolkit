"""
Bonds at the interfaces of a relaxed box

usage: BONDS.py <case> ...        in the folder with dump.<case>

Prints for each box the potential energy [eV], the number of atoms without four neighbors, the number of bonds of each
kind and of pairs in the range where the potential switches bonds off, and how many atoms are more than 1 angstrom from
the sites of the crystal.
"""

import re
import sys
from pathlib import Path

import numpy as np
from INTERFACE import read_box
from scipy.spatial import cKDTree

# Where the Tersoff potential starts and ends switching off a bond [angstrom], by LAMMPS atom types
CUTOFF = {'sic': {(1, 1): (2.70, 3.00), (1, 2): (2.2046, 2.51), (2, 2): (1.80, 2.10)},
          'ge': {(1, 1): (2.70, 3.00), (1, 2): (2.7496, 3.0496), (2, 2): (2.80, 3.10)}}


def bonds(case, folder=Path('.')):
    """Neighbors inside the cutoff of each atom, kinds of its pairs, and whether each pair is in the switching range"""
    system, _, positions, types, (plane, height), _ = read_box(case, folder)
    box = np.zeros((3, 3))
    box[:2, :2], box[2, 2] = plane, height
    grid = np.stack(np.meshgrid([0, -1, 1], [0, -1, 1], [0, -1, 1], indexing='ij'), -1).reshape(-1, 3)
    images = (positions + (grid @ box)[:, None]).reshape(-1, 3)
    pairs = cKDTree(positions).sparse_distance_matrix(cKDTree(images), 3.1, output_type='coo_matrix')
    i, j, distance = pairs.row, pairs.col % len(positions), pairs.data
    kinds = np.sort(np.column_stack([types[i], types[j]]), axis=1)
    limits = np.array([CUTOFF[system][tuple(kind)] for kind in kinds])
    near = (distance > 0.1) & (distance < limits[:, 1])

    return np.bincount(i[near], minlength=len(positions)), kinds[near], (distance > limits[:, 0])[near], positions


def main(cases, folder=Path('.')):
    for case in cases:
        count, kinds, switching, positions = bonds(case, folder)
        energy = re.findall(r'FINAL (\S+)', (folder / f'log.{case}').read_text()) if (
            folder / f'log.{case}').exists() else ['nan']
        number = [int(np.sum(np.all(kinds == kind, axis=1))) // 2 for kind in ((1, 1), (1, 2), (2, 2))]
        print(f'{case}: energy {float(energy[-1]):.2f} eV, {len(positions)} atoms, {np.sum(count < 4)} with less and '
              f'{np.sum(count > 4)} with more than 4 neighbors, bonds 1-1 {number[0]}, 1-2 {number[1]}, 2-2 {number[2]}, '
              f'{np.sum(switching) // 2} pairs in the switching range')


if __name__ == '__main__':
    main(sys.argv[1:])
