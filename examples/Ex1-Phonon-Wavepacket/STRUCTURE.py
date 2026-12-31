"""
Step 1 of the wavepacket simulation: write the Si/Ge structure as a LAMMPS data file, to be relaxed by in.relax

usage: STRUCTURE.py [cells]

Datafiles/data.unwrapped holds 10 x 10 x 800 primitive cells, half Si and half Ge along z, with six digits for each
coordinate. A wave along z does not depend on the cross section, so "cells" < 10 keeps only cells x cells of it for a
quick run. Lengths are in angstrom and masses in g/mol.
"""

import sys
from pathlib import Path

import numpy as np

from interfacephonons.lammps_io import box_from_bounds, read_dump, write_data

MASSES = [28.08, 72.61]  # Si and Ge [g/mol]


def main(cells=10, output='data.structure'):

    frame = next(read_dump(Path(__file__).parent / 'Datafiles' / 'data.unwrapped'))
    limits, tilt = box_from_bounds(frame['bounds'])
    atoms = frame['atoms'].reshape(800, 10, 10, 2, 5)[:, :cells, :cells].reshape(-1, 5)
    limits[:2, 1] = limits[:2, 0] + np.diff(limits[:2]).ravel() * cells / 10  # The box vectors along x and y shrink
    tilt[0] *= cells / 10
    write_data(output, limits, tilt, atoms[:, 1], atoms[:, 2:], np.zeros((len(atoms), 3)), MASSES)


if __name__ == '__main__':
    main(*map(int, sys.argv[1:]))
