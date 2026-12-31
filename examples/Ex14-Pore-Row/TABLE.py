"""
Compute how a row of pores scatters every phonon, with the Green's function, and write table.<case>.npz

usage: TABLE.py <case> [processes]        in the folder with the files of STRUCTURE.py and in.hessian

GRID lists frequency ranges [THz], the step in each, and the number of wave vectors along the row and along the pores in the
positive quarter of the zone. Long waves need a fine mesh, because they fill a small part of the zone and carry much of the
heat. About 3 minutes (small, narrow) or 10 (large) on 4 cores.
"""

import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')  # Before numpy: the processes share the cores

import numpy as np
from STRUCTURE import CASES, COPIES, CRYSTAL, LAYER, MASS, STEP, crystal, relaxed

from interfacephonons.interface_conductance import Interface, crystal_from_hessian
from interfacephonons.pore_row import RowTable, row_table

# The highest frequency of silicon is 16.2 THz
FINE = [(0, 1, 0.05, (6, 128)), (1, 3, 0.1, (4, 48)), (3, 16.5, 0.2, (3, 16))]
GRID = {'large': [(0, 1, 0.1, (3, 96)), (1, 3, 0.1, (2, 36)), (3, 16.5, 0.3, (2, 12))]}


def load(case, folder=Path('.'), loss=1e-7):
    """The row of pores as an Interface between silicon and silicon"""

    def force_constants(name):
        values = 1e24 * np.fromfile(Path(folder) / f'hessian.{name}')
        return values.reshape(int(np.sqrt(len(values))), -1)

    bulk = crystal_from_hessian(force_constants('crystal'), crystal(*CRYSTAL)[0],
                                np.diag(np.array(CRYSTAL) * [STEP, STEP, LAYER]), 2, CRYSTAL[0] * CRYSTAL[1], 2)
    positions, box = relaxed(case, folder)
    count = len(positions)
    atoms = (positions + np.arange(COPIES)[:, None, None] * np.array([0, box[1], 0])).reshape(-1, 3)
    values = force_constants(f'{case}-region')
    # The box is periodic along z, the region is not: crystal follows on its first and last layer
    for i, height in enumerate(atoms[:, 2]):
        values[3 * i:3 * i + 3, np.repeat(np.abs(atoms[:, 2] - height) > box[2] / 2, 3)] = 0
    layer = 2 * CASES[case][0]  # Atoms
    return Interface(bulk, bulk, values, atoms, np.diag([box[0], COPIES * box[1]]), np.diag(box[:2]), count,
                     positions[:layer:2, :2], positions[-layer::2, :2], masses=np.full(count, MASS), loss=loss)


def _start(one):
    global interface
    interface = one


def _part(job):
    return row_table(interface, *job)


def main(case, processes=4, folder=Path('.')):

    jobs = []
    for bottom, top, step, mesh in GRID.get(case, FINE):
        omega = 2 * np.pi * np.arange(bottom + step / 2, top, step)
        points = len(omega) * mesh[0] * mesh[1]
        jobs += [(omega, mesh, slice(n, min(n + 48, points))) for n in range(0, points, 48)]
    with ProcessPoolExecutor(processes, multiprocessing.get_context('spawn'), _start, (load(case, folder),)) as pool:
        tables = [table for table in pool.map(_part, jobs) if table]
    table = RowTable.join(tables)
    table.save(Path(folder) / f'table.{case}.npz')
    print(f'{case}: {len(table.omega)} modes, {table.density.sum() / (24 / (STEP * np.sqrt(2) / 10) ** 3):.4f} of all, '
          f'mean transmission {np.average(table.transmission(), weights=table.density * abs(table.velocity[:, 0])):.4f}')
    return table


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
