"""
Cut the interfaces of a box of STRUCTURE.py, and compute their transmission

usage: MIXED.py cut <case>                      writes the files for in.hessian of Example 8 and prints their names
       MIXED.py green <case> <0|1> [mesh]       writes total.<case>-<0|1>.csv, see GREEN.py of Example 8
"""

import sys
from pathlib import Path

import numpy as np
from GREEN import total
from INTERFACE import cut, load
from STRUCTURE import register

STEP = 0.2  # Distance of the frequencies [THz]


def green(case, which, mesh=None, folder=Path('.')):

    cells, _ = register(case)
    mesh = mesh or 24 // cells  # The wave vectors of Example 8, if 24 is a multiple of the cells
    interface, _ = load(case, which, folder)
    table = total(interface, which, mesh, STEP)
    np.savetxt(folder / f'total.{case}-{which}.csv', table, delimiter=',', fmt='%.6f', comments='',
               header='frequency_THz,transmission_1/nm2,modes_silicon_1/nm2,modes_other_1/nm2')

    return table


if __name__ == '__main__':
    if sys.argv[1] == 'cut':
        register(sys.argv[2])
        for side in (0, 1):
            cut(sys.argv[2], side)
    else:
        green(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
