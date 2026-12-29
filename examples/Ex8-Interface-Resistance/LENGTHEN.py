"""
Put bulk layers into the middle of both crystals of a relaxed box, to give wavepackets room

usage: LENGTHEN.py <case> <silicon> <other>        in the folder with dump.<case>

The two crystals become at least this thick [angstrom], with the same interfaces and strain. Writes data.<case>-long, for
in.long, and the numbers of layers to layers.<case>-long.
"""

import sys
from pathlib import Path

import numpy as np
from CRYSTALS import CELLS, SYSTEMS, write
from INTERFACE import read_box


def main(case, lengths, folder=Path('.')):

    system, direction, positions, types, box, sides = read_box(case, folder)
    repeat = CELLS[direction]['repeat']
    xyz, kinds, numbers, shift = [], [], [], 0.0
    for side, length in zip(sides, lengths):
        count, size = side.atoms.shape
        middle = count // 2
        copies = int(np.ceil((length / side.thickness - count) / repeat))
        up = np.array([0, 0, repeat * side.thickness])
        # After "repeat" layers the crystal repeats itself. The new layers are the mean over all cells of a layer, since
        # the misfit still moves the atoms a little there
        period = side.atoms[middle:middle + repeat]
        points = np.pad(side.points[middle:middle + repeat], ((0, 0), (0, 0), (0, 1)))[:, :, np.newaxis]
        sites = positions[period].reshape(*points.shape[:2], -1, 3) - points
        ideal = (points + sites.mean(axis=1, keepdims=True)).reshape(-1, 3)
        xyz.append(positions[side.atoms[:middle].ravel()] + [0, 0, shift])
        xyz += [ideal + [0, 0, shift] + n * up for n in range(copies)]
        xyz.append(positions[side.atoms[middle:].ravel()] + [0, 0, shift] + copies * up)
        kinds += [types[side.atoms[:middle].ravel()], *[types[period.ravel()]] * copies,
                  types[side.atoms[middle:].ravel()]]
        shift += copies * up[2]
        numbers.append(count + copies * repeat)
    write(folder / f'data.{case}-long', np.concatenate(xyz), np.concatenate(kinds),
          box + np.diag([0, 0, shift]), SYSTEMS[system]['masses'])
    np.savetxt(folder / f'layers.{case}-long', [numbers], fmt='%d')

    return numbers


if __name__ == '__main__':
    print(main(sys.argv[1], [float(x) for x in sys.argv[2:4]]))
