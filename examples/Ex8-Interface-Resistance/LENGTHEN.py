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

    system, direction, positions, types, (plane, height), sides = read_box(case, folder)
    repeat = CELLS[direction]['repeat']
    xyz, kinds, numbers, shift = [], [], [], 0.0
    for side, length in zip(sides, lengths):
        count, size = side.atoms.shape
        middle = count // 2
        copies = int(np.ceil((length / side.thickness - count) / repeat))
        period = side.atoms[middle:middle + repeat].ravel()  # After these layers the crystal repeats itself
        up = np.array([0, 0, repeat * side.thickness])
        for part, moves in ((side.atoms[:middle].ravel(), [0]), (period, range(copies)),
                            (side.atoms[middle:].ravel(), [copies])):
            for n in moves:
                xyz.append(positions[part] + [0, 0, shift] + n * up)
                kinds.append(types[part])
        shift += copies * up[2]
        numbers.append(count + copies * repeat)
    write(folder / f'data.{case}-long', np.concatenate(xyz), np.concatenate(kinds), plane, height + shift,
          SYSTEMS[system]['masses'])
    np.savetxt(folder / f'layers.{case}-long', [numbers], fmt='%d')

    return numbers


if __name__ == '__main__':
    print(main(sys.argv[1], [float(x) for x in sys.argv[2:4]]))
