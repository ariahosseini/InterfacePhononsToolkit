"""
Phonons on both sides of the Si/Ge [001] interface and their squared S matrix, from the force constants of Example 8

usage: TABLE.py [mesh] [step] [processes]        in the folder with dump.ge-001-cold and hessian.ge-001-cold-0-*

Writes waves.npz, a interfacephonons.wave_crossing.WaveTable with mesh x mesh in-plane wave vectors every "step" THz (30 and 0.25), and
angles.ge-001.csv.gz, the same transmission against side, band, frequency and angle for Crossing.from_table. Each of its
cells has 5 rows, for the fifths of its phonons from the least to the most likely to pass. Its columns are

side (0 for silicon), group (0 for the two lowest bands, 1 for the third, 2 for the others), frequency [THz], angle of the
energy to the normal [degrees], modes per area [1/(nm^2 ps)], transmission, and the part of it with the same wave vector in
the plane
"""

import sys
import time
from multiprocessing import Pool

import numpy as np
from INTERFACE import load

from interfacephonons.wave_crossing import TURN, WaveTable, wave_table

TOP, PART = 17.0, 4  # Highest frequency [THz], frequencies in one task


def start(mesh, step):
    global setup
    setup = load('ge-001-cold', 0)[0], mesh, TURN * step * (np.arange(round(TOP / step)) + 0.5)


def one(number):
    interface, mesh, omega = setup
    return wave_table(interface, omega[PART * number:PART * (number + 1)], mesh, rng=number)


def main(mesh=30, step=0.25, processes=4):

    begin, count = time.time(), round(TOP / step)
    if count % PART:
        raise ValueError(f'{TOP} THz must be a multiple of {PART} steps')
    with Pool(processes, start, (mesh, step)) as pool:
        table = WaveTable.join([part for part in pool.map(one, range(count // PART), 1) if part is not None])
    table.save('waves.npz')
    np.savetxt('angles.ge-001.csv.gz', table.angles(copies=5), delimiter=',', comments='',
               fmt=('%d', '%d', '%.2f', '%.0f', '%.5g', '%.4f', '%.4f'),
               header='side,group,frequency_THz,angle,modes,transmission,refracted')
    print(f'{len(table.side)} phonons in {time.time() - begin:.0f} s')


if __name__ == '__main__':
    main(*(kind(value) for kind, value in zip((int, float, int), sys.argv[1:])))
