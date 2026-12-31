"""
Plot the kinetic energy of the layers along z against time, from the dump that in.Si writes

usage: KINETIC_ENERGY.py [dump] [figure]

Energies are in meV per atom, lengths in nm and time in ps.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from interfacephonons.lammps_io import layer_average, read_dump

LAYERS = 800  # Unit cells along z. The interface is in the middle
LAYERS_PER_BIN = 4
BOX_LENGTH = 221.2888  # Length of the structure along z [nm]
TIME_STEP = 5e-4  # Time step of in.Si [ps]


def main(dump='pad.d', figure='kinetic_energy.png'):

    num_atoms = len(next(read_dump(dump))['atoms'])
    steps, energy = layer_average(dump, 'c_KE', num_atoms // LAYERS * LAYERS_PER_BIN)
    time = steps * TIME_STEP

    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    image = ax.imshow(1e3 * energy, origin='lower', aspect='auto', cmap='Blues', interpolation='nearest',
                      extent=(0, BOX_LENGTH, time[0], time[-1]), vmax=np.quantile(1e3 * energy, 0.995))
    ax.axvline(BOX_LENGTH / 2, color='0.4', linewidth=1)
    ax.text(0.49, 1.01, 'Si', transform=ax.transAxes, ha='right')
    ax.text(0.51, 1.01, 'Ge', transform=ax.transAxes)
    ax.set(xlabel='z (nm)', ylabel='Time (ps)')
    fig.colorbar(image, label='Kinetic energy (meV/atom)')
    fig.savefig(figure, dpi=200)

    return time, energy


if __name__ == '__main__':
    main(*sys.argv[1:])
