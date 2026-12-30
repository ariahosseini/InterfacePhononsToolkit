"""
Plot the tables of CONDUCTIVITY.py and PACKET.py

usage: PLOT.py [folder] [figure]        by default the tables in Datafiles and figs/pore_row.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
STYLE = {'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left', 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
         'ytick.color': MUTED, 'legend.frameon': False, 'legend.fontsize': 8, 'axes.grid': True,
         'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True}


def read(folder, name):
    return np.genfromtxt(Path(folder) / name, delimiter=',', names=True)


def main(folder=HERE / 'Datafiles', figure=HERE.parents[1] / 'figs' / 'pore_row.png'):

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')

        ax = axes[0, 0]
        small, large = read(folder, 'spectrum.small.csv'), read(folder, 'spectrum.large.csv')
        ax.plot(small['frequency_THz'], small['wave'], color=BLUE, linewidth=2, label='Waves, pores 3.8 nm apart')
        ax.plot(large['frequency_THz'], large['wave'], color=AQUA, linewidth=2, label='Waves, pores 7.7 nm apart')
        ax.plot(small['frequency_THz'], small['rough'], color=ORANGE, linewidth=2, label='Rays, rough cylinders, 3.8 nm apart')
        ax.set(xlabel='Frequency (THz)', ylabel='Share of the energy that passes', xlim=(0, 16), ylim=(0, 1),
               title='(a) One row, phonons from all directions')
        ax.legend(loc='upper right')

        ax = axes[0, 1]
        ax.plot([4e-4, 1], [4e-4, 1], color=MUTED, linewidth=1)
        files = sorted(Path(folder).glob('packet.*.csv'))
        rows = np.concatenate([np.atleast_1d(np.genfromtxt(file, delimiter=',', names=True)) for file in files])
        for side, color, marker, label in ((1, BLUE, 'o', 'passed the row'), (0, ORANGE, 's', 'came back')):
            part = rows[rows['side'] == side]
            ax.plot(part['green'], part['lammps'], marker, color=color, markersize=6, markeredgecolor='white',
                    markeredgewidth=0.8, linestyle='none', label=label)
        ax.set(xscale='log', yscale='log', xlim=(4e-4, 1), ylim=(4e-4, 1), xlabel="Share of the energy, Green's function",
               ylabel='Share of the energy, LAMMPS',
               title=f'(b) {len(files)} wavepackets: each outgoing wave')
        ax.legend(loc='upper left')

        ax = axes[1, 0]
        table = read(folder, 'conductivity.small.csv')
        lines = (('wave', BLUE, 'o', 'Waves'), ('rough', ORANGE, 's', 'Rays, rough cylinders'),
                 ('mirror_isotropic', YELLOW, 'D', 'Rays, mirror cylinders'))
        for name, color, marker, label in lines:
            ax.errorbar(table['spacing_nm'], table[name], table[name + '_se'], color=color, marker=marker, markersize=6,
                        markeredgecolor='white', markeredgewidth=0.8, linewidth=2, elinewidth=1, label=label)
        ax.set(xscale='log', ylim=(0, 0.8), xlabel='Distance between the rows (nm)',
               ylabel=r'$\kappa_x/\kappa_\mathrm{bulk}$', title='(c) Silicon at 300 K, pores 3.8 nm apart')
        ax.legend(loc='upper left')

        ax = axes[1, 1]
        table = read(folder, 'correlation.small.csv')
        ax.axhline(0, color=MUTED, linewidth=0.8)
        for name, color, _, label in lines[:2]:
            ax.fill_between(table['time_ps'], table[name] - table[name + '_se'], table[name] + table[name + '_se'],
                            color=color, alpha=0.25, linewidth=0)
            ax.plot(table['time_ps'], table[name], color=color, linewidth=2, label=label)
        ax.set(xlim=(0, 15), xlabel='Correlation time (ps)', ylabel='HCACF over its value at time 0',
               title='(d) The same, rows 20 nm apart')
        ax.legend(loc='upper right')
        fig.savefig(figure, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:])
