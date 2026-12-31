"""
Plot the tables of WARM.py

usage: PLOT.py [folder] [figure]        by default the tables in Datafiles and figs/warm_packet.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, PALE = '#257de0', '#f47230', '#b7d3f6'
LAYER, SLICE = 0.2716, 0.1  # Thickness of a layer [nm] and time between the profiles [ps]
SHADES = LinearSegmentedColormap.from_list('blue', ['#ffffff', '#9cc4f3', BLUE, '#0b3a75'])
STYLE = {'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left', 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
         'ytick.color': MUTED, 'legend.frameon': False, 'legend.fontsize': 8, 'axes.axisbelow': True,
         'grid.color': '#e6e6e6', 'grid.linewidth': 0.6}


def read(folder, name):
    return np.genfromtxt(Path(folder) / name, delimiter=',', names=True)


def main(folder=HERE / 'Datafiles', figure=HERE.parents[1] / 'figs' / 'warm_packet.png'):

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11, 7), layout='constrained')
        top, bottom = fig.subfigures(2, 1, height_ratios=(1, 0.95))
        maps_axes, axes = top.subplots(1, 2), bottom.subplots(1, 3)

        with np.load(Path(folder) / 'map.row.npz') as maps:
            for ax, name, title in ((maps_axes[0], 'cold', '(a) At 0 K'),
                                    (maps_axes[1], 'warm', '(b) In a crystal at 300 K, all energy of the packet')):
                values = maps[name] / LAYER
                z = (np.arange(values.shape[1]) - values.shape[1] / 2 + 0.5) * LAYER
                image = ax.pcolormesh(z, (np.arange(len(values)) + 0.5) * SLICE, values, cmap=SHADES, vmin=0, vmax=0.1,
                                      shading='nearest', rasterized=True)
                ax.axvline(0, color=ORANGE, linewidth=1.5)
                ax.set(xlabel='Distance from the row of pores (nm)', ylabel='Time (ps)', title=title)
        top.colorbar(image, ax=maps_axes, label='Share of the energy per nm', extend='both')

        ax = axes[0]
        rows = read(folder, 'waves.row.csv')
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1)
        for side, color, marker, label in ((1, BLUE, 'o', 'passed the row'), (0, ORANGE, 's', 'came back')):
            part = rows[rows['side'] == side]
            ax.errorbar(part['model_300K'], part['lammps_300K'], part['lammps_300K_se'], color=color, marker=marker,
                        markersize=6, markeredgecolor='white', markeredgewidth=0.8, elinewidth=1, linestyle='none', label=label)
        limit = 1.15 * max(rows['model_300K'].max(), rows['lammps_300K'].max())
        ax.set(xlim=(-0.03 * limit, limit), ylim=(-0.03 * limit, limit), xlabel='Share expected from 0 K and lifetimes',
               ylabel='Share in LAMMPS at 300 K', title='(c) Each outgoing wave after 5 ps')
        ax.grid(True)
        ax.legend(loc='upper left')

        ax = axes[1]
        for name, color, marker, label in (('decay.crystal.csv', MUTED, 'o', 'no pores'), ('decay.row.csv', BLUE, 'D', 'row of pores')):
            table = read(folder, name)
            part = '' if 'waves' in table.dtype.names else '_both'
            ax.plot(table['time_ps'], table['model' + part], color=color, linewidth=2)
            ax.errorbar(table['time_ps'], table['waves' + part], table['waves_se' + part], color=color, marker=marker, markersize=6,
                        markeredgecolor='white', markeredgewidth=0.8, elinewidth=1, linestyle='none', label=f'LAMMPS, {label}')
        ax.plot([], [], color=INK, linewidth=2, label='0 K and lifetimes')
        ax.set(ylim=(0, 1.05), xlabel='Time (ps)', ylabel='Share that is still a wave', title='(d) Decay at 300 K')
        ax.grid(True)
        ax.legend(loc='lower left')

        ax = axes[2]
        row = table[np.argmin(np.abs(table['time_ps'] - 5))]
        for x, side in enumerate(('back', 'passed')):
            waves, every = row[f'waves_{side}'], row[f'all_{side}']
            for shift, low, height, color in ((-0.2, 0, row[f'all_0K_{side}'], BLUE), (0.2, 0, waves, BLUE),
                                              (0.2, waves, every - waves, PALE)):
                ax.bar(x + shift, height, 0.36, low, color=color, edgecolor='white', linewidth=1.5)
                ax.text(x + shift, low + height / 2, f'{height:.2f}', ha='center', va='center',
                        color=INK if color == PALE else 'white')
            for shift, height, label in ((-0.2, row[f'all_0K_{side}'], '0 K'), (0.2, every, '300 K')):
                ax.text(x + shift, height + 0.01, label, ha='center', va='bottom', color=INK)
        ax.bar(0, 0, color=BLUE, label='still a wave')
        ax.bar(0, 0, color=PALE, label='given to other phonons')
        ax.set(xlim=(-0.5, 1.5), ylim=(0, 0.85), ylabel='Share of the energy', title='(e) Where the energy is after 5 ps')
        ax.set_xticks([0, 1], ['came back', 'passed the row'])
        ax.legend(loc='upper left', ncols=2, columnspacing=1)
        fig.savefig(figure, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:])
