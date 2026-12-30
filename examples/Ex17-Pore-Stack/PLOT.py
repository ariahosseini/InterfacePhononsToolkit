"""
Plot the tables of STACK.py

usage: PLOT.py [folder] [figure]        by default the tables in Datafiles and figs/pore_stack.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SHADES = {2: '#86b6ef', 4: '#2a78d6', 8: '#0d366b'}  # One hue for the number of rows
HEAT = LinearSegmentedColormap.from_list('heat', ['#ffffff', '#cde2fb', '#86b6ef', '#2a78d6', '#184f95', '#0d2038'])
STYLE = {'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left', 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
         'ytick.color': MUTED, 'legend.frameon': False, 'legend.fontsize': 8, 'axes.grid': True,
         'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True}
WAVELENGTHS = (('L3.1', 'long.\n3.1 nm'), ('L1.8', 'long.\n1.8 nm'), ('L1.1', 'long.\n1.1 nm'), ('T1.4', 'transv.\n1.4 nm'))


def read(folder, name):
    return np.genfromtxt(Path(folder) / name, delimiter=',', names=True)


def packets(folder, case, rows, gap=24, seed=0):
    return read(folder, f'packets.{case}.{rows}.{gap}.{seed}.csv')


def key(packet, kind, what):
    """Name of a column as numpy reads it, without the dot"""
    return f"{packet.replace('.', '')}_{kind}_{what}"


def left(table, packet, kind, time):
    """Share of the energy that is between the first and the last row at a time [ps]"""
    return np.interp(time, table['time_ps'], table[key(packet, kind, 'stack')])


def main(folder=HERE / 'Datafiles', figure=HERE.parents[1] / 'figs' / 'pore_stack.png'):

    folder = Path(folder)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout='constrained')

        for ax, rows, label in ((axes[0, 0], 2, '(a) Two rows'), (axes[0, 1], 8, '(b) Eight rows')):
            with np.load(folder / f'map.narrow.{rows}.npz') as data:
                energy, time, places, thick = (data[name] for name in ('energy', 'time', 'rows', 'thickness'))
            z = np.arange(energy.shape[1] + 1) * thick
            middle = places.mean()
            edges = np.append(time - (time[1] - time[0]) / 2, time[-1] + (time[1] - time[0]) / 2)
            density = np.clip(energy.astype(float) / thick * 10, 1e-4, None)  # Per nm
            image = ax.pcolormesh((z - middle) / 10, edges, density, cmap=HEAT, norm=LogNorm(1e-3, 0.3), rasterized=True)
            for place in places:
                ax.axvline((place - middle) / 10, color=ORANGE, linewidth=1)
            ax.grid(False)
            ax.set(xlim=(-60, 60), ylim=(0, 20), xlabel='Across the rows (nm)', ylabel='Time (ps)',
                   title=f'{label}, 2.7 nm pores, 1.1 nm necks')
        fig.colorbar(image, ax=axes[0, 1], label='Share of the energy per nm', extend='both', pad=0.02)

        ax = axes[0, 2]
        for rows, color in SHADES.items():
            table = packets(folder, 'small', rows)
            for kind, style in (('wave', '-'), ('ray', '--')):
                ax.plot(table['time_ps'], table[key('L1.8', kind, 'stack')], style, color=color,
                        linewidth=2 if kind == 'wave' else 1.3)
            ax.annotate(f'{rows} rows', (40, table[key('L1.8', 'wave', 'stack')][-1]), (4, 0), textcoords='offset points',
                        va='center', annotation_clip=False)
        ax.plot([], [], color=MUTED, linewidth=2, label='Waves')
        ax.plot([], [], '--', color=MUTED, linewidth=1.3, label='Particles')
        ax.set(xlim=(0, 40), ylim=(0, 1.02), xlabel='Time (ps)', ylabel='Energy between the first and the last row',
               title='(c) The same wave, 1.9 nm pores, 1.8 nm necks')
        ax.legend(loc='lower left')

        ax = axes[1, 0]
        for n, (packet, _) in enumerate(WAVELENGTHS):
            for m, (rows, color) in enumerate(SHADES.items()):
                table = packets(folder, 'small', rows)
                x = n + 0.24 * (m - 1)
                ax.bar(x, left(table, packet, 'wave', 20), 0.21, color=color, label=f'{rows} rows' if n == 0 else None)
                ax.plot([x - 0.1, x + 0.1], [left(table, packet, 'ray', 20)] * 2, color=ORANGE, linewidth=2,
                        label='particles' if n == 0 and m == 2 else None)
        ax.set_xticks(range(4), [name for _, name in WAVELENGTHS])
        ax.grid(axis='x', visible=False)
        ax.set(ylim=(0, 1.3), yticks=np.arange(0, 1.1, 0.2), ylabel='Energy left after 20 ps',
               title='(d) By wavelength, 1.9 nm pores, 1.8 nm necks')
        ax.legend(loc='upper center', ncols=4, columnspacing=1, handlelength=1.2)

        for ax, case, label in ((axes[1, 1], 'narrow', '(e) HCACF without collisions, 1.1 nm necks'), (axes[1, 2], 'small', '(f) The same, 1.8 nm necks')):
            even, uneven = (read(folder, f'correlation.{case}.{name}.csv') for name in ('even', 'uneven'))
            ax.axhline(0, color=MUTED, linewidth=0.8)
            for table, column, color, text in ((even, 'wave', BLUE, 'Waves, equal gaps'),
                                               (uneven, 'wave', AQUA, 'Waves, uneven gaps'),
                                               (even, 'ray', ORANGE, 'Particles, equal gaps')):
                ax.plot(table['time_ps'], table[column] / even['ray'][0], color=color, linewidth=2, label=text)
            ax.set(xlim=(0, 10), ylim=(-0.2, 1), xlabel='Correlation time (ps)', ylabel='HCACF over its value at time 0',
                   title=label)
            ax.legend(loc='upper right')
        fig.savefig(figure, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:])
