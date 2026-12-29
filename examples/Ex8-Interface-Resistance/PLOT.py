"""
Plot the tables of COLLECT.py

usage: PLOT.py [tables] [figures] [extension]        by default Datafiles, the figs folder of the repository and png

Draws transmission_directions_ge, transmission_directions_sic and interface_resistance.
"""

import gzip
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
MODES = {'001': [(2, 'LA', BLUE, 'o'), (0, 'TA', ORANGE, '^')],
         '110': [(2, 'LA', BLUE, 'o'), (0, 'TA, along [001]', ORANGE, '^'), (1, r'TA, along [1$\bar{1}$0]', AQUA, 's')],
         '111': [(2, 'LA', BLUE, 'o'), (0, 'TA', ORANGE, '^')]}
DIRECTIONS = {'001': BLUE, '110': ORANGE, '111': AQUA}
NAMES = {'ge': 'Ge', 'sic': '3C-SiC'}
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.linewidth': 0.7,
         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.minor.visible': True,
         'ytick.minor.visible': True, 'legend.frameon': False, 'legend.fontsize': 7, 'legend.handlelength': 1.6,
         'mathtext.default': 'regular', 'pdf.fonttype': 42, 'savefig.dpi': 400}
# Measured at room temperature [MW/m^2/K]: value, lower and upper error, source
MEASURED = {'ge': (244, 66, 99, 'Cheng et al. (2021)'), 'sic': (620, 0, 0, 'Cheng et al. (2022), [111]')}


def table(folder, name):
    """Columns of a table by name. The first three are text"""
    path = Path(folder) / name
    text = gzip.open(path, 'rt').read() if name.endswith('gz') else path.read_text()
    header, *rows = text.splitlines()
    columns = list(zip(*(row.split(',') for row in rows)))
    return {key: np.array(column, dtype=None if i < 3 else float)
            for i, (key, column) in enumerate(zip(header.split(','), columns))}


def chosen(data, **values):
    mask = np.ones(len(data['system']), dtype=bool)
    for key, value in values.items():
        mask &= data[key] == value
    return mask


def curves(data, x, y, grid, **values):
    """Mean, smallest and largest of all samples of a curve on a common grid"""
    mask = chosen(data, **values)
    result = []
    for sample in np.unique(data['sample'][mask]):
        if sample == 'cold' and values['system'] == 'sic':
            continue
        own = mask & (data['sample'] == sample)
        order = np.argsort(data[x][own])
        result.append(np.interp(grid, data[x][own][order], data[y][own][order], left=np.nan, right=np.nan))
    return np.mean(result, axis=0), np.min(result, axis=0), np.max(result, axis=0)


def transmission(folder, system, figure):

    modes, packets = table(folder, 'modes.csv.gz'), table(folder, 'packets.csv.gz')
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3), sharey=True, layout='constrained')
    top = {'ge': (12.5, 8.5), 'sic': (12.5, 20.5)}[system]
    for row, (side, name) in enumerate(((0, 'Si'), (1, NAMES[system]))):
        for column, direction in enumerate(MODES):
            ax = axes[row, column]
            for band, label, color, marker in MODES[direction]:
                key = dict(system=system, direction=direction, side=side, band=band)
                mask = chosen(modes, interface=0, **key)
                grid = np.linspace(modes['frequency_THz'][mask].min(), modes['frequency_THz'][mask].max(), 400)
                mean, low, high = curves(modes, 'frequency_THz', 'transmission', grid, interface=0, **key)
                ax.plot(grid, mean, color=color, linewidth=1.2, zorder=2)
                if system == 'sic':
                    ax.fill_between(grid, low, high, color=color, alpha=0.2, linewidth=0, zorder=1)
                points = chosen(packets, **key)
                ax.plot(packets['frequency_THz'][points], packets['transmission'][points], marker, color=color,
                        markersize=3.6, markeredgecolor='white', markeredgewidth=0.4, label=label, zorder=3)
            ax.set(xlim=(0, top[row]), ylim=(-0.02, 1.02))
            other = 'Si' if side else NAMES[system]
            ax.set_title(f'({"abcdef"[3 * row + column]}) {name} to {other}, [{direction}]')
            ax.legend(loc='upper right' if system == 'sic' else 'lower left', handletextpad=0.3, borderaxespad=0.4)
    for ax in axes[1]:
        ax.set_xlabel('Frequency (THz)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Transmission')
    fig.savefig(figure)
    plt.close(fig)


def resistance(folder, figure):

    total, values = table(folder, 'total.csv.gz'), table(folder, 'resistance.csv')
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), layout='constrained')
    for column, system in enumerate(NAMES):
        ax = axes[0, column]
        for direction, color in DIRECTIONS.items():
            grid = np.arange(0.05, 17, 0.1)
            smooth = np.exp(-(grid[:, None] - grid) ** 2 / 2 / 0.15 ** 2)
            smooth /= smooth.sum(axis=1, keepdims=True)
            shown = [curves(total, 'frequency_THz', key, grid, system=system, direction=direction, interface=0)[0]
                     for key in ('transmission_1/nm2', 'modes_silicon_1/nm2', 'modes_other_1/nm2')]
            least = np.minimum(shown[1], shown[2])
            ax.plot(grid, smooth @ least, color=color, linewidth=0.8, linestyle=(0, (3, 2)))
            ax.plot(grid, smooth @ shown[0], color=color, linewidth=1.3, label=f'[{direction}]')
        ax.plot([], [], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), label='upper limit')
        ax.set(xlim=(0, 17), ylim=(0, None), xlabel='Frequency (THz)', ylabel='Transmission of all modes (1/nm$^2$)',
               title=f'({"ab"[column]}) Si/{NAMES[system]}')
        ax.legend(loc='upper right')

        ax = axes[1, column]
        for direction, color in DIRECTIONS.items():
            kelvin = np.unique(values['temperature_K'])
            key = dict(system=system, direction=direction, interface=0)
            for name, line in (('R_m2K/GW', '-'), ('R_interface_m2K/GW', (0, (1, 1)))):
                mean, low, high = curves(values, 'temperature_K', name, kelvin, **key)
                ax.plot(kelvin, mean, color=color, linewidth=1.3, linestyle=line,
                        label=f'[{direction}]' if line == '-' else None)
                ax.fill_between(kelvin, low, high, color=color, alpha=0.2, linewidth=0)
        ax.plot([], [], color=MUTED, linewidth=1.3, linestyle=(0, (1, 1)), label='interface alone')
        h, below, above, source = MEASURED[system]
        error = [[1e3 / h - 1e3 / (h + above)], [1e3 / (h - below) - 1e3 / h]] if below else None
        ax.errorbar([300], [1e3 / h], yerr=error, fmt='D', color=INK, markersize=4, capsize=2, linewidth=0.8,
                    label=source)
        ax.set(xlim=(0, 1000), ylim=(0, 10), xlabel='Temperature (K)',
               ylabel='Thermal resistance (m$^2$ K/GW)', title=f'({"cd"[column]}) Si/{NAMES[system]}')
        ax.legend(loc='upper right')
    fig.savefig(figure)
    plt.close(fig)


def main(folder=HERE / 'Datafiles', figures=HERE.parents[1] / 'figs', extension='png'):

    with plt.rc_context(STYLE):
        for system in NAMES:
            transmission(folder, system, Path(figures) / f'transmission_directions_{system}.{extension}')
        resistance(folder, Path(figures) / f'interface_resistance.{extension}')


if __name__ == '__main__':
    main(*sys.argv[1:])
