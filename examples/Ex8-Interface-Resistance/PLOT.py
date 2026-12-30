"""
Plot the tables of COLLECT.py

usage: PLOT.py [tables] [figures] [extension]        by default Datafiles, the figs folder of the repository and png

Draws transmission_directions_ge, transmission_directions_sic and interface_resistance. Cases that are not in the
tables stay empty.
"""

import gzip
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
# Band, color and symbol. Along [001] and [111] the two transverse bands are the same, along [110] they are not
MODES = {'001': [(2, BLUE, 'o'), (0, ORANGE, '^')], '110': [(2, BLUE, 'o'), (0, ORANGE, '^'), (1, AQUA, 's')],
         '111': [(2, BLUE, 'o'), (0, ORANGE, '^')]}
LABELS = ['Longitudinal', 'Transverse (in [110]: polarized along [001])', r'Transverse, polarized along [1$\bar{1}$0]']
DIRECTIONS = {'001': BLUE, '110': ORANGE, '111': AQUA}
NAMES = {'ge': 'Ge', 'sic': '3C-SiC'}
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.linewidth': 0.7,
         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.minor.visible': True,
         'ytick.minor.visible': True, 'legend.frameon': False, 'legend.fontsize': 7, 'legend.handlelength': 1.6,
         'mathtext.default': 'regular', 'pdf.fonttype': 42, 'savefig.dpi': 400}
# Measured at room temperature [MW/m^2/K]: value, lower and upper error, source (arXiv:2105.14415 and doi:10.1038/s41467-022-
# 34943-w, with the error that arXiv:2401.09212 gives for it)
MEASURED = {'ge': (244, 66, 99, 'Cheng et al. (2021)'), 'sic': (620, 123, 123, 'Cheng et al. (2022), [111]')}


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
    """Mean, smallest and largest of a curve on a common grid. For Si/SiC, over all annealed samples and interfaces"""
    mask = chosen(data, **values)
    if values['system'] == 'sic':
        mask &= data['sample'] != 'cold'
    result = []
    for sample, interface in sorted(set(zip(data['sample'][mask], data['interface'][mask]))):
        own = mask & (data['sample'] == sample) & (data['interface'] == interface)
        order = np.argsort(data[x][own])
        result.append(np.interp(grid, data[x][own][order], data[y][own][order], left=np.nan, right=np.nan))
    return np.mean(result, axis=0), np.min(result, axis=0), np.max(result, axis=0)


def transmission(folder, system, figure):

    modes, packets = table(folder, 'modes.csv.gz'), table(folder, 'packets.csv.gz')
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey=True, layout='constrained')
    top = {'ge': (12.5, 8.5), 'sic': (12.5, 20.5)}[system]
    for row, (side, name) in enumerate(((0, 'Si'), (1, NAMES[system]))):
        for column, direction in enumerate(MODES):
            ax = axes[row, column]
            for band, color, marker in MODES[direction]:
                key = dict(system=system, direction=direction, side=side, band=band)
                mask = chosen(modes, interface=0, **key)
                if not mask.any():
                    continue
                grid = np.linspace(modes['frequency_THz'][mask].min(), modes['frequency_THz'][mask].max(), 400)
                mean, low, high = curves(modes, 'frequency_THz', 'transmission', grid, interface=0, **key)
                ax.plot(grid, mean, color=color, linewidth=1.2, zorder=2)
                if system == 'sic':
                    ax.fill_between(grid, low, high, color=color, alpha=0.2, linewidth=0, zorder=1)
                points = chosen(packets, **key)
                ax.plot(packets['frequency_THz'][points], packets['transmission'][points], marker, color=color,
                        markersize=3.6, markeredgecolor='white', markeredgewidth=0.4, zorder=3)
            ax.set(xlim=(0, top[row]), ylim=(-0.02, 1.02))
            other = 'Si' if side else NAMES[system]
            ax.set_title(f'({"abcdef"[3 * row + column]}) {name} to {other}, [{direction}]')
            ax.xaxis.set_major_locator(plt.MultipleLocator({12.5: 3, 8.5: 2, 20.5: 5}[top[row]]))
    # Color shows the mode, line or symbol the method. The legend fills its columns first: modes above, methods below
    colors = [Patch(color=color) for _, color, _ in MODES['110']]
    line = plt.Line2D([], [], color=MUTED, linewidth=1.2)
    symbols = tuple(plt.Line2D([], [], color=MUTED, linewidth=0, marker=marker, markersize=3.6, markeredgecolor='white',
                               markeredgewidth=0.4) for _, _, marker in MODES['110'])
    fig.legend([colors[0], line, colors[1], symbols, colors[2]],
               [LABELS[0], "Line: Green's function (NEGF)", LABELS[1], 'Symbols: wavepackets (LAMMPS)', LABELS[2]],
               loc='outside upper center', ncols=3, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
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
        done = {key: color for key, color in DIRECTIONS.items() if chosen(values, system=system, direction=key).any()}
        for direction, color in done.items():
            grid = np.arange(0.05, 17, 0.1)
            smooth = np.exp(-(grid[:, None] - grid) ** 2 / 2 / 0.15 ** 2)
            smooth /= smooth.sum(axis=1, keepdims=True)
            shown = [curves(total, 'frequency_THz', key, grid, system=system, direction=direction)[0]
                     for key in ('transmission_1/nm2', 'modes_silicon_1/nm2', 'modes_other_1/nm2')]
            shown = np.nan_to_num(shown)  # Above the last frequency of the table nothing travels
            least = np.minimum(shown[1], shown[2])
            ax.plot(grid, smooth @ least, color=color, linewidth=0.8, linestyle=(0, (3, 2)))
            ax.plot(grid, smooth @ shown[0], color=color, linewidth=1.3, label=f'[{direction}]')
        ax.plot([], [], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), label='all modes that could pass')
        ax.set(xlim=(0, 17), ylim=(0, 18), xlabel='Frequency (THz)', ylabel='Transmission of all modes (1/nm$^2$)',
               title=f'({"ab"[column]}) Si/{NAMES[system]}')
        ax.legend(loc='upper right')

        ax = axes[1, column]
        for direction, color in done.items():
            kelvin = np.unique(values['temperature_K'])
            key = dict(system=system, direction=direction)
            for name, line in (('R_m2K/GW', '-'), ('R_interface_m2K/GW', (0, (1, 1)))):
                mean, low, high = curves(values, 'temperature_K', name, kelvin, **key)
                ax.plot(kelvin, mean, color=color, linewidth=1.3, linestyle=line,
                        label=f'[{direction}]' if line == '-' else None)
                ax.fill_between(kelvin, low, high, color=color, alpha=0.2, linewidth=0)
        ax.plot([], [], color=MUTED, linewidth=1.3, linestyle=(0, (1, 1)), label='interface alone')
        h, below, above, source = MEASURED[system]
        error = [[1e3 / h - 1e3 / (h + above)], [1e3 / (h - below) - 1e3 / h]]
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
