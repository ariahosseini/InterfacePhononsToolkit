"""
Plot the tables of MAP.py

usage: PLOT.py [tables] [figures] [extension]        by default Datafiles, the figs folder of the repository and png

Draws transmission_angle (transmission against frequency and angle), transmission_plane_ge and transmission_plane_sic (at
one frequency, over the wave vectors in the plane) and transmission_angle_heat (long waves against elasticity, and the
angles that carry the heat).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from interfacephonons.interface_conductance import landauer_conductance

HERE = Path(__file__).resolve().parent
INK, MUTED, EMPTY = '#191919', '#666666', '#ececec'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
MAP = LinearSegmentedColormap.from_list('blues', ['#fff7ec', '#fdbb84', '#ef6548', '#990000', '#3b0010'])
CASES = {'ge-001-cold': ('Si', 'Ge', '[001]'), 'sic-001-1': ('Si', 'SiC', '[001]'), 'sic-111-1': ('Si', 'SiC', '[111]')}
GROUPS = ['Transverse', 'Longitudinal']
THZ = 2e12 * np.pi
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.linewidth': 0.7,
         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False, 'legend.fontsize': 7,
         'mathtext.default': 'regular', 'pdf.fonttype': 42, 'savefig.dpi': 300}


def table(folder, case):
    """Columns of angles.csv.gz"""
    return np.loadtxt(Path(folder) / f'angles.{case}.csv.gz', delimiter=',', skiprows=1).T


def heat(folder, case, side=0, kelvin=300.0):

    """
    Conductance [W/m^2/K] in each interval of angles, the part that keeps the in-plane wave vector, and what it would be if
    every phonon passed

    :returns
        angle: np.ndarray
            Middle of the intervals [degrees]
        parts: np.ndarray
            Shape (3, len(angle))
    """

    sides, _, frequency, angle, modes, value, kept = table(folder, case)
    omega, place = np.unique(frequency, return_inverse=True)
    middle, column = np.unique(angle, return_inverse=True)
    own = sides == side
    total = np.zeros((3, len(middle), len(omega)))
    for part, weight in zip(total, (modes * value, modes * kept, modes)):
        np.add.at(part, (column[own], place[own]), weight[own])

    return middle, landauer_conductance(omega * THZ, total, 100.0, kelvin)  # Modes per nm^2, so an area of 1 nm^2


def grid(columns, side, group):
    """Transmission by angle (rows) and frequency (columns), with the edges of both"""
    sides, groups, frequency, angle, _, value, _ = columns
    middle, height = np.unique(angle), np.unique(frequency)
    own = (sides == side) & (groups == group)
    result = np.full((len(middle), len(height)), np.nan)
    result[np.searchsorted(middle, angle[own]), np.searchsorted(height, frequency[own])] = value[own]
    edges = [np.append(x - (x[1] - x[0]) / 2, x[-1] + (x[1] - x[0]) / 2) for x in (height, middle)]
    return *edges, result


def angles(folder, figure):

    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.6), sharey=True, layout='constrained')
    for row, (case, (lower, upper, direction)) in enumerate(CASES.items()):
        columns = table(folder, case)
        for column in range(4):
            ax, side, group = axes[row, column], column // 2, column % 2
            x, y, value = grid(columns, side, group)
            shown = ax.pcolormesh(x, y, value, cmap=MAP, vmin=0, vmax=1, rasterized=True)
            ax.set_facecolor(EMPTY)
            end = x[1:][np.isfinite(value).any(axis=0)].max()
            ax.set(xlim=(0, end), ylim=(0, 90), yticks=[0, 30, 60, 90])
            names = (lower, upper)[::1 if side == 0 else -1]
            ax.set_title(f'({"abcdefghijkl"[4 * row + column]}) {names[0]} to {names[1]} {direction}, {"TL"[group]}')
    for ax in axes[-1]:
        ax.set_xlabel('Frequency (THz)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Angle of the energy (°)')
    fig.colorbar(shown, ax=axes, label='Transmission', shrink=0.6, aspect=30)
    fig.savefig(figure)
    plt.close(fig)


def planes(folder, case, figure):

    maps = np.load(Path(folder) / f'plane.{case}.npz')
    lower, upper, direction = CASES[case]
    frequencies = sorted({float(key.split('-')[2]) for key in maps})
    fig, axes = plt.subplots(4, len(frequencies), figsize=(7.2, 5.9), layout='constrained')
    for row in range(4):
        side, group = row // 2, row % 2
        for column, frequency in enumerate(frequencies):
            ax = axes[row, column]
            key = f'{side}-{group}-{frequency:g}'
            ax.set(xticks=[], yticks=[], aspect='equal', facecolor=EMPTY)
            if key in maps:
                value = np.where(maps[key] == 255, np.nan, maps[key] / 100)
                shown = ax.imshow(value.T, origin='lower', cmap=MAP, vmin=0, vmax=1, extent=(-1, 1, -1, 1),
                                  interpolation='nearest')
            else:
                ax.set(xlim=(-1, 1), ylim=(-1, 1))
                ax.text(0, 0, 'no phonons', ha='center', va='center', color=MUTED)
            if row == 0:
                ax.set_title(f'{frequency:g} THz', loc='center')
        names = (lower, upper)[::1 if side == 0 else -1]
        axes[row, 0].set_ylabel(f'{names[0]} to {names[1]}\n{GROUPS[group].lower()}')
    fig.colorbar(shown, ax=axes, label='Transmission', shrink=0.6, aspect=30)
    fig.savefig(figure)
    plt.close(fig)


def summary(folder, figure):

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), layout='constrained')
    long = np.loadtxt(Path(folder) / 'elastic.ge-001-cold.csv', delimiter=',', skiprows=1).T
    lattice = np.loadtxt(Path(folder) / 'long.ge-001-cold.csv', delimiter=',', skiprows=1).T
    ax = axes[0]
    for wave, color, name in ((2, BLUE, 'longitudinal'), (0, ORANGE, 'transverse')):
        for side, style, marker in ((0, '-', 'o'), (1, (0, (3, 2)), 's')):
            own = (long[0] == side) & (long[1] == wave)
            ax.plot(long[2][own], long[4][own], linestyle=style, color=color, linewidth=1.2,
                    label=f'{("Si to Ge", "Ge to Si")[side]}, {name}')
            own = (lattice[0] == side) & (lattice[1] == wave)
            ax.plot(lattice[2][own], lattice[4][own], marker, color=color, markersize=3.5, markeredgecolor='white',
                    markeredgewidth=0.4)
    ax.set(xlim=(0, 90), ylim=(-0.02, 1.55), xticks=[0, 30, 60, 90], yticks=[0, 0.5, 1], ylabel='Transmission',
           xlabel='Angle of the wave vector (°)', title='(a) Long waves at Si/Ge')
    ax.legend(loc='upper left', ncols=1)
    for ax, content in zip(axes[1:], ('share', 'transmission')):
        for (case, (lower, upper, direction)), color in zip(CASES.items(), (BLUE, ORANGE, AQUA)):
            middle, (passed, kept, arriving) = heat(folder, case)
            width = middle[1] - middle[0]
            edges = np.append(middle - width / 2, middle[-1] + width / 2)
            if content == 'share':
                ax.plot(edges, np.append(0, np.cumsum(passed)) / passed.sum(), color=color, linewidth=1.3,
                        label=f'{lower}/{upper} {direction}')
            else:
                mask = arriving > 1e-3 * arriving.sum()
                ax.plot(middle[mask], (passed / arriving)[mask], color=color, linewidth=1.3)
                ax.plot(middle[mask], (kept / arriving)[mask], color=color, linewidth=1, linestyle=(0, (3, 2)))
        ax.set(xlim=(0, 90), xticks=[0, 30, 60, 90], xlabel='Angle of the energy in Si (°)')
    x = np.linspace(0, 90, 91)
    axes[1].plot(x, np.sin(np.radians(x)) ** 2, color=MUTED, linewidth=0.9, linestyle=(0, (1, 1)),
                 label=r'$\sin^2$ of the angle')
    axes[1].set(ylim=(0, 1), ylabel='Share of the heat below this angle', title='(b) Heat at 300 K')
    axes[1].legend(loc='upper left')
    axes[2].plot([], [], color=MUTED, linewidth=1.3, label='all')
    axes[2].plot([], [], color=MUTED, linewidth=1, linestyle=(0, (3, 2)), label='not diffracted')
    axes[2].set(ylim=(0, 1), ylabel='Transmission, by heat', title='(c) From Si, 300 K')
    axes[2].legend(loc='upper right')
    fig.savefig(figure)
    plt.close(fig)


def main(folder=HERE / 'Datafiles', figures=HERE.parents[1] / 'figs', extension='png'):

    figures = Path(figures)
    with plt.rc_context(STYLE):
        angles(folder, figures / f'transmission_angle.{extension}')
        planes(folder, 'ge-001-cold', figures / f'transmission_plane_ge.{extension}')
        planes(folder, 'sic-001-1', figures / f'transmission_plane_sic.{extension}')
        summary(folder, figures / f'transmission_angle_heat.{extension}')


if __name__ == '__main__':
    main(*sys.argv[1:])
