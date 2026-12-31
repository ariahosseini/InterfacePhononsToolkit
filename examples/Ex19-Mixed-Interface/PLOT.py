"""
Plot the tables of TABLE.py

usage: PLOT.py [tables] [figure]        by default Datafiles and figs/mixed_interface.png of the repository

(a) Slices of a flat, a mixed and a rough interface, drawn from the same functions as the simulated ones. (b) Transmission
of all modes with the Tersoff potential, and with the forces of both crystals from density functional theory (DFT, "sige" of
MASSES.py). (c) Resistance of the interface alone against the width of the disorder, with the measured value.
"""

import csv
import gzip
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from interfacephonons.mixed_interface import interdiffusion_profile, mix, rough_height

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.linewidth': 0.7,
         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False, 'legend.fontsize': 7,
         'legend.handlelength': 1.6, 'mathtext.default': 'regular', 'savefig.dpi': 400}
MEASURED = 1e3 / np.array([244 + 99, 244, 244 - 66])  # [m^2 K/GW], arXiv:2105.14415
RMS_TO_WIDTH = 2.563  # From 10 to 90 % of the height distribution of a Gaussian surface


def rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else open(path)) as file:
        return list(csv.DictReader(file))


def slices(axes):
    """One plane of atoms, 4.7 nm wide, at the lattice constant of the box"""
    a, side = 5.558, 24
    x, z = (part.ravel() for part in np.meshgrid(np.arange(side * 1.0), np.arange(-12, 12) + 0.5))
    height = z * a / 4
    inside = x * a / np.sqrt(2) / 2 + (z % 2 > 1) * a / np.sqrt(2) / 4
    plane = np.array([[side * a / np.sqrt(2) / 2, 0], [0, 40.0]])
    rough = rough_height(np.column_stack([inside, 0 * inside]), plane, 2.8, 8.0, 3)
    kinds = [('Flat', height > 0), ('Mixed, 0.8 nm', mix(interdiffusion_profile(height, 8.0), z, 1)),
             ('Rough, 0.28 nm rms', height > rough)]
    for ax, (name, upper) in zip(axes, kinds):
        for mask, color in ((~upper, BLUE), (upper, ORANGE)):
            ax.scatter(inside[mask] / 10, height[mask] / 10, s=7, color=color, linewidths=0)
        ax.set(aspect='equal', xlim=(-0.2, 4.9), ylim=(-1.75, 1.75))
        ax.text(0, 1.72, name, fontsize=7.5, color=INK, va='bottom')
        ax.axis('off')
    axes[0].text(-0.35, 0.85, 'Ge', color=INK, ha='right', va='center')
    axes[0].text(-0.35, -0.85, 'Si', color=INK, ha='right', va='center')
    axes[2].plot([3.7, 4.7], [-1.78, -1.78], color=INK, lw=1.5, clip_on=False)
    axes[2].text(4.2, -1.9, '1 nm', ha='center', va='top', fontsize=7)


def spectra(ax, table):
    def mean(system, kind, column='transmission_1/nm2'):
        chosen = [r for r in table if r['system'] == system and r['kind'] == kind]
        omega = np.array(sorted({float(r['frequency_THz']) for r in chosen}))
        return omega, np.array([float(r[column]) for r in chosen]).reshape(-1, len(omega)).mean(axis=0)
    omega, silicon = mean('mix2', 'flat', 'modes_silicon_1/nm2')
    other = mean('mix2', 'flat', 'modes_other_1/nm2')[1]
    ax.fill_between(omega, np.minimum(silicon, other), color='#e9e9e9', lw=0, label='Most that can pass (Tersoff)')
    for system, kind, color, line, name in (
            ('mix2', 'flat', INK, '-', 'Flat'), ('mix6', 'd80', BLUE, '-', 'Mixed, 0.8 nm'),
            ('mix6', 'd300', ORANGE, '-', 'Mixed, 3 nm'), ('sige6', 'flat', INK, (0, (2, 1.5)), 'Flat, forces from DFT')):
        ax.plot(*mean(system, kind), color=color, lw=1.6, ls=line, label=name)
    ax.set(xlim=(0, 10.5), ylim=(0, 15.5), xlabel='Frequency (THz)', ylabel='Transmission of all modes (nm$^{-2}$)')
    ax.legend(loc='upper left')


def resistance(ax, table):
    low, middle, high = MEASURED
    ax.axhspan(low, high, color='#e9e9e9', lw=0)
    ax.text(0.13, high - 0.06, 'Measured, mixed over about 0.8 nm', color=MUTED, fontsize=7, va='top')
    room = [r for r in table if r['temperature_K'] == '300']
    for system, name in (('mix2', 'Flat'), ('sige6', 'Flat, forces from DFT')):
        flat = float(next(r for r in room if r['system'] == system and r['kind'] == 'flat')['R_m2K/GW'])
        ax.axhline(flat, color=INK, lw=1, ls='-' if system == 'mix2' else (0, (2, 1.5)))
        ax.text(0.13, flat + 0.05, name, color=INK, fontsize=7, va='bottom')
    for system, letter, color, marker, line, name in (
            ('mix', 'd', BLUE, 'o', '-', 'Mixed by interdiffusion (width 10 to 90 %)'),
            ('sige', 'd', BLUE, 'o', (0, (2, 1.5)), 'The same, forces from DFT'),
            ('mix', 'a', ORANGE, 's', '-', 'Layer of 1:1 alloy (thickness)'),
            ('mix', 'r', AQUA, '^', '-', 'Rough (2.56 times the rms height)')):
        points = {}
        for r in sorted(room, key=lambda r: r['system']):  # The larger cell counts
            if r['system'].startswith(system) and r['kind'][0] == letter and r['system'] != 'mix8':
                size = int(r['kind'][1:].split('l')[0]) / 100 * (RMS_TO_WIDTH if letter == 'r' else 1)
                points[size] = float(r['R_m2K/GW']), float(r['R_error'])
        x = sorted(points)
        y, error = np.transpose([points[size] for size in x])
        ax.errorbar(x, y, error, color=color, marker=marker, ms=4.5, lw=1.4, ls=line, capsize=2, label=name,
                    mfc='white' if system == 'sige' else color)
    ax.set(xscale='log', xlim=(0.12, 9), ylim=(1, 8.6), xlabel='Width of the disorder (nm)',
           ylabel='Resistance of the interface, R (m$^2$ K/GW)')
    ax.set_xticks([0.2, 0.5, 1, 2, 5], ['0.2', '0.5', '1', '2', '5'])
    ax.minorticks_off()
    ax.legend(loc='upper left')


def main(tables=HERE / 'Datafiles', figure=HERE.parents[1] / 'figs' / 'mixed_interface.png'):

    tables = Path(tables)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.2, 5.0))
        grid = fig.add_gridspec(2, 1, height_ratios=(1, 2.1), hspace=0.24, left=0.075, right=0.985, top=0.94, bottom=0.085)
        top = grid[0].subgridspec(1, 3, wspace=0.12).subplots()
        slices(top)
        left, right = grid[1].subgridspec(1, 2, wspace=0.2).subplots()
        spectra(left, rows(tables / 'total.csv.gz'))
        resistance(right, rows(tables / 'resistance.csv'))
        fig.text(0.01, 0.965, '(a)', fontsize=8.5)
        left.set_title('(b) Silicon to germanium, all angles')
        right.set_title('(c) 300 K')
        fig.savefig(figure)
        plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:])
