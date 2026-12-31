"""
Plot the tables of SUPERLATTICE.py and NANOCOMPOSITE.py

usage: PLOT.py [tables] [figure]        by default Datafiles and figs/composites.png of the repository

(a) Conductivity across Si/Ge superlattices against the period. (b) Silicon with germanium spheres or wires, and
superlattices, against the area of the interfaces per volume. (c) Temperature through one period. (d) Heat current
auto-correlation. All at 300 K.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA, VIOLET, PINK = '#257de0', '#f47230', '#00b894', '#7a4fd0', '#d6457f'
DARK, LIGHT = '#134a8c', '#6aaaf0'  # Two periods in the same model
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.linewidth': 0.7,
         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False, 'legend.fontsize': 7,
         'legend.handlelength': 1.8, 'mathtext.default': 'regular', 'savefig.dpi': 400}
DASHED = (0, (2.5, 1.8))


def rows(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def columns(table, names, **chosen):
    """Columns of the rows in which all "chosen" have the given values, as numbers, shape (columns, rows)"""
    return np.array([[float(row[name]) for name in names] for row in table
                     if all(row[key] == value for key, value in chosen.items())]).T


def superlattices(ax, table):
    for model, color, marker, line, name in (('waves', BLUE, 'o', '-', 'Every phonon, S matrix'),
                                             ('angles', ORANGE, 's', '-', 'Isotropic crystals, transmission by angle'),
                                             ('diffuse', AQUA, '^', '-', 'Isotropic crystals, diffuse mismatch'),
                                             ('series', MUTED, None, DASHED, 'Resistances in series')):
        period, kappa, error = columns(table, ('period_nm', 'kappa', 'kappa_se'), model=model)
        ax.errorbar(period, kappa, error if marker else None, color=color, marker=marker, ms=4, lw=1.5, ls=line, label=name)
    ax.set(xscale='log', yscale='log', xlabel='Period (nm)', ylabel='Conductivity across, W/(m K)', ylim=(1, 200))
    ax.legend(loc='upper left')


def composites(ax, layers, table):
    chosen = dict(order='cubic', model='angles')
    for shape, color, marker, name in (('sphere', VIOLET, 'o', 'Spheres'), ('cylinder', PINK, 'D', 'Wires')):
        area, kappa, error = columns(table, ('area_1/nm', 'kappa', 'kappa_se'), shape=shape, fraction='0.2', **chosen)
        ax.errorbar(area, kappa, error, color=color, marker=marker, ms=4, lw=1.5, label=f'{name}, 20 % germanium')
    area, kappa, error = columns([row for row in table if row['fraction'] != '0.2'], ('area_1/nm', 'kappa', 'kappa_se'),
                                 shape='sphere', **chosen)
    ax.errorbar(area, kappa, error, color=VIOLET, marker='o', ms=4, ls='', mfc='white', label='Spheres of 10 nm, 5 to 40 %')
    period, kappa, error = columns(layers, ('period_nm', 'kappa', 'kappa_se'), model='angles')
    ax.errorbar(2 / period, kappa, error, color=ORANGE, marker='s', ms=4, lw=1.5, label='Superlattices, 50 % germanium')
    ax.set(xscale='log', yscale='log', xlabel='Interface area per volume (nm$^{-1}$)', ylabel='Conductivity, W/(m K)',
           ylim=(3, 300))
    ax.legend(loc='lower left')


def profiles(ax, table):
    """Temperature over the drop in one period. The middle of the silicon layer is at 0"""
    for period, color in (('10', DARK), ('100', LIGHT)):
        size = float(period)
        for crystal, middle in (('Si', 0.0), ('Ge', 0.5)):
            place, extra = columns(table, ('place', 'temperature_nm'), period_nm=period, crystal=crystal)
            x = middle + place / 2
            ax.plot(x, x + extra / size, color=color, lw=1.6, label=f'Period {period} nm' if crystal == 'Si' else None)
    ax.axvline(0.25, color=MUTED, lw=0.7, ls=DASHED)
    ax.text(0, 0.72, 'Si', ha='center')
    ax.text(0.5, 0.72, 'Ge', ha='center')
    ax.set(xlim=(-0.25, 0.75), ylim=(-0.1, 0.8), xlabel='Place over the period',
           ylabel='Temperature over its drop in a period')
    ax.legend(loc='upper left', bbox_to_anchor=(0, 0.88))


def correlations(ax, table):
    for model, period, color, name in (('waves', '10', DARK, 'S matrix, period 10 nm'),
                                       ('waves', '100', LIGHT, 'S matrix, 100 nm'),
                                       ('diffuse', '10', AQUA, 'Diffuse mismatch, 10 nm')):
        time, acf, error = columns(table, ('time_ps', 'acf_W/m/K/ps', 'acf_se'), model=model, period_nm=period)
        ax.fill_between(time, (acf - error) / acf[0], (acf + error) / acf[0], color=color, alpha=0.25, lw=0)
        ax.plot(time, acf / acf[0], color=color, lw=1.3, label=name)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set(xlim=(0, 20), ylim=(-0.1, 1), xticks=range(0, 21, 5), xlabel='Time (ps)', ylabel='HCACF across the layers')
    ax.legend(loc='upper right')


def main(tables=HERE / 'Datafiles', figure=HERE.parents[1] / 'figs' / 'composites.png'):

    tables = Path(tables)
    layers = rows(tables / 'superlattice.csv')
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
        fig.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.08, hspace=0.33, wspace=0.22)
        superlattices(axes[0, 0], layers)
        composites(axes[0, 1], layers, rows(tables / 'nanocomposite.csv'))
        profiles(axes[1, 0], rows(tables / 'profile.csv'))
        correlations(axes[1, 1], rows(tables / 'correlation.csv'))
        for ax, title in zip(axes.flat, ('(a) Si/Ge superlattices', '(b) Germanium in silicon', '(c) Temperature in one period',
                                         '(d) Heat current autocorrelation')):
            ax.set_title(title)
        fig.savefig(figure)
        plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:])
