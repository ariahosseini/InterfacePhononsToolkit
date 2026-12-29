"""
Plot the tables of TRANSMISSION.py

usage: PLOT.py [folder] [figure]        by default the tables in Datafiles and figs/Transmission_si_ge.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
SERIES = [('si', 2, 'from Si, longitudinal', '#257de0', 'o'), ('si', 0, 'from Si, transverse', '#00b894', '^'),
          ('ge', 2, 'from Ge, longitudinal', '#f47230', 's'), ('ge', 0, 'from Ge, transverse', '#f2a600', 'D')]


def main(folder=HERE / 'Datafiles', figure=HERE.parents[1] / 'figs' / 'Transmission_si_ge.png'):

    packets, curves = (np.genfromtxt(Path(folder) / name, delimiter=',', skip_header=1, dtype=None, encoding='utf-8')
                       for name in ('transmission.csv', 'green.csv'))
    style = {'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left', 'axes.spines.top': False,
             'axes.spines.right': False, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
             'ytick.color': MUTED, 'legend.frameon': False, 'legend.fontsize': 8, 'axes.grid': True,
             'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout='constrained')
        for side, band, label, color, marker in SERIES:
            packet, curve = (table[(table['f0'] == side) & (table['f1'] == band)] for table in (packets, curves))
            for ax, column in zip(axes, ('f3', 'f2')):
                order = np.argsort(curve[column])
                ax.plot(curve[column][order], curve['f4'][order], color=color, linewidth=1.4)
                ax.plot(packet[column], packet['f4'], marker, color=color, markersize=5.5, markeredgecolor='white',
                        markeredgewidth=0.7, label=label)
        axes[0].plot([], [], color=MUTED, linewidth=1.4, label="Green's function")
        axes[0].legend(loc='lower left')
        axes[0].set(xlabel='Wave vector of the incoming wave (1/nm)', ylabel='Transmission', xlim=(0, None),
                    ylim=(-0.03, 1.02), title='(a) Against the wave vector')
        axes[1].set(xlabel='Frequency (THz)', xlim=(0, 12), title='(b) Against the frequency')
        axes[1].annotate('transverse', (4.8, 0.45), (2.4, 0.45), color=INK, va='center')
        axes[1].annotate('longitudinal', (9.6, 0.45), (6.9, 0.45), color=INK, va='center')
        fig.savefig(figure, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:])
