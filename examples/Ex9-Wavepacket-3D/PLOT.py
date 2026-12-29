"""
Plot the tables of PACKET.py

usage: PLOT.py [tables] [figures] [extension]        by default Datafiles, the figs folder of the repository and png

Draws wavepacket_3d.
"""

import gzip
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SHADES = LinearSegmentedColormap.from_list('shades', ['#ffffff', '#b7d3f6', '#5598e7', '#256abf', '#0d366b'])
CASES = {'ge-L0': 'L, 0°', 'ge-L35': 'L, 35°', 'ge-T0': 'T, 0°', 'ge-T35': 'T, 35°'}
LINES = {'longitudinal': '-', 'transverse': (0, (4, 2))}
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.linewidth': 0.7,
         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False, 'legend.fontsize': 7,
         'legend.handlelength': 1.6, 'mathtext.default': 'regular', 'pdf.fonttype': 42, 'savefig.dpi': 400}


def table(folder, name):
    """Columns of a table by name. Those that are not numbers are text"""
    path = Path(folder) / name
    text = gzip.open(path, 'rt').read() if name.endswith('gz') else path.read_text()
    header, *rows = text.splitlines()
    result = {}
    for key, column in zip(header.split(','), zip(*(row.split(',') for row in rows))):
        try:
            result[key] = np.array(column, dtype=float)
        except ValueError:
            result[key] = np.array(column)

    return result


def unrolled(folder, name, chosen):

    """
    Kinetic energy at some frames in one map, with the periodic images along x put where the packet really is: each point
    goes to the image that is closest to the center of a beam

    Returns z, x and the map, and the beams: side, kind, energy and path of the center from the interface on
    """

    packet, waves, data = (table(folder, f'{name}-{x}') for x in ('packet.csv', 'beams.csv', 'map.csv.gz'))
    packet = {key: value[0] for key, value in packet.items()}
    shape = [int(data[a].max()) + 1 for a in ('frame', 'z', 'x')]
    maps = np.zeros((shape[0], 60, shape[2]))
    maps[tuple(data[a].astype(int) for a in ('frame', 'z', 'x'))] = data['share']
    edge, width = packet['edge'], packet['width']
    z = edge + np.concatenate([packet['layer_silicon'] * (2 * np.arange(30) - 59),
                               packet['layer_germanium'] * (2 * np.arange(30) + 1)])
    x = (np.arange(4 * shape[2]) + 0.25) * width / shape[2] - 1.5 * width  # The packet starts at 0

    start = maps[0].sum(axis=1) @ z
    hit = (edge - start) / packet['vz_angstrom_per_ps']
    place = packet['vx_angstrom_per_ps'] * hit
    beams = [(waves['side'][i], waves['kind'][i], waves['energy'][i],
              np.array([waves[f'refracted_v{a}_angstrom_per_ps'][i] for a in 'zx'])) for i in range(len(waves['side']))]
    beams = [beam for beam in beams if beam[2] > 0.02 and np.isfinite(beam[3][0])]
    wide = np.zeros((60, len(x)))
    for frame in chosen:
        time = frame * packet['time_ps'] / (shape[0] - 1)
        for rows, side in ((slice(0, 30), 'reflected'), (slice(30, 60), 'transmitted')):
            centers = [np.array([edge, place]) + (time - hit) * beam[3] for beam in beams if beam[0] == side]
            if time < hit:
                centers = [np.array([start, 0]) + time * np.array([packet['vz_angstrom_per_ps'],
                                                                   packet['vx_angstrom_per_ps']])]
            distance = np.min([np.hypot(z[rows, None] - c[0], x - c[1]) for c in centers], axis=0)
            image = np.argmin(distance.reshape(30, 4, -1), axis=1)
            mask = np.arange(4)[:, None] == image[:, None]
            part = (maps[frame, rows][:, None] * mask).reshape(30, -1)
            wide[rows] = np.maximum(wide[rows], part)

    return z, x, wide, dict(start=start, hit=(edge, place), beams=beams, crossing=hit, step=packet['time_ps'] / 4,
                            packet=packet)


def paths(ax, tables, name, incoming, chosen):
    """Map of the kinetic energy, and the lines that the group velocities of incoming and refracted waves give"""
    z, x, wide, path = unrolled(tables, name, chosen)
    ax.pcolormesh(z, x, wide.T ** 0.5, cmap=SHADES, shading='gouraud', rasterized=True)
    edge, place = path['hit']
    ax.axvline(edge, color=MUTED, linewidth=0.7)
    ax.plot([path['start'], edge], [0, place], color=INK, linewidth=0.8, linestyle=LINES[incoming])
    rest = chosen[-1] * path['step'] - path['crossing']
    for side, kind, energy, velocity in path['beams']:
        end = path['hit'] + velocity * rest
        ax.plot([edge, end[0]], [place, end[1]], color=INK, linewidth=0.8, linestyle=LINES[kind])
        away = 1 if side == 'transmitted' else -1
        text = f'{100 * energy:.0f} % {kind[0].upper()}' + (f"\n{chosen[-1] * path['step']:.3g} ps" if away > 0 else '')
        ax.annotate(text, end, xytext=(38 if away > 0 else -21, 0), color=INK, fontsize=7,
                    textcoords='offset points', ha='left' if away > 0 else 'right', va='center')
    for frame in chosen[:-1]:
        time = frame * path['step']
        ax.annotate(f'{time:.3g} ps', (path['start'] + time * path['packet']['vz_angstrom_per_ps'],
                                       time * path['packet']['vx_angstrom_per_ps']), xytext=(0, -31), color=INK, fontsize=7,
                    textcoords='offset points', ha='center')
    for name, z in (('Si', edge - 5), ('Ge', edge + 5)):
        ax.annotate(name, (z, 0.03), xycoords=('data', 'axes fraction'), ha='right' if name == 'Si' else 'left', color=INK)


def main(tables=HERE / 'Datafiles', figures=HERE.parents[1] / 'figs', extension='png'):

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.4), layout='constrained')
        for ax, name, kind, frames, title in zip(axes[0], ('ge-L35', 'ge-T35'), LINES, ((0, 1, 3), (0, 1, 4)),
                                                 ('(a) Longitudinal packet at an angle',
                                                  '(b) Transverse packet at an angle')):
            paths(ax, tables, name, kind, frames)
            ax.set(aspect='equal', xlim=(0, 320), ylim=(-60, 220), xlabel='z ($\\AA$)', ylabel='x ($\\AA$)')
            ax.set_title(title)

        ax = axes[1, 0]
        data = table(tables, 'bulk-T111.csv')
        for number, (what, marker, color, text) in enumerate((('way', 'o', BLUE, 'Way of the center'),
                                                              ('width', '^', ORANGE, 'Width'))):
            for axis, line in (('x', '-'), ('z', (0, (4, 2)))):
                ax.plot(data['time_ps'], data[f'exact_{what}_{axis}'], color=color, linewidth=1, linestyle=line)
                ax.plot(data['time_ps'], data[f'lammps_{what}_{axis}'], marker, color=color, markersize=4,
                        markeredgecolor='white', markeredgewidth=0.4)
                if (what, axis) == ('width', 'x'):
                    continue  # The same as along z in the plot
                label = 'Width, x and z' if what == 'width' else f'{text}, {axis}'
                ax.annotate(label, (data['time_ps'][-1], data[f'exact_{what}_{axis}'][-1]), xytext=(5, 0),
                            textcoords='offset points', va='center', fontsize=7, color=INK)
        ax.set(xlim=(-0.05, 2.35), xticks=[0, 0.4, 0.8, 1.2, 1.6], ylim=(-2, 45), xlabel='Time (ps)', ylabel=r'Distance ($\AA$)')
        ax.set_title('(c) Transverse packet along [111] in silicon')

        ax = axes[1, 1]
        for place, (name, text) in enumerate(CASES.items()):
            packet = table(tables, f'{name}-packet.csv')
            ax.bar(place - 0.18, packet['kinetic_share'], 0.34, color=BLUE, label='LAMMPS' if place == 0 else None)
            ax.bar(place + 0.18, packet['green'], 0.34, color=ORANGE, label="Green's function" if place == 0 else None)
            ax.annotate(f"{packet['kinetic_share'][0]:.3f}  {packet['green'][0]:.3f}", (place, packet['green'][0]),
                        xytext=(0, 5), textcoords='offset points', ha='center', fontsize=6.5, color=INK)
        ax.set(xticks=range(len(CASES)), xticklabels=CASES.values(), ylim=(0, 1.25), yticks=np.linspace(0, 1, 6),
               ylabel='Transmission')
        ax.tick_params(axis='x', length=0)
        ax.legend(loc='upper center', ncols=2)
        ax.set_title('(d) Share of the energy that passes')
        fig.savefig(Path(figures) / f'wavepacket_3d.{extension}')
        plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:])
