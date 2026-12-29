"""
Plot the tables of SCATTER.py

usage: PLOT.py [tables] [figures] [extension]        by default Datafiles, the figs folder of the repository and png

Draws hole_scattering_maps (the kinetic energy in 2D), hole_scattering_atoms (the waves in 3D) and hole_scattering (the
shares that pass and return, and the energy between two holes).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from SCATTER import LATTICE, LAYER, MIDDLE, PICTURES, RADII, SIZE, STRUCTURES, centers  # noqa: E402

INK, MUTED = '#191919', '#666666'
BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#8a8a8a'
SHADES = LinearSegmentedColormap.from_list('shades', ['#ffffff', '#b7d3f6', '#5598e7', '#256abf', '#0d366b'])
SIGNS = LinearSegmentedColormap.from_list('signs', ['#0d4fa3', '#257de0', '#e9e9e9', '#f47230', '#a83c05'])
NAMES = {'none': 'No hole', 'small': 'One hole, 1.6 nm', 'large': 'One hole, 3.2 nm', 'small2': 'Two holes, 1.6 nm',
         'large2': 'Two holes, 3.2 nm'}
BETWEEN = 'Start between 3.2 nm holes'
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.linewidth': 0.7,
         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False, 'legend.fontsize': 7,
         'legend.handlelength': 1.6, 'mathtext.default': 'regular', 'pdf.fonttype': 42, 'savefig.dpi': 400}


def table(folder, case):
    """Columns of <case>-time.csv by name"""
    path = Path(folder) / f'{case}-time.csv'
    names = path.read_text().split('\n', 1)[0].split(',')

    return dict(zip(names, np.loadtxt(path, delimiter=',', skiprows=1).T))


def maps(tables, figures, extension, polarization='L', times=(0.1, 0.6, 1.4, 3.0)):
    """Kinetic energy in the plane of the holes, summed along them, at some times (columns) for each structure (rows)"""
    rows = [f'{s}-{polarization}' for s in ('small', 'large', 'small2', 'large2')] + ['large2-L-gap']
    fig, axes = plt.subplots(len(rows), len(times), figsize=(7.2, 4.7), sharex=True, sharey=True, layout='constrained')
    x = (np.arange(SIZE[0] + 1) - MIDDLE - 0.125) * LATTICE / 10
    z = (np.arange(SIZE[2] + 1) - 0.125) * LATTICE / 10
    for row, case in zip(axes, rows):
        structure = case.split('-')[0]
        data = np.load(Path(tables) / f'{case}-maps.npz')
        for ax, time in zip(row, times):
            image = data['kinetic'][np.argmin(np.abs(data['time'] - time))] * 1e-7 * 2 / (LATTICE / 10) ** 2
            shown = ax.pcolormesh(z, x, np.maximum(image, 1e-6), cmap=SHADES, norm=LogNorm(1e-5, 0.1), rasterized=True)
            for center in centers(structure):
                ax.add_patch(Circle((center[1] / 10, center[0] / 10 - MIDDLE * LATTICE / 10),
                                    RADII[STRUCTURES[structure][0]] / 10, facecolor='#d9d9d9', edgecolor=MUTED, linewidth=0.6))
            ax.set(aspect='equal', xlim=(LAYER * LATTICE / 10, (SIZE[2] - LAYER) * LATTICE / 10), ylim=(-6, 6))
            if case == rows[0]:
                ax.set_title(f'{time:g} ps', loc='center')
        row[0].set_ylabel('x (nm)')
        row[0].annotate(BETWEEN if case.endswith('gap') else NAMES[structure], (0.06, 0.95), xycoords='axes fraction', va='top', fontsize=7, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel('z (nm)')
    bar = fig.colorbar(shown, ax=axes, shrink=0.6, pad=0.01, extend='both')
    bar.set_label('Energy per area (share of the packet per nm²)')
    fig.savefig(Path(figures) / f'hole_scattering_maps.{extension}')
    plt.close(fig)


def cylinder(ax, center, radius, depth):
    """Surface of a hole, from the cut at y = 0 to y = depth, with z, y and x along the axes of the picture"""
    angle = np.linspace(0, 2 * np.pi, 61)
    z, x = center[1] + radius * np.cos(angle), center[0] + radius * np.sin(angle)
    y = np.array([0, depth])
    ax.plot_surface(np.tile(z, (2, 1)), np.tile(y[:, None], (1, 61)), np.tile(x, (2, 1)), color='#9a9a9a', alpha=0.45,
                    linewidth=0, shade=True, zorder=1)
    for place in y:
        ax.plot(z, np.full(61, place), x, color=MUTED, linewidth=0.7, zorder=5 if place == 0 else 0)


def picture(ax, structure, position, displacement, strong, zoom):
    """One 3D picture: atoms colored by their displacement, cut open through the center of the packet"""
    depth, half = SIZE[1] / 2 * LATTICE, 58
    low, high = LAYER * LATTICE, (SIZE[2] - LAYER) * LATTICE
    x, y, z = position.T / 100 - np.array([MIDDLE * LATTICE, depth, 0])[:, None]
    inside = (np.abs(x) < half) & (z > low) & (z < high)
    x, y, z, moved = x[inside], y[inside], z[inside], displacement[inside] * 1e-7
    color = SIGNS(0.5 + 0.5 * np.clip(moved / strong, -1, 1))
    color[:, 3] = np.clip(1.6 * np.abs(moved) / strong, 0.15, 1)
    for center in centers(structure):
        cylinder(ax, center - [MIDDLE * LATTICE, 0], RADII[STRUCTURES[structure][0]], depth)
    order = np.argsort(-y, kind='stable')
    ax.scatter(z[order], y[order], x[order], s=1.5, c=color[order], linewidths=0, depthshade=False, rasterized=True, zorder=3)
    ax.set(xlim=(low, high), ylim=(0, depth), zlim=(-half, half))
    ax.set_box_aspect((high - low, depth, 2 * half), zoom=zoom)
    ax.view_init(elev=22, azim=-68)
    ax.set_axis_off()
    for line in ([(low, 0, -half), (high, 0, -half), (high, depth, -half), (low, depth, -half), (low, 0, -half)],
                 [(low, depth, -half), (low, depth, half), (high, depth, half), (high, depth, -half)]):
        ax.plot(*np.transpose(line), color='#c8c8c8', linewidth=0.5, zorder=0)


def atoms(tables, figures, extension, polarization='L', shown=(1, 2, 3), strong=3e-4):
    """The waves of a packet in 3D at some of the times in PICTURES (columns) for each structure (rows)"""
    cases = [f'{s}-{polarization}' for s in ('small', 'large', 'large2')] + ['large2-L-gap']
    height = 1 / len(cases)
    fig = plt.figure(figsize=(7.2, 1.7 * len(cases)), layout='none')
    for i, case in enumerate(cases):
        structure = case.split('-')[0]
        data = np.load(Path(tables) / f'{case}-wave.npz')
        for j, number in enumerate(shown):
            ax = fig.add_axes([0.302 * j + 0.008, 1 - height * (i + 1) - 0.012, 0.29, height], projection='3d', computed_zorder=False)
            ax.patch.set_alpha(0)
            here = data['picture'] == number
            picture(ax, structure, data['position'][here], data['displacement'][here], strong, 1.32)
            fig.text(0.302 * j + 0.012, 0.982 - height * i, f'({"abcdefghijkl"[3 * i + j]}) '
                     f'{BETWEEN if case.endswith("gap") else NAMES[structure]}, '
                     f'{PICTURES[polarization][number]:g} ps', fontsize=8, color=INK)
            if i == j == 0:
                corner = np.array([215, 0, -50])
                for step, name in (((40, 0, 0), 'z'), ((0, 40, 0), 'y'), ((0, 0, 40), 'x')):
                    ax.quiver(*corner, *step, color=INK, linewidth=0.7, arrow_length_ratio=0.2)
                    ax.text(*(corner + 1.3 * np.array(step)), name, fontsize=7, color=INK, ha='center', va='center')
            for artist in [*ax.collections, *ax.lines]:
                artist.set_clip_on(False)  # The box is wider than the square that matplotlib draws in
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1e4 * strong, 1e4 * strong), SIGNS),
                       cax=fig.add_axes([0.935, 0.3, 0.012, 0.4]))
    bar.set_label(r'Displacement along ' + {'L': 'z', 'T': 'y'}[polarization] + r' (10$^{-4}$ $\AA$)', fontsize=7.5, labelpad=2)
    bar.ax.tick_params(labelsize=6.5)
    bar.outline.set_linewidth(0.5)
    fig.savefig(Path(figures) / f'hole_scattering_atoms.{extension}', dpi=260)
    plt.close(fig)


def smooth(values, width=5):
    """Running mean over 0.1 ps, about two periods, in which kinetic and potential energy of standing waves turn"""
    window = np.ones(width)

    return np.convolve(values, window, mode='same') / np.convolve(np.ones(len(values)), window, mode='same')


def shares(ax, tables, polarization):
    """Where the energy went, one bar for each structure"""
    kinds = (('reflected', BLUE), ('sideways', AQUA), ('transmitted', ORANGE))
    for place, structure in enumerate(NAMES):
        data, left = table(tables, f'{structure}-{polarization}'), 0
        for kind, color in kinds:
            value = data[kind][-1]
            ax.barh(place, value, left=left, height=0.62, color=color, edgecolor='white', linewidth=1.2,
                    label={'sideways': 'out of the gap'}.get(kind, kind).capitalize() if place == 0 else None)
            if value > 0.06:
                ax.text(left + value / 2, place, f'{100 * value:.0f} %', ha='center', va='center', fontsize=7, color=INK)
            left += value
    ax.set(yticks=range(len(NAMES)), yticklabels=NAMES.values(), xlim=(0, 1), ylim=(len(NAMES) - 0.5, -0.5),
           xticks=np.linspace(0, 1, 6), xlabel='Share of the energy')
    ax.tick_params(axis='y', length=0)


def between(ax, tables, cases):
    """Energy between the places of the two holes over time. cases: name, color, line and label"""
    for case, color, line, label in cases:
        data = table(tables, case)
        value = smooth(data['between'])
        shown = value > 1e-5
        ax.plot(data['time_ps'][shown], value[shown], color=color, linestyle=line, linewidth=1.3, label=label)
    ax.set(yscale='log', ylim=(1e-4, 30), yticks=10.0 ** np.arange(-4, 1), xlabel='Time (ps)', ylabel='Energy between the holes (share)')


def directions(ax, tables, polarization, width=10):
    """Energy by the angle at which it leaves, seen from the axis of the first hole, 0 is straight on. Both sides added"""
    x = (np.arange(SIZE[0]) + 0.5 - MIDDLE) * LATTICE - LATTICE / 8
    z = (np.arange(SIZE[2]) + 0.5 - 31) * LATTICE - LATTICE / 8
    angle = np.degrees(np.arctan2(np.abs(x)[:, None], z))
    edges = np.arange(0, 181, width)
    for structure, color in (('none', GRAY), ('small', ORANGE), ('large', BLUE)):
        with np.load(Path(tables) / f'{structure}-{polarization}-maps.npz') as data:
            energy = np.histogram(angle, edges, weights=data['absorbed'] * 1e-7)[0]
        ax.stairs(energy / energy.sum() / width, edges, color=color, linewidth=1.3, label=NAMES[structure])
    ax.set(xlim=(0, 180), xticks=np.arange(0, 181, 30), yscale='log', ylim=(1e-5, 0.1), xlabel='Angle (°)',
           ylabel='Energy per degree (share)')


def summary(tables, figures, extension):
    """Shares, directions, and the energy between two holes"""
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.4), layout='constrained')
    for ax, polarization, title in zip(axes[0], 'LT', ('(a) Longitudinal packet', '(b) Transverse packet')):
        shares(ax, tables, polarization)
        ax.set_title(title, pad=16)
    axes[0, 0].legend(loc='lower left', bbox_to_anchor=(-0.02, 0.985), ncols=3, borderaxespad=0, columnspacing=1)
    axes[0, 1].set_yticklabels([])
    for ax, polarization, title in zip(axes[1], 'LT', ('(c) Directions, longitudinal', '(d) Directions, transverse')):
        directions(ax, tables, polarization)
        ax.set_title(title)
    axes[1, 0].legend(loc='lower right')
    between(axes[2, 0], tables, [('none-L', GRAY, '-', 'No hole'), ('large-L', BLUE, (0, (4, 2)), NAMES['large']),
                                 ('large2-L', BLUE, '-', NAMES['large2']), ('small-L', ORANGE, (0, (4, 2)), NAMES['small']),
                                 ('small2-L', ORANGE, '-', NAMES['small2'])])
    axes[2, 0].set_title('(e) Packet from outside, longitudinal')
    between(axes[2, 1], tables, [('none-L-gap', GRAY, '-', 'No hole'), ('large2-L-gap', BLUE, '-', NAMES['large2']),
                                 ('small2-L-gap', ORANGE, '-', NAMES['small2'])])
    axes[2, 1].set_title('(f) Packet that starts between the holes')
    for ax in axes[2]:
        ax.legend(loc='upper center', ncols=2, columnspacing=1.2)
    fig.savefig(Path(figures) / f'hole_scattering.{extension}')
    plt.close(fig)


def main(tables=HERE / 'Datafiles', figures=HERE.parents[1] / 'figs', extension='png'):

    with plt.rc_context(STYLE):
        maps(tables, figures, extension)
        atoms(tables, figures, extension)
        summary(tables, figures, extension)


if __name__ == '__main__':
    main(*sys.argv[1:])
