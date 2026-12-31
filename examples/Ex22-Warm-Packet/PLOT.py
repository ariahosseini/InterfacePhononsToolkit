"""
Plot the tables of WARM.py

usage: PLOT.py [folder] [figure]        by default the tables in Datafiles and figs/warm_packet.png

Draws the figure, and next to it <figure>_atoms: the same packet in 3D, every dot an atom.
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
SIGNS = LinearSegmentedColormap.from_list('signs', ['#0d4fa3', '#257de0', '#e9e9e9', '#f47230', '#a83c05'])
DIAMETER = 19.2  # Of the pores [angstrom]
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


def pore(ax, x, depth):

    """Surface of a pore at z = 0, with z, y and x along the axes of the picture"""

    angle, y = np.linspace(0, 2 * np.pi, 61), np.array([0, depth])
    z, x = DIAMETER / 2 * np.cos(angle), x + DIAMETER / 2 * np.sin(angle)
    ax.plot_surface(np.tile(z, (2, 1)), np.tile(y[:, None], (1, 61)), np.tile(x, (2, 1)), color='#9a9a9a', alpha=0.6,
                    linewidth=0, shade=True, zorder=1)
    for place in y:
        ax.plot(z, np.full(61, place), x, color=MUTED, linewidth=0.8, zorder=5 if place == 0 else 0)


def picture(ax, position, displacement, box, pores, half, strong):

    """One 3D picture: atoms colored by their displacement along z. The crystal goes on up, down, and along the pores"""

    depth, high = displacement.shape[0] * box[1], pores * box[0] / 2
    shifts = np.arange(pores) - (pores - 1) / 2
    for shift in shifts:
        pore(ax, shift * box[0], depth)
    x, y, z = position.T
    x = np.concatenate([np.tile(x, len(displacement)) + shift * box[0] for shift in shifts])
    y = np.tile(np.add.outer(np.arange(len(displacement)) * box[1], y).ravel(), pores)
    z, moved = np.tile(z, len(displacement) * pores), np.tile(displacement.ravel(), pores)
    seen = (np.abs(moved) > 0.1 * strong) & (np.abs(z) < half)
    x, y, z, moved = x[seen], y[seen], z[seen], moved[seen]
    color = SIGNS(0.5 + 0.5 * np.clip(moved / strong, -1, 1))
    color[:, 3] = np.clip(1.6 * np.abs(moved) / strong, 0.1, 1)
    order = np.argsort(-y, kind='stable')
    ax.scatter(z[order], y[order], x[order], s=1.7, c=color[order], linewidths=0, depthshade=False, rasterized=True, zorder=3)
    ax.set(xlim=(-half, half), ylim=(0, depth), zlim=(-high, high))
    ax.set_box_aspect((2 * half, depth, 2 * high), zoom=2.05)
    ax.view_init(elev=22, azim=-68)
    ax.set_axis_off()
    for line in ([(-half, 0, -high), (half, 0, -high), (half, depth, -high), (-half, depth, -high), (-half, 0, -high)],
                 [(-half, depth, -high), (-half, depth, high), (half, depth, high), (half, depth, -high)]):
        ax.plot(*np.transpose(line), color='#c8c8c8', linewidth=0.6, zorder=0)


def atoms(folder, figure, pores=4, half=225, strong=0.006):

    """The packet in 3D at four times (rows): at 0 K, in one snapshot at 300 K, and as the mean over all of them"""

    with np.load(Path(folder) / 'atoms.row.npz') as data, plt.rc_context(STYLE):
        columns = (('cold', 'At 0 K'), ('one', 'One snapshot at 300 K'), ('mean', 'Mean of 16 snapshots at 300 K'))
        times, box, position = data['time'], data['box'], data['position'].astype(float)
        periods = data['one'].shape[1]
        height = 0.93 / len(times)
        fig = plt.figure(figsize=(11, 7.2), layout='none')
        for j, (name, title) in enumerate(columns):
            fig.text(0.31 * j + 0.02, 0.97, title, fontsize=11, color=INK)
            for i, time in enumerate(times):
                values = 1e-5 * data[name][i].astype(float)
                values = values if name == 'one' else np.tile(values, (periods, 1))
                ax = fig.add_axes([0.31 * j, 0.945 - height * (i + 1), 0.31, height], projection='3d', computed_zorder=False)
                ax.patch.set_alpha(0)
                picture(ax, position, values, box, pores, half, strong)
                fig.text(0.31 * j + 0.2, 0.93 - height * i, f'({"abcdefghijkl"[3 * i + j]}) {time:g} ps', fontsize=9, color=INK)
                if i == j == 0:
                    corner = np.array([110, 0, -55])
                    for step, label in (((40, 0, 0), 'z'), ((0, 40, 0), 'y'), ((0, 0, 40), 'x')):
                        ax.quiver(*corner, *step, color=INK, linewidth=0.8, arrow_length_ratio=0.2)
                        ax.text(*(corner + 1.3 * np.array(step)), label, fontsize=8, color=INK, ha='center', va='center')
                for artist in [*ax.collections, *ax.lines]:
                    artist.set_clip_on(False)
        bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1e3 * strong, 1e3 * strong), SIGNS),
                           cax=fig.add_axes([0.945, 0.3, 0.012, 0.4]), extend='both')
        bar.set_label(r'Displacement along z (10$^{-3}$ $\AA$)')
        fig.savefig(Path(figure).with_stem(f'{Path(figure).stem}_atoms'), dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    chosen = sys.argv[1:] or (HERE / 'Datafiles', HERE.parents[1] / 'figs' / 'warm_packet.png')
    main(*chosen)
    atoms(*chosen)
