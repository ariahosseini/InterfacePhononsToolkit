"""
Participation ratio of the modes of the Si/Ge and Si/SiC structures, from the output of in.relax

    python PARTICIPATION.py participation_ratio.png     # in the folder with dump.* and hessian.*.bin
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from STRUCTURE import SYSTEMS, num_silicon

from util.lammps_io import read_dump
from util.participation_ratio import (
    atomic_participation_ratio,
    atomic_share,
    local_sum,
    normal_modes,
    participation_ratio,
)

THZ = 2e12*np.pi  # [rad/s]
NEAR = 5.5  # Atoms closer to an interface than this belong to it [angstrom], one conventional cell of Si on each side
NAMES = dict(ge="Si/Ge", sic="Si/SiC")
TOP = dict(ge=17, sic=35)  # Largest frequency of the maps [THz]
# Distances over which the Tersoff file switches a bond off, R - D to R + D [angstrom], Si/SiC only
SWITCH = {(1, 1): (2.7, 3.0), (2, 2): (1.8, 2.1), (1, 2): (2.2046, 2.51)}
INK, MUTED = "#191919", "#666666"
RAMP = LinearSegmentedColormap.from_list("ramp", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.constrained_layout.use": True, "savefig.dpi": 200, "savefig.facecolor": "white", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "legend.fontsize": 8, "axes.axisbelow": True})


def load(name):

    """
    Atom types, positions [angstrom] with the first interface at z = 0, box edges [angstrom], and the hessian [1/s^2]
    """

    frame = next(read_dump(f"dump.{name}"))
    types, positions = frame["atoms"][:, 1].astype(int), frame["atoms"][:, 2:5]
    box = frame["bounds"][:, 1] - frame["bounds"][:, 0]
    silicon = num_silicon(name)
    positions[:, 2] -= (positions[:silicon, 2].max() + positions[silicon:, 2].min())/2
    size = 3*len(types)

    return types, positions, box, -1e24*np.fromfile(f"hessian.{name}.bin").reshape(size, size)


def on_switched_bonds(types, positions, box):

    """
    True for atoms with a neighbor at a distance where the Tersoff cutoff function falls from 1 to 0
    """

    delta = positions[:, None] - positions[None]
    distance = np.linalg.norm(delta - box*np.round(delta/box), axis=2)
    pair = np.sort(np.stack(np.broadcast_arrays(types[:, None], types[None]), -1), axis=2)
    switched = np.zeros(distance.shape, dtype=bool)
    for kinds, (low, high) in SWITCH.items():
        switched |= (pair == kinds).all(axis=2) & (distance > low) & (distance < high)

    return switched.any(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure")
    path = parser.parse_args().figure

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), width_ratios=(1.25, 1))
    for (ax_map, ax_pr), name, letters in zip(axes, NAMES, ("ab", "cd")):
        types, positions, box, hessian = load(name)
        frequency, vectors = normal_modes(hessian)
        thz = frequency/THZ
        masses = np.array(SYSTEMS[name]["masses"])[types - 1]
        ratio = atomic_share(frequency, vectors, masses)
        energy = atomic_share(frequency, vectors)
        total = participation_ratio(ratio)

        # Local participation ratio of layers, over its value for a motion that is the same everywhere
        z = positions[:, 2]
        layers = int(box[2]/2.7)
        edges = np.linspace(z.min() - 1e-6, z.max() + 1e-6, layers + 1)
        layer = np.digitize(z, edges) - 1
        local = local_sum(atomic_participation_ratio(ratio), layer, layers)
        local *= len(z)/np.bincount(layer, minlength=layers)[:, None]
        bins = np.arange(0, TOP[name] + 0.01, 0.2)
        column = np.digitize(thz, bins) - 1
        mean = np.full((layers, len(bins) - 1), np.nan)
        for i in range(len(bins) - 1):
            if np.any(column == i):
                mean[:, i] = local[:, column == i].mean(axis=1)
        image = ax_map.pcolormesh(bins, edges/10, mean, cmap=RAMP, vmin=0, vmax=1.5, rasterized=True)
        ax_map.axhline(0, color=INK, linewidth=0.8, linestyle="--")
        fig.colorbar(image, ax=ax_map, label="LPR of a layer / uniform motion", extend="max")
        material = NAMES[name].split("/")
        for text, height in zip(material, (0.06, 0.94)):
            ax_map.text(0.985, height, text, transform=ax_map.transAxes, ha="right", va="center", color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
        ax_map.set(title=f"({letters[0]}) {NAMES[name]}, local participation ratio", xlabel="Frequency (THz)",
                   ylabel="z (nm)", facecolor="#eeeeee")

        distance = np.abs(z[:, None] - [0, z[z > 0].max() + 0.7, z[z < 0].min() - 0.7]).min(axis=1)
        near = distance < NEAR
        share = energy[near].sum(axis=0)
        order = np.argsort(share)
        points = ax_pr.scatter(thz[order], total[order], c=share[order], s=5, cmap="viridis_r", vmin=0, vmax=1,
                               linewidths=0, rasterized=True)
        fig.colorbar(points, ax=ax_pr, label="Energy at the interfaces")
        ax_pr.set(title=f"({letters[1]}) {NAMES[name]}, participation ratio", xlabel="Frequency (THz)", ylabel="PR",
                  ylim=(0, 1.02), xlim=(0, None))

        print(f"{NAMES[name]}: {len(types)} atoms, box {box.round(3)} angstrom, lowest {thz[0]:.1e} THz, "
              f"highest {thz[-1]:.2f} THz")
        print(f"  {near.mean():.3f} of the atoms are near an interface; {np.sum(share > 0.5)} of {len(thz)} modes have "
              f"more than half of their energy there")
        for i in np.argsort(-share)[:8]:
            print(f"    {thz[i]:.3f} THz: energy at the interfaces {share[i]:.4f}, PR {total[i]:.4f}")
        if name == "sic":
            switched = on_switched_bonds(types, positions, box)
            print(f"  {switched.sum()} atoms have a neighbor within the cutoff range")
            for low, high in ((0, 20), (20, 30), (30, 40), (40, 100)):
                chosen = (thz >= low) & (thz < high)
                print(f"    {chosen.sum()} modes from {low} to {high} THz: mean energy on them "
                      f"{energy[switched][:, chosen].sum(axis=0).mean():.3f}")
            ax_pr.axvspan(40, thz[-1], color=MUTED, alpha=0.12, linewidth=0)
            ax_pr.text(0.5*(40 + thz[-1]), 0.9, "artifact of the\npotential cutoff", ha="center", va="top", color=INK,
                       fontsize=8)
    fig.savefig(path)


if __name__ == "__main__":
    main()
