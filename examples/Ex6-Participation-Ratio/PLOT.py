"""
Draw the participation ratio of Si/Ge and Si/SiC from the tables that PARTICIPATION.py writes

    python PLOT.py                                  # figs/participation_ratio.png from the tables in Datafiles
    python PLOT.py run participation_ratio.png      # another folder and figure
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
INK, MUTED = "#191919", "#666666"
RAMP = LinearSegmentedColormap.from_list("ramp", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.constrained_layout.use": True, "savefig.dpi": 200, "savefig.facecolor": "white", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "legend.fontsize": 8, "axes.axisbelow": True})


def main(folder=HERE/"Datafiles", figure=HERE.parents[1]/"figs"/"participation_ratio.png"):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), width_ratios=(1.25, 1))
    systems = (("ge", ("Si", "Ge"), "ab"), ("sic", ("Si", "SiC"), "cd"))
    for (ax_map, ax_pr), (name, material, letters) in zip(axes, systems):
        thz, total, share = np.loadtxt(Path(folder)/f"modes.{name}.csv.gz", delimiter=",", skiprows=1).T
        table = np.loadtxt(Path(folder)/f"local.{name}.csv.gz", delimiter=",")
        bins = np.append(table[0, 1:], 2*table[0, -1] - table[0, -2])
        half = (table[2, 0] - table[1, 0])/2
        edges = np.append(table[1:, 0] - half, table[-1, 0] + half)
        label = "/".join(material)

        image = ax_map.pcolormesh(bins, edges/10, table[1:, 1:], cmap=RAMP, vmin=0, vmax=1.5, rasterized=True)
        ax_map.axhline(0, color=INK, linewidth=0.8, linestyle="--")
        fig.colorbar(image, ax=ax_map, label="LPR of a layer / uniform motion", extend="max")
        for text, height in zip(material, (0.06, 0.94)):
            ax_map.text(0.985, height, text, transform=ax_map.transAxes, ha="right", va="center", color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
        ax_map.set(title=f"({letters[0]}) {label}, local participation ratio", xlabel="Frequency (THz)",
                   ylabel="z (nm)", facecolor="#eeeeee")

        order = np.argsort(share)
        points = ax_pr.scatter(thz[order], total[order], c=share[order], s=5, cmap="viridis_r", vmin=0, vmax=1,
                               linewidths=0, rasterized=True)
        fig.colorbar(points, ax=ax_pr, label="Energy at the interfaces")
        ax_pr.set(title=f"({letters[1]}) {label}, participation ratio", xlabel="Frequency (THz)", ylabel="PR",
                  ylim=(0, 1.02), xlim=(0, None))
        if name == "sic":
            ax_pr.axvspan(40, thz[-1], color=MUTED, alpha=0.12, linewidth=0)
            ax_pr.text(0.5*(40 + thz[-1]), 0.9, "artifact of the\npotential cutoff", ha="center", va="top", color=INK,
                       fontsize=8)
    fig.savefig(figure)


if __name__ == "__main__":
    main(*sys.argv[1:])
