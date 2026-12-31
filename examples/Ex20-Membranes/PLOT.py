"""
Draw figs/membranes.png from the results of MEMBRANES.py. About 4 minutes on 4 cores

    python PLOT.py
    python PLOT.py --phonons 1500 --out quick.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from MEMBRANES import NM, PLAIN, POINTS, THICKNESS, TIME, film, main, membrane, sample

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, SOLID = "#191919", "#666666", "#d9e6f5"
PITCHES = {160: "#84b9f3", 350: "#257de0", 500: "#0e3d7e"}  # [nm], one hue from light to dark
STYLE = {"aligned": ("Lattice, aligned", BLUE), "staggered": ("Lattice, staggered", ORANGE),
         "random": ("Random places", AQUA), "mixed": ("Random places, mixed sizes", YELLOW)}

plt.rcParams.update({
    "figure.constrained_layout.use": True, "savefig.dpi": 200, "savefig.facecolor": "white", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 8, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def draw_cell(ax, cell, title):
    """The pores of one cell and their copies, seen along the pores. Lengths in nm"""
    ax.set_facecolor(SOLID)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for x, y, radius in cell.pores/NM:
                ax.add_patch(Circle((x + i*cell.length/NM, y + j*cell.width/NM), radius, facecolor="white",
                                    edgecolor=MUTED, linewidth=0.8))
    ax.set(title=title, xlim=(0, cell.length/NM), ylim=(0, cell.width/NM), aspect="equal", xlabel="x (nm), heat flow",
           ylabel="y (nm)")
    ax.grid(False)


def draw_membranes(ax, holes, layout, color_of, line="-", label="{} nm"):
    """Conductivity over that without holes against the porosity, one line for each pitch"""
    for pitch, color in color_of.items():
        shapes = [shape for shape in holes if shape[:2] == (layout, pitch)]
        phi = [membrane(*shape).porosity for shape in shapes]
        ax.plot(phi, [holes[shape][0]/film(THICKNESS) for shape in shapes], line, color=color, label=label.format(pitch))
        if line == "-":
            kappa, error, _ = np.array([POINTS[shape] for shape in shapes]).T/PLAIN
            ax.errorbar(phi, kappa, error, fmt="o", color=color, markersize=5.5, elinewidth=1, markeredgecolor="white")


def figure(holes, strip, samples, disorder):
    """The figure from the results of MEMBRANES.main"""
    fig, ((ax_a, ax_s), (ax_cell, ax_acf)) = plt.subplots(2, 2, figsize=(10, 7.6))
    for ax, layout, letter in ((ax_a, "aligned", "a"), (ax_s, "staggered", "b")):
        draw_membranes(ax, holes, layout, PITCHES)
        if layout == "aligned":
            draw_membranes(ax, strip, layout, {500: PITCHES[500]}, "--", "{} nm, in a strip of 5 µm")
        ax.errorbar([], [], [], fmt="o", color=MUTED, markersize=5.5, elinewidth=1, label="Lacroix et al. [29]")
        ax.set(title=f"({letter}) Membranes of 145 nm, {layout} holes", xlabel="Porosity", xlim=(0, 0.68), ylim=(0, 1),
               ylabel=r"$\kappa/\kappa$ without holes")
        ax.legend(title="Pitch. Lines: this toolkit", loc="lower left", alignment="left")

    draw_cell(ax_cell, sample(0.37), f"(c) Holes as in [30], porosity 37 %: {samples[0.37].mean():.1f} W/(m K)")
    for kind, (label, color) in STYLE.items():
        acf = np.array([one[2] for one in disorder[kind]])
        error = np.sqrt(np.sum([one[3]**2 for one in disorder[kind]], axis=0))/len(acf)
        kappa = np.mean([one[0] for one in disorder[kind]])
        ax_acf.plot(1e12*TIME, acf.mean(axis=0), color=color, label=f"{label}: {kappa:.1f} W/(m K)")
        ax_acf.fill_between(1e12*TIME, acf.mean(axis=0) - error, acf.mean(axis=0) + error, color=color, alpha=0.2, linewidth=0)
    ax_acf.axhline(0, color=MUTED, linewidth=0.8)
    ax_acf.set(title="(d) HCACF without membrane surfaces, porosity 13 %", xlabel="Correlation time (ps)", xlim=(0, 40),
               ylabel="HCACF over its start", ylim=(-0.15, 0.6))
    ax_acf.legend(loc="upper right")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phonons", type=int, default=3000)
    parser.add_argument("--out", default=Path(__file__).parents[2]/"figs"/"membranes.png")
    options = parser.parse_args()
    figure(*main(options.phonons)).savefig(options.out)
