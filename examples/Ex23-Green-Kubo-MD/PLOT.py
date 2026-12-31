"""
Draw the tables of COMPARE.py: molecular dynamics against the ray tracing

    python PLOT.py small                         # reads run/small-*.csv, writes run/small.png
    python PLOT.py small --out figure.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
TITLES = {"none": "No pores", "aligned": "Aligned pores", "staggered": "Staggered pores"}
MODELS = {"rays": ("Ray tracing, default", BLUE, "-"), "mirror": ("Ray tracing, mirrors", AQUA, "-"),
          "published": ("Ray tracing, published model", ORANGE, "--")}

plt.rcParams.update({
    "figure.constrained_layout.use": True, "savefig.dpi": 200, "savefig.facecolor": "white", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 8, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def read(folder, size):
    """The tables that are there, {layout: columns by name}"""
    files = {layout: Path(folder)/f"{size}-{layout}.csv" for layout in TITLES}
    return {layout: np.genfromtxt(file, delimiter=",", names=True) for layout, file in files.items() if file.exists()}


def running_integral(time, acf):
    """Integral from 0 by the trapezoidal rule"""
    return np.append(0, np.cumsum((acf[1:] + acf[:-1])/2*np.diff(time)))


def figure(tables):
    """One column for each layout: the auto-correlation, and its integral, the conductivity"""
    fig, axes = plt.subplots(2, len(tables), figsize=(3.6*len(tables) + 0.4, 6.2), squeeze=False, sharex=True)
    for column, (layout, table) in zip(axes.T, tables.items()):
        time = table["time_ps"]
        for ax, name in zip(column, ("md", "kappa")):
            mean, error = table[name], table[f"{name}_se"]
            ax.fill_between(time, mean - error, mean + error, color=MUTED, alpha=0.35, linewidth=0)
            ax.plot(time, mean, color=INK, linewidth=1.2, label="Molecular dynamics")
            ax.axhline(0, color=MUTED, linewidth=0.8)
        for model, (label, color, line) in MODELS.items():
            if layout == "none" and model != "rays":
                continue  # All models are the same without pores
            column[0].plot(time, table[model], line, color=color, label=label)
            column[1].plot(time, running_integral(time, table[model]), line, color=color)
        column[0].set_title(TITLES[layout])
        column[1].set(xlabel="Correlation time (ps)", xlim=(0, time[-1]))
    axes[0, 0].set_ylabel("HCACF (W/(m K ps))")
    axes[1, 0].set_ylabel("Integral, conductivity (W/(m K))")
    axes[0, -1].legend()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("size", choices=("test", "small", "paper"))
    parser.add_argument("--folder", type=Path, default=HERE/"run")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    found = read(args.folder, args.size)
    if not found:
        raise SystemExit(f"no tables of {args.size} in {args.folder}. Run COMPARE.py first")
    figure(found).savefig(args.out or args.folder/f"{args.size}.png")
