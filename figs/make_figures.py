"""
Draw the figures of README.md that come from the Python code of the toolkit

    python figs/make_figures.py                       # all of them, a few minutes on 4 cores
    python figs/make_figures.py emission mismatch     # only these

kinetic_energy.png is not drawn here. It needs LAMMPS: run "run.sh 2" in examples/Ex1-Phonon-Wavepacket.
participation_ratio.png and Transmission_si_ge.png are drawn by PLOT.py in examples/Ex6-Participation-Ratio and
examples/Ex7-Transmission, from stored tables.

Nothing is fitted. Ray tracing is in units where the group velocity and the mean lifetime are 1; seeds are fixed. It uses the
defaults of the toolkit unless a label says "published": cosine emission, energy that is emitted again in the crystal, and all
collisions within a palisade.
"""

import argparse
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from interfacephonons.autocorrelation_func import acf_fft
from interfacephonons.confined_conductivity import (
    film_cross_plane,
    film_in_plane,
    sphere,
    stack_cross_plane,
    wire_circular,
)
from interfacephonons.dynam import acoustic_phonon, brillouin_zone_modes, dynamical_matrix, phonon_bands, wavepacket
from interfacephonons.hcacf_analysis import scattering_strength
from interfacephonons.mismatch_models import acoustic_mismatch, diffuse_mismatch, full_band_diffuse_mismatch
from interfacephonons.normal_scattering import (
    NormalSpectrum,
    callaway_conductivity,
    drift_conductivity,
    pore_drift_acf,
    pore_drift_table,
)
from interfacephonons.palisade import meet_row, mirror
from interfacephonons.phonon_ensemble import _emit, scatter, simulate_ensemble
from interfacephonons.phonon_spectrum import (
    cumulative_conductivity,
    load_phono3py,
    load_silicon,
    matthiessen_suppression,
    multigray_acf,
    multigray_conductivity,
    suppression_table,
)
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_ray_tracing import PoreLattice, pore_spectrum_acf, pore_suppression_table, simulate_pores
from interfacephonons.ray_tracing import PT, PUBLISHED, random_half_space_direction
from interfacephonons.rough_surface import mean_specularity
from interfacephonons.scattering_limits import specular_wall_acf, wall_conductivity

HERE = Path(__file__).parent
SW_SILICON = HERE.parent / "examples" / "Ex15-Phonon-Spectrum" / "Datafiles"
SILICON_NORMAL = HERE.parent / "examples" / "Ex13-Normal-Collisions" / "Datafiles"
DATA = HERE.parent / "examples" / "Ex1-Phonon-Wavepacket" / "Datafiles"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#191919", "#666666"
HEAT = LinearSegmentedColormap.from_list("heat", ["#0b1c3d", "#1f5fb0", "#6fb1f2", "#f7f3e3"])
RAMP = LinearSegmentedColormap.from_list("ramp", ["#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.constrained_layout.use": True, "savefig.dpi": 200, "savefig.facecolor": "white", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 8, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})

MODELS = [("SpecWall", "Specular wall", BLUE, "o"), ("DiffWall", "Diffuse wall", ORANGE, "s"),
          ("SpecCyli", "Specular palisade", AQUA, "^"), ("DiffCyli", "Diffuse palisade", YELLOW, "D")]


def ensemble(job):

    """
    Values over their bulk value for one point, "job" is (mode, emission, alpha, kn, phonons, time_step, seed)
    """

    mode, emission, alpha, kn, phonons, time_step, seed = job
    result = simulate_ensemble(mode, 1.0, 1.0, 1/kn, alpha, phonons, emission, seed, time_step=time_step)
    return dict(time=result.time, acf=3*result.acf, acf_se=3*result.acf_se, kappa_time=3*result.kappa_time,
                kappa=3*result.kappa, kappa_se=3*result.kappa_se)


def run(jobs):
    with ProcessPoolExecutor() as pool:
        return list(pool.map(ensemble, jobs))


def occupancy(omega):

    """
    Mean occupancy and its variance [unit-less] for the dimensionless frequency hbar omega / (k_B T)
    """

    return 1/np.expm1(omega), np.exp(omega)/np.expm1(omega)**2


def fluctuations():

    fig, ((ax_n, ax_one, ax_acf), (ax_time, ax_rank, ax_occ)) = plt.subplots(2, 3, figsize=(10, 5.6))
    rng = np.random.default_rng(11)

    omega = 1.0
    ends = np.append(0, np.cumsum(rng.exponential(1.0, 60)))
    number = rng.geometric(1 - np.exp(-omega), 60) - 1  # P2 Eq. 7
    ax_n.stairs(number, ends, color=BLUE, linewidth=1.8, baseline=None)
    ax_n.axhline(occupancy(omega)[0], color=MUTED, linestyle="--", linewidth=1.2)
    ax_n.text(25.3, occupancy(omega)[0], r"$\langle n\rangle$", va="center", color=INK, clip_on=False)
    ax_n.set(xlim=(0, 25), ylim=(-0.2, 4), xlabel=r"Time $t/\bar\theta$", ylabel="Occupancy $n(t)$",
             title=r"(a) Random occupancy, $\tilde\omega=1$")

    theta, tau = 1.2, np.linspace(0, 2.5, 500)
    ax_one.stairs([0, 1, 0], [0, 0.3, 0.3 + theta, 2.5], color=BLUE, linewidth=1.8, baseline=None)
    ax_one.annotate("", (0.3, 0.5), (0.3 + theta, 0.5), arrowprops=dict(arrowstyle="<->", color=INK))
    ax_one.text(0.3 + theta/2, 0.55, r"$\theta$", ha="center")
    ax_one.set(ylim=(-0.05, 1.15), xlabel=r"Time $t/\bar\theta$", ylabel=r"$\Pi(t)$", title="(b) One fluctuation")

    ramp = np.maximum(theta - tau, 0)
    area = np.where(tau < theta, theta*tau - tau**2/2, theta**2/2)
    ax_acf.plot(tau, ramp, color=BLUE)
    ax_acf.plot(tau, area, color=ORANGE)
    ax_acf.text(0.32, 0.98, r"$A(\tau,\theta)/\bar\theta$")
    ax_acf.text(1.25, 0.8, r"$C(\tau,\theta)/\bar\theta^2\to\theta^2/2\bar\theta^2$")
    ax_acf.set(xlabel=r"Correlation time $\tau/\bar\theta$", title="(c) Its autocorrelation and integral")

    x = np.linspace(0, 10, 500)
    ax_time.plot(x, 1 - np.exp(-x), color=BLUE)
    ax_time.plot(x, 1 - (1 + x + x**2/2)*np.exp(-x), color=ORANGE)
    ax_time.text(1.0, 1.04, r"over correlation time $\tau$", fontsize=8)
    ax_time.text(3.4, 0.55, r"over lifetime $\theta$", fontsize=8)
    ax_time.set(xlabel=r"$\tau/\bar\theta$ or $\theta/\bar\theta$", ylabel=r"$\kappa/\kappa_\infty$", ylim=(0, 1.15),
                title="(d) Cumulative conductivity")

    f = np.linspace(0, 1 - 1e-9, 2000)
    log = np.log(1 - f)
    ax_rank.plot(f, f + (1 - f)*log*(1 - log/2), color=BLUE)
    log = np.log(0.07)
    ax_rank.plot(0.93, 0.93 + 0.07*log*(1 - log/2), "o", color=BLUE, markersize=7, markeredgecolor="white")
    ax_rank.annotate("the longest-lived 7 %\ncarry half of the heat", (0.92, 0.5), (0.12, 0.62), fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=MUTED))
    ax_rank.set(xlabel="Fraction $f$ of fluctuations, shortest first", ylabel=r"$\kappa(f)/\kappa_\infty$",
                title="(e) Few phonons carry most of the heat")

    n = np.arange(9)
    for omega, color, marker in ((0.5, BLUE, "o"), (1.0, ORANGE, "s"), (1.5, AQUA, "^")):
        mean, variance = occupancy(omega)
        share = np.cumsum(np.exp(-n*omega)*(1 - np.exp(-omega))*(n - mean)**2)/variance
        ax_occ.plot(n, share, color=color, marker=marker, markersize=5, linewidth=1.4,
                    label=rf"$\tilde\omega={omega}$, $\langle n\rangle={mean:.2f}$")
    ax_occ.legend(loc="lower right")
    ax_occ.set(xlabel="Occupancy $n$", ylabel=r"$\kappa(n)/\kappa_\infty$", ylim=(0, 1.05),
               title="(f) Share of occupancies up to $n$")
    return fig


def trajectory():

    """
    One phonon between specular walls, traced with interfacephonons.phonon_ensemble.scatter
    """

    kn, alpha, rng = 2.5, 0.85, np.random.default_rng(1)
    life, mu, x = 1.6, 0.8, 0.45  # Lifetime over mean lifetime, direction cosine, and birth place over d
    direction = np.array([[mu, 0.6, 0.0]])
    times, places, speeds = [0.0], [x], []
    while times[-1] < life:
        v = direction[0, 0]
        target = np.floor(x) + 1 if v > 0 else np.ceil(x) - 1
        flight = (target - x)/(v*kn)
        step = min(flight, life - times[-1])
        x = target if step == flight else x + v*kn*step
        times.append(times[-1] + step)
        places.append(x)
        speeds.append(v)
        direction = scatter(direction, "SpecWall", alpha, "cosine", rng)

    fig, (ax_x, ax_j, ax_acf) = plt.subplots(1, 3, figsize=(10, 2.9))
    for wall in range(int(np.floor(min(places))), int(np.ceil(max(places))) + 1):
        ax_x.axhline(wall, color=MUTED, linewidth=2.5, alpha=0.5)
    ax_x.plot(times, places, color=BLUE)
    ax_x.plot(times[0], places[0], "o", color=BLUE, markersize=8, markeredgecolor="white")
    ax_x.plot(times[-1], places[-1], "X", color=BLUE, markersize=9, markeredgecolor="white")
    ax_x.annotate("birth", (times[0], places[0]), (6, -12), textcoords="offset points")
    ax_x.annotate("annihilation", (times[-1], places[-1]), (4, 9), textcoords="offset points", ha="right")
    ax_x.grid(False)
    ax_x.set(xlabel=r"Time $t/\bar\theta$", ylabel="Position $x/d$", title="(a) Path between the walls (gray)")

    grid = np.linspace(0, 2, 4001)
    flux = np.where(grid < life, np.array([*speeds, 0])[np.minimum(np.searchsorted(times, grid, "right") - 1,
                                                                  len(speeds))], 0)
    ax_j.plot(grid, flux, color=BLUE)
    ax_j.axhline(0, color=MUTED, linewidth=0.8)
    ax_j.set(xlabel=r"Time $t/\bar\theta$", ylabel="$v_x/v_g$", title="(b) Heat flux along x")

    acf = acf_fft(grid, np.array([flux]*3))[0]
    ax_acf.plot(grid, acf, color=BLUE)
    integral = np.append(0, np.cumsum((acf[1:] + acf[:-1])/2*np.diff(grid)))
    ax_acf.plot(grid, integral, color=ORANGE)
    ax_acf.axhline(0, color=MUTED, linewidth=0.8)
    ax_acf.text(0.17, acf[0]*0.75, r"$A_{xx}(\tau)/(v_g^2\bar\theta)$")
    ax_acf.text(2.0, 0.22, r"$C_{xx}(\tau)/(v_g\bar\theta)^2$", ha="right", va="bottom")
    ax_acf.set(xlabel=r"Correlation time $\tau/\bar\theta$", title="(c) Autocorrelation and integral")
    return fig


def emission():

    fig, (ax_t, ax_b, ax_e) = plt.subplots(1, 3, figsize=(10, 3))

    chi = np.radians(np.linspace(0, 89.9, 500))
    for alpha, color in zip((0.2, 0.5, 0.8), RAMP([0.0, 0.5, 1.0])):
        ax_t.plot(np.degrees(chi), np.maximum(PT(chi, alpha), 0), color=color)
        ax_t.text(3, 1 - alpha + 0.025, rf"$\alpha={alpha}$")
    ax_t.set(xlabel=r"Angle to the x axis $\chi$ (deg)", ylabel=r"Transmission $T(\chi)$", ylim=(0, 1), xlim=(0, 90),
             title="(a) Palisade transmission")

    beta = np.linspace(-90, 90, 721)
    for angle, color, label in ((0, BLUE, r"$\chi=0$, no shadow"), (75, ORANGE, r"$\chi=75°$, $\alpha=0.5$")):
        lowest = max(1 - 2*np.cos(np.radians(angle))/0.5, -1) if np.cos(np.radians(angle)) < 0.5 else -1
        density = np.cos(np.radians(beta))/(1 - lowest)
        ax_b.plot(beta, np.where(np.sin(np.radians(beta)) >= lowest, density, 0), color=color, label=label)
    ax_b.legend(loc="upper left")
    ax_b.set(xlabel=r"Angle of incidence $\beta$ (deg)", ylabel=r"$P(\beta)$ (1/rad)", ylim=(0, 1.35), xlim=(-90, 90),
             title="(b) Where a cylinder is struck")

    rng = np.random.default_rng(0)
    cosine = np.linspace(0, 1, 50)
    for law, color, density in (("uniform", BLUE, np.ones(50)), ("cosine", ORANGE, 2*cosine)):
        drawn = [random_half_space_direction([1, 0, 0], law, rng)[0] for _ in range(20000)]
        ax_e.hist(drawn, 25, range=(0, 1), density=True, color=color, alpha=0.3)
        ax_e.plot(cosine, density, color=color, label=f'"{law}"')
    ax_e.legend(loc="upper left")
    ax_e.set(xlabel=r"Cosine to the surface normal, $\mu_n$", ylabel="Probability density", xlim=(0, 1),
             title="(c) Diffuse emission laws")
    return fig


def row_of_pores(job):

    """
    Rows of cylinders at Kn = 1, "job" is (mode, alpha, seed)

    :returns
        passed: list
            Share of an isotropic gas that gets through one row with the first collision only, and with all [unit-less]
        kappa: list
            kappa_x over the bulk and its standard error, with the first collision only, with all, and for resolved pores that
            are 33 times closer than the rows [unit-less], None for alpha = 1, where the pores of the lattice would touch
    """

    mode, alpha, seed = job
    rng = np.random.default_rng(seed)
    gas = _emit(np.tile([1.0, 0, 0], (200000, 1)), "cosine", rng)
    passed, kappa = [], []
    for second in (False, True):
        passed.append(np.mean(scatter(gas, mode, alpha, "cosine", rng, second)[:, 0] > 0))
        table = suppression_table(mode, alpha, [1.0], 40000, rng=rng, second_collision=second)
        kappa.append((table.suppression[0], table.suppression_se[0]))
    if 0 < alpha < 1:
        table = pore_suppression_table(PoreLattice(1, 0.03, 0.015*alpha), [1.0], 40000, float(mode == "SpecCyli"), rng=rng)
        kappa.append((table.suppression[0], table.suppression_se[0]))
    else:
        kappa.append(None)
    return passed, kappa


def palisade():

    """
    The second collision within a row of cylinders: one path, the share that gets through, and the conductivity
    """

    fig, (ax_path, ax_pass, ax_k) = plt.subplots(1, 3, figsize=(10.5, 3.7), width_ratios=[0.8, 1, 1])

    radius, height = 0.42, 0.335  # Of the cylinders and of the path that comes in, over the distance of the pores
    for z in (0, 1):
        ax_path.add_patch(plt.Circle((0, z), radius, facecolor="#dddddd", edgecolor=MUTED))
    normals = []

    def reflect(direction, normal):
        normals.append(normal[0, ::2])
        return mirror(direction, normal)

    class Fixed:  # In place of random numbers: the phonon hits, at the given height
        values = iter([0.0, (height/radius + 1)/2])

        def random(self, num):
            return np.full(num, next(self.values))

    out = meet_row(np.array([[1.0, 0, 0]]), 2*radius, reflect, Fixed())[0, ::2]
    centers = [np.array([0, 0]), np.array([0, 1]), np.array([0, 0]), np.array([0, 1])]
    places = [center + radius*normal for center, normal in zip(centers, normals)]
    path = np.array([[-0.95, height], *places, places[-1] + 0.62*out])
    ax_path.plot(*path[:-1].T, color=BLUE)
    ax_path.annotate("", path[-1], path[-2], arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.8, shrinkA=0))
    ax_path.plot(*np.array(places).T, "o", color=BLUE, markersize=6, markeredgecolor="white")
    along = (places[1] - places[0])/np.linalg.norm(places[1] - places[0])
    ax_path.annotate("", places[0] + 1.32*along, places[0],
                     arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=1.8, linestyle="--", shrinkA=0))
    ax_path.set(xlim=(-1, 1), ylim=(-0.5, 1.75), aspect="equal", xlabel="x", ylabel="z", xticks=[], yticks=[],
                title="(a) Path through a row")
    ax_path.grid(False)
    ax_path.legend([plt.Line2D([], [], color=ORANGE, linestyle="--"), plt.Line2D([], [], color=BLUE)],
                   ["first collision only", "all collisions"], loc="upper left", handlelength=1.6)

    alphas = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
    shown = MODELS[2:]
    jobs = [(mode, alpha, 100*m + a) for m, (mode, *_) in enumerate(shown) for a, alpha in enumerate(alphas)]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(row_of_pores, jobs))
    for m, (_, label, color, marker) in enumerate(shown):
        mine = results[m*len(alphas):(m + 1)*len(alphas)]
        for second, style in enumerate(("--", "-")):
            ax_pass.plot(alphas, [passed[second] for passed, _ in mine], style, color=color)
            ax_k.plot(alphas, [kappa[second][0] for _, kappa in mine], style, color=color)
        pores = np.array([(alpha, *kappa[2]) for alpha, (_, kappa) in zip(alphas, mine) if kappa[2]])
        ax_k.errorbar(*pores.T, fmt=marker, color=color, markersize=6, markeredgecolor="white")
        for alpha, (passed, kappa) in zip(alphas, mine):
            print(f"  {label}, alpha = {alpha}: through a row {passed[0]:.3f} -> {passed[1]:.3f}, kappa_x at Kn = 1 "
                  + ", ".join("" if k is None else f"{k[0]:.4f} +- {k[1]:.4f}" for k in kappa))
    ax_pass.set(title="(b) One row, isotropic gas", xlabel=r"$\alpha$", ylabel="Share that gets through", xlim=(0, 1.02),
                ylim=(0, 1.02))
    ax_k.set(title="(c) Conductivity, Kn = 1", xlabel=r"$\alpha$", ylabel=r"$\kappa_x/\kappa_\mathrm{bulk}$", xlim=(0, 1.02),
             ylim=(0, 1.02))
    handles = [plt.Line2D([], [], color=color, label=label) for _, label, color, _ in shown]
    handles += [plt.Line2D([], [], color=MUTED, linestyle="--", label="First collision only"),
                plt.Line2D([], [], color=MUTED, label="All collisions (default)")]
    ax_pass.legend(handles=handles, loc="lower left")
    ax_k.legend(handles=[plt.Line2D([], [], color=color, marker=marker, linestyle="", markeredgecolor="white", markersize=6,
                                    label=label.replace("palisade", "resolved pores")) for _, label, color, marker in shown],
                loc="upper right")
    return fig


def hcacf():

    alphas = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    jobs = [(mode, "cosine", alpha, 2.5, 20000, 0.005, 100*m + a)
            for m, (mode, *_) in enumerate(MODELS) for a, alpha in enumerate(alphas)]
    results = np.array(run(jobs)).reshape(4, 6)

    fig, axes = plt.subplots(2, 4, figsize=(10, 4.8), sharex=True, sharey="row")
    colors = RAMP(np.linspace(0, 1, 6))
    for column, (_, label, _, _) in enumerate(MODELS):
        for result, color in zip(results[column], colors):
            axes[0, column].plot(result["time"], result["acf"], color=color, linewidth=1.5)
            axes[1, column].plot(result["time"], result["kappa_time"], color=color, linewidth=1.5)
        for ax in axes[:, column]:
            ax.axhline(0, color=MUTED, linewidth=0.8)
        axes[0, column].set_title(label)
        axes[1, column].set_xlabel(r"Correlation time $\tau/\bar\theta$")
    axes[0, 0].set(ylabel=r"$A_{xx}(\tau)/A_\mathrm{bulk}(0)$", xlim=(0, 4))
    axes[1, 0].set(ylabel=r"$\kappa_x(\tau)/\kappa_\mathrm{bulk}$", ylim=(-0.06, 1.02))
    handles = [plt.Line2D([], [], color=c) for c in colors]
    fig.legend(handles, [rf"$\alpha={a:.1f}$" for a in alphas], loc="outside lower center", ncols=6)

    for (_, label, *_), row in zip(MODELS, results):
        last = row[-1]
        i = np.argmin(last["acf"])
        print(f"  {label}, Kn = 2.5, alpha = 1: dip {last['acf'][i]:.3f} +- {last['acf_se'][i]:.3f} at "
              f"{last['time'][i]:.2f}, kappa_x {last['kappa'][0]:.4f} +- {last['kappa_se'][0]:.4f}, "
              f"no pores: {row[0]['kappa'][0]:.3f} +- {row[0]['kappa_se'][0]:.3f}")
    return fig


def conductivity():

    alpha, kns = 0.5, np.logspace(-1, 1, 9)
    cases = [("SpecWall", "cosine", "Specular", BLUE, "o"), ("DiffWall", "cosine", "Diffuse, cosine", ORANGE, "s"),
             ("DiffWall", "uniform", "Diffuse, uniform", AQUA, "^"), ("SpecCyli", "cosine", "Specular", BLUE, "o"),
             ("DiffCyli", "cosine", "Diffuse, cosine", ORANGE, "s"),
             ("DiffCyli", "uniform", "Diffuse, uniform", AQUA, "^")]
    # The conductivity has no time-step error, so the time bins can be wide
    jobs = [(mode, law, alpha, kn, 20000, 0.5, 1000 + 100*c + k)
            for c, (mode, law, *_) in enumerate(cases) for k, kn in enumerate(kns)]
    results = np.array(run(jobs)).reshape(6, len(kns))

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey="row")
    fine = np.logspace(-1, 1, 100)
    for c, (mode, law, label, color, marker) in enumerate(cases):
        for row, axis in enumerate((0, 1)):
            ax = axes[row, c//3]
            values = np.array([r["kappa"][axis] for r in results[c]])
            errors = np.array([r["kappa_se"][axis] for r in results[c]])
            ax.errorbar(kns, values, errors, fmt=marker, color=color, markersize=6, markeredgecolor="white",
                        label=label)
            if c < 2:
                exact = [wall_conductivity(kn, alpha, "specular" if c == 0 else law)[axis] for kn in fine]
                ax.plot(fine, exact, color=color, linewidth=1.4)
                exact = [wall_conductivity(kn, alpha, "specular" if c == 0 else law)[axis] for kn in kns]
                print(f"  {mode} {law} axis {axis}: largest deviation {np.abs((values - exact)/errors).max():.1f} s.e.")
    axes[0, 0].set(title="(a) Walls, across", ylabel=r"$\kappa_x/\kappa_\mathrm{bulk}$", xscale="log", yscale="log")
    axes[0, 1].set_title("(b) Palisades, across")
    axes[1, 0].set(title="(c) Walls, along the walls", ylabel=r"$\kappa_y/\kappa_\mathrm{bulk}$", xlabel="Kn",
                   ylim=(0, 1.1))
    axes[1, 1].set(title="(d) Palisades, along the pores", xlabel="Kn")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend([*handles, plt.Line2D([], [], color=MUTED)], [*labels, "exact (walls)"], loc="outside lower center",
               ncols=4)
    return fig


def super_suppression():

    fig, (ax_acf, ax_c) = plt.subplots(1, 2, figsize=(9, 3.7))

    time = np.linspace(0, 3, 601)
    for alpha, color, job in ((0.5, BLUE, 1), (1.0, ORANGE, 2)):
        result = simulate_ensemble("SpecWall", 1.0, 1.0, 1/2.5, alpha, 20000, rng=job, **PUBLISHED)
        ax_acf.plot(result.time[::20], 3*result.acf[::20], "o", color=color, markersize=4, alpha=0.6)
        ax_acf.plot(time, specular_wall_acf(time, 2.5, alpha), color=color, linewidth=1.4, label=rf"$\alpha={alpha}$")
    ax_acf.axhline(0, color=MUTED, linewidth=0.8)
    ax_acf.legend(title="dots: Monte Carlo, lines: exact")
    ax_acf.set(xlim=(0, 3), xlabel=r"Correlation time $\tau/\bar\theta$", ylabel=r"$A_{xx}(\tau)/A_\mathrm{bulk}(0)$",
               title="(a) Published model, specular walls, Kn = 2.5")

    alphas, kn = np.arange(0.25, 0.96, 0.1), 10.0
    jobs = [(mode, "cosine", alpha, kn, 20000, 0.5, 2000 + 100*m + a)
            for m, (mode, *_) in enumerate(MODELS) for a, alpha in enumerate(alphas)]
    results = np.array(run(jobs)).reshape(4, len(alphas))
    x = np.linspace(0.5, 3.6, 50)
    lines = [ax_c.plot(x, y, color=INK, linewidth=1.2, linestyle=style, label=label)[0] for y, style, label in (
        (x, "-", r"$1/\alpha-1/2$, uncorrelated"), (x - 0.5, "--", r"$1/\alpha-1$, backscattered"),
        (0.75*(x - 0.5), ":", r"$\frac{3}{4}(1/\alpha-1)$, specular walls, large Kn"))]
    points = []
    for (_, label, color, marker), row in zip(MODELS, results):
        c, c_se = scattering_strength(np.array([r["kappa"][0] for r in row]), kn,
                                      np.array([r["kappa_se"][0] for r in row]))
        points.append(ax_c.errorbar(1/alphas - 0.5, 1/c, c_se/c**2, fmt=marker, color=color, markersize=6,
                                    markeredgecolor="white", label=label))
    ax_c.add_artist(ax_c.legend(handles=lines, loc="upper left"))
    ax_c.legend(handles=points, loc="lower right")
    ax_c.set(xlabel=r"$1/\alpha-1/2$", ylabel=r"$1/C=\Lambda_\mathrm{eff}/d$", ylim=(0, 4.6),
             title="(b) Super-suppression at Kn = 10")
    return fig


MODEL_STYLE = [("published", PUBLISHED, ORANGE, "s", "--"), ("default", {}, BLUE, "o", "-")]


def table_of_pores(job):

    """
    Suppression table of the pores of P3 Fig. 7, "job" is (layout, options, Knudsen numbers, phonons, seed)
    """

    layout, options, kn, phonons, seed = job
    return pore_suppression_table(PoreLattice(54.3, 13.03, 5.43, layout), kn, phonons, rng=seed, correlation=False,
                                  **options)


def pores():

    """
    Resolved diffuse pores, default and published model. Geometry and fit parameters: P3 Fig. 7 and Eqs. 11 and 12
    """

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    kns, fine, time = np.logspace(-2, 2, 17), np.logspace(-2, 2, 200), np.linspace(0, 3, 301)
    layouts = [("aligned", (0.92, 0.17, 0.19), "(a) Aligned pores"), ("staggered", (0.62,), "(b) Staggered pores")]
    jobs = [(layout, options, kns, 40000, 1) for layout, *_ in layouts for _, options, *_ in MODEL_STYLE]
    with ProcessPoolExecutor() as pool:
        tables = iter(list(pool.map(table_of_pores, jobs)))
    for ax, (layout, fit, title) in zip(axes, layouts):
        solid = 1 - PoreLattice(54.3, 13.03, 5.43, layout).porosity
        for name, _, color, marker, _ in MODEL_STYLE:
            table = next(tables)
            ax.errorbar(table.kn, solid*table.suppression, solid*table.suppression_se, fmt=marker, color=color,
                        markersize=6, markeredgecolor="white", label=f"Ray tracing, {name}")
        ax.plot(fine, solid*matthiessen_suppression(fine, *fit), color=INK, linewidth=1.4, label="Published fit [3]")
        ax.set(title=title, xlabel="Kn", ylabel=r"$S(\mathrm{Kn})$", xscale="log", yscale="log", ylim=(5e-4, 1.3))
        ax.legend(loc="lower left")

    for layout, style in (("aligned", "-"), ("staggered", "--")):
        for name, options, color, *_ in MODEL_STYLE:
            run = simulate_pores(PoreLattice(54.3, 13.03, 5.43, layout), 54.3, 1.0, 20000, rng=2, time=time, **options)
            axes[2].plot(time, run.acf[:, 0]/(54.3**2/3), style, color=color, label=f"{layout.capitalize()}, {name}")
    axes[2].axhline(0, color=MUTED, linewidth=0.8)
    axes[2].set(title="(c) HCACF across the pores, Kn = 1", xlabel=r"$\tau/\bar\theta$",
                ylabel=r"$A_{xx}(\tau)/A_\mathrm{bulk}(0)$")
    axes[2].legend()
    return fig


GRAY_FILL = "#d4d4d4"


def pores_and_silicon(job):

    """
    transport of silicon at 300 K between the pores of P3 Fig. 7, with one table for all sizes. "job" is (layout, seed)

    Short flights take little time but give noisy conductivities, so there are more of them
    """

    layout, seed = job
    pores, kn = PoreLattice(54.3e-9, 13.03e-9, 5.43e-9, layout), np.logspace(-2, 2, 33)
    short = transport(pores, load_silicon(300), num_phonons=1000000, rng=seed, kn=kn[kn < 0.5])
    result = transport(pores, load_silicon(300), num_phonons=60000, rng=seed + 100, kn=kn[kn > 0.5])
    joined = {name: np.concatenate([getattr(run.table, name) for run in (short, result)])
              for name in ("kn", "suppression", "suppression_se", "lag", "acf", "acf_se", "moments")}
    return replace(result, table=replace(short.table, **joined)).scaled(pores.spacing)


def redistribution():

    """
    Which phonons carry the heat in silicon at 300 K, without pores and between the aligned diffuse pores of P3 Fig. 7
    """

    result = pores_and_silicon(("aligned", 21))
    sizes = [(1000, RAMP(0.0), "1 µm apart"), (200, RAMP(0.5), "200 nm apart"), (54.3, RAMP(1.0), "54 nm apart")]
    fig, ((ax_f, ax_share), (ax_l, ax_map)) = plt.subplots(2, 2, figsize=(10, 7.4))
    width = 0.5  # [THz]
    edges = np.arange(0, 16.5, width)
    for ax, over, bins, scale in ((ax_f, "frequency", edges, 1/width), (ax_l, "mean_free_path", np.logspace(-9.5, -4.5, 26), 5)):
        for number, (spacing, color, label) in enumerate(sizes):
            x, bulk, left = result.scaled(1e-9*spacing).redistribution(over, bins)
            x = 1e9*x if over == "mean_free_path" else x
            if number == 0:
                ax.stairs(scale*bulk, x, fill=True, color=GRAY_FILL, label="No pores")
            ax.stairs(scale*left, x, color=color, linewidth=1.8, label=label)
            if over == "frequency":
                if number == 0:
                    ax_share.stairs(100*scale*bulk/bulk.sum(), x, fill=True, color=GRAY_FILL, label="No pores")
                ax_share.stairs(100*scale*left/left.sum(), x, color=color, linewidth=1.8, label=label)
                low = [100*heat[x[1:] <= 4].sum()/heat.sum() for heat in (bulk, left)]
                print(f"  {spacing} nm: kappa {result.scaled(1e-9*spacing).kappa:.2f} W/(m K), "
                      f"below 4 THz {low[1]:.0f} % of the heat, {low[0]:.0f} % in the bulk")
        ax.set_ylim(0, None)
    ax_f.set(title="(a) Heat at each frequency", xlabel="Frequency (THz)", ylabel=r"$\kappa_x$ per THz (W/(m K THz))",
             xlim=(0, 16))
    ax_share.set(title="(b) The same over the total of each curve", xlabel="Frequency (THz)", ylabel="Share of the heat (% per THz)",
                 xlim=(0, 16), ylim=(0, None))
    ax_l.set(title="(c) Heat at each mean free path", xlabel="Mean free path without pores (nm)", xscale="log",
             xlim=(1, 3e4), ylabel=r"$\kappa_x$ per factor of 10 (W/(m K))")
    for ax in (ax_f, ax_share, ax_l):
        ax.legend(loc="upper left" if ax is ax_l else "upper right")

    # Bins that hold too few modes to mean anything are left out
    spacings = np.logspace(1.3, 5, 75)
    shown = edges[edges <= 15.5]
    share = []
    for spacing in spacings:
        _, bulk, left = result.scaled(1e-9*spacing).redistribution("frequency", shown)
        share.append(100*np.divide(left, bulk, out=np.full(len(bulk), np.nan), where=bulk > 1e-3*bulk.sum()))
    share = np.ma.masked_invalid(np.array(share).T)
    ends = np.sqrt(spacings[0]/spacings[1])*np.append(spacings, spacings[-1]*spacings[1]/spacings[0])
    image = ax_map.pcolormesh(ends, shown, share, cmap=HEAT, vmin=0, vmax=80, rasterized=True)
    lines = ax_map.contour(spacings, (shown[1:] + shown[:-1])/2, share, [10, 25, 50], colors="white", linewidths=1)
    ax_map.clabel(lines, fmt="%d %%", fontsize=8)
    ax_map.set(title="(d) Heat that is left at each frequency", xlabel="Spacing $d$ of the pores (nm)", xscale="log",
               ylabel="Frequency (THz)")
    ax_map.grid(False)
    fig.colorbar(image, ax=ax_map, label="% of the value without pores")
    return fig


def silicon_acf(job):
    """HCACF between the aligned pores of P3 Fig. 7 and its standard error. "job" is (PhononSpectrum, time [ps])"""
    phonons, time = job
    return pore_spectrum_acf(phonons, PoreLattice(54.3e-9, 13.03e-9, 5.43e-9), 1e-12*time, 20000, rng=23)


def spectrum():

    """
    What phono3py gives for silicon, and one mean free path in place of all phonons
    """

    silicon, names = load_silicon(300), ("aligned", "staggered")
    path, kappa = cumulative_conductivity(silicon)
    median = np.interp(0.5, kappa/kappa[-1], path)
    grays = [(silicon.gray(), ORANGE), (silicon.gray(median), AQUA)]
    time = np.linspace(0, 40, 201)  # [ps]
    with ProcessPoolExecutor() as pool:
        tables = pool.map(pores_and_silicon, [(name, 21 + i) for i, name in enumerate(names)])
        curves = pool.map(silicon_acf, [(phonons, time) for phonons in (silicon, grays[0][0], grays[1][0])])
        results, curves = dict(zip(names, tables)), list(curves)
    fig, ((ax_modes, ax_sum), (ax_size, ax_acf)) = plt.subplots(2, 2, figsize=(10, 7.4))

    between = results["aligned"]
    live = silicon.kappa > 0
    for path, color, label in ((silicon.mean_free_path, "#9a9a9a", "No pores"),
                               (between.mean_free_path, BLUE, "Aligned pores, 54 nm apart")):
        ax_modes.scatter(silicon.frequency[live], 1e9*path[live], s=3, color=color, linewidth=0, alpha=0.6, rasterized=True)
        ax_modes.scatter([], [], s=25, color=color, label=label)
    ax_modes.set(title="(a) Mean free path of every phonon, 300 K", xlabel="Frequency (THz)", yscale="log",
                 ylabel="Mean free path (nm)", xlim=(0, 16), ylim=(0.3, 1e5))
    ax_modes.legend(loc="upper right")

    for temperature, color in ((100, BLUE), (300, INK), (600, ORANGE)):
        path, kappa = cumulative_conductivity(load_silicon(temperature))
        ax_sum.plot(1e9*path[path > 0], 100*kappa[path > 0]/kappa[-1], color=color,
                    label=f"{temperature} K, {kappa[-1]:.0f} W/(m K)")
        low, middle, high = np.interp([0.1, 0.5, 0.9], kappa/kappa[-1], 1e9*path)
        print(f"  {temperature} K: 10, 50 and 90 % of the heat up to {low:.0f}, {middle:.0f} and {high:.0f} nm")
    ax_sum.set(title="(b) Heat carried by shorter mean free paths", xlabel="Mean free path (nm)", xscale="log", xlim=(1, 1e6),
               ylabel="% of the conductivity", ylim=(0, 100))
    ax_sum.legend(loc="upper left")

    spacings = np.logspace(1.3, 5, 40)
    for name, style in zip(names, ("-", "--")):
        kappa = np.array([results[name].scaled(1e-9*d).kappa for d in spacings])
        ax_size.plot(spacings, kappa, style, color=INK, linewidth=2.2, label="All phonons" if style == "-" else None)
        for one, color in grays:
            values = [multigray_conductivity(one, results[name].table, 1e-9*d)[0] for d in spacings]
            ratio = np.array(values)/kappa
            print(f"  {name}, one mean free path of {1e9*one.mean_free_path[0]:.0f} nm: {ratio.min():.2f} to {ratio.max():.2f}"
                  " of the value with all phonons")
            ax_size.plot(spacings, values, style, color=color, linewidth=1.5,
                         label=f"One mean free path, {1e9*one.mean_free_path[0]:.0f} nm" if style == "-" else None)
    ax_size.plot([], [], "--", color=MUTED, label="Staggered pores")
    ax_size.set(title="(c) Conductivity between pores", xlabel="Spacing $d$ of the pores (nm)", xscale="log",
                ylabel=r"$\kappa_x$ (W/(m K)), per volume of solid", ylim=(0, 124))
    ax_size.legend(loc="upper left")

    styles = [(INK, "All phonons"), *((color, f"One mean free path, {1e9*one.mean_free_path[0]:.0f} nm") for one, color in grays)]
    for phonons, (color, label), (acf, error) in zip((silicon, grays[0][0], grays[1][0]), styles, curves):
        start = np.sum(phonons.heat_capacity*phonons.speed**2)/3
        ax_acf.plot(time, acf/start, color=color, linewidth=1.8, label=label)
        ax_acf.fill_between(time, (acf - error)/start, (acf + error)/start, color=color, alpha=0.2, linewidth=0)
        i = np.argmin(acf)
        print(f"  HCACF, {label}: dip {acf[i]/start:.3f} +- {error[i]/start:.3f} at {time[i]:.1f} ps")
    ax_acf.axhline(0, color=MUTED, linewidth=0.8)
    ax_acf.set(title="(d) HCACF, aligned pores 54 nm apart", xlabel="Correlation time (ps)", xlim=(0, 40),
               ylabel=r"$A_{xx}(\tau)/A_\mathrm{bulk}(0)$", ylim=(None, 1.02))
    ax_acf.legend()
    return fig


def against_the_paper(job):

    """
    HCACF of Stillinger-Weber silicon at the times "time" [ps] over its value at time 0, classical, at 300 K, and its
    standard error. "job" is (layout, published, isotopes, time, seed)
    """

    layout, published, isotopes, time, seed = job
    phonons = load_phono3py(SW_SILICON/"sw-silicon-kappa-m313131.hdf5", 300, classical=True, isotopes=isotopes)
    amplitude = phonons.heat_capacity*phonons.speed**2/3
    if layout is None:
        live = phonons.lifetime > 0
        acf = np.exp(-1e-12*time[:, None]/phonons.lifetime[live]) @ amplitude[live]
        return acf/amplitude.sum(), np.zeros(len(time))
    pores = PoreLattice(54.3e-9, 13.03e-9, 5.43e-9, layout)
    if published:
        table = pore_suppression_table(pores, np.logspace(-2, 2, 25), 10000, rng=seed, **PUBLISHED)
        acf, error = multigray_acf(phonons, table, pores.spacing, 1e-12*time)
        return acf/acf[0], error/acf[0]  # Uniform emission lowers the start by 12 to 15 %
    acf, error = pore_spectrum_acf(phonons, pores, 1e-12*time, 30000, rng=seed)
    return acf/amplitude.sum(), error/amplitude.sum()


def paper():

    """
    Stillinger-Weber silicon from LAMMPS and phono3py against P3 Fig. 7(a): its ray tracing, and its molecular dynamics
    """

    points = np.genfromtxt(SW_SILICON/"p3-fig7a.csv", delimiter=",", names=True)
    time = np.linspace(0, 60, 241)  # [ps]
    layouts = [(None, INK, "bulk", "No pores"), ("aligned", BLUE, "aligned", "Aligned"),
               ("staggered", ORANGE, "staggered", "Staggered")]
    kinds = [(True, True), (True, False), (False, False)]  # Published model, isotopes
    jobs = [(layout, *kind, time, 40 + i) for i, (layout, *_) in enumerate(layouts) for kind in kinds]
    with ProcessPoolExecutor() as pool:
        curves = iter(list(pool.map(against_the_paper, jobs)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    for _, color, column, label in layouts:
        same, published, default = (next(curves) for _ in kinds)
        axes[0].plot(time, same[0], color=color, linewidth=1.8, label=label)
        axes[1].plot(time, default[0], color=color, linewidth=1.8, label=label)
        axes[1].fill_between(time, default[0] - default[1], default[0] + default[1], color=color, alpha=0.2, linewidth=0)
        if column != "bulk":
            axes[1].plot(time, published[0], "--", color=color, linewidth=1.2)
        for ax, kind in zip(axes, ("mc", "md")):
            ax.plot(points["time_ps"], points[f"{kind}_{column}"], "o", color=color, markersize=5, markeredgecolor="white")
        compared = [("published ray tracing", "mc", same)] + [
            (f"molecular dynamics, {name}", "md", curve) for name, curve in (("default", default), ("published", published))]
        for name, kind, curve in compared:
            difference = np.interp(points["time_ps"], time, curve[0]) - points[f"{kind}_{column}"]
            i = np.argmin(curve[0])
            print(f"  {label}, against {name}: root mean square {np.sqrt(np.nanmean(difference**2)):.3f}, "
                  f"lowest {curve[0][i]:.3f} +- {curve[1][i]:.3f} at {time[i]:.1f} ps")
    for ax, title, symbols in ((axes[0], "(a) Published model", "Ray tracing of [3]"),
                               (axes[1], "(b) Default model, one atomic mass", "Molecular dynamics of [3]")):
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.plot([], [], "o", color=MUTED, markersize=5, label=symbols)
        ax.set(title=title, xlabel="Correlation time (ps)", xlim=(0, 57), ylim=(-0.2, 1.02))
    axes[1].plot([], [], "--", color=MUTED, linewidth=1.2, label="Published model")
    axes[0].set_ylabel(r"$A_{xx}(\tau)/A_{xx}(0)$")
    for ax in axes:
        ax.legend()
    return fig


def uniform_emitted_again(kn):

    """Conductivity of the aligned pores of P3 Fig. 7 over the bulk from long paths, and its standard error"""

    run = simulate_pores(PoreLattice(54.3, 13.03, 5.43), 54.3*kn, 1.0, 3000 if kn < 0.2 else 8000, rng=8, time=[],
                         emission="uniform", re_emission=True)
    return run.kappa_cv[0]/((54.3*kn)**2/3), run.kappa_cv_se[0]/((54.3*kn)**2/3)


def re_emission():

    """
    What each of the two changes from the published model does: diffuse aligned pores of P3 Fig. 7, and silicon between them
    """

    fig, (ax_k, ax_t, ax_si) = plt.subplots(1, 3, figsize=(10.5, 3.9))
    variants = [("Cosine law only", dict(emission="cosine", re_emission=False), AQUA, "^"),
                ("Emitted again only", dict(emission="uniform", re_emission=True), YELLOW, "D"), ("Both (default)", {}, BLUE, "o")]
    lattice, kns, time = PoreLattice(54.3, 13.03, 5.43), np.logspace(-1, 2, 7), np.linspace(0, 3, 301)
    jobs = [("aligned", options, kns, 100000, 3 + i) for i, options in enumerate((PUBLISHED, variants[0][1], {}))]
    jobs += [(layout, options, None, 40000, 6) for layout in ("aligned", "staggered") for _, options, *_ in MODEL_STYLE]
    with ProcessPoolExecutor() as pool:
        published, cosine, both, *silicon = pool.map(table_of_pores, jobs)

    # Uniform emission together with energy that is emitted again has no table
    with ProcessPoolExecutor() as pool:
        again = np.array(list(pool.map(uniform_emitted_again, kns))).T
    values = [(cosine.suppression, cosine.suppression_se), again, (both.suppression, both.suppression_se)]
    for (label, _, color, marker), (value, error) in zip(variants, values):
        ratio = value/published.suppression
        error = np.hypot(error, ratio*published.suppression_se)/published.suppression
        ax_k.errorbar(kns, ratio, error, fmt=marker + "-", color=color, markersize=6, markeredgecolor="white",
                      linewidth=1.4, label=label)
    ax_k.axhline(1, color=MUTED, linewidth=0.8)
    ax_k.set(title="(a) Aligned pores", xlabel="Kn", ylabel=r"$\kappa_x$ over the published model", xscale="log",
             ylim=(0, 1.35))
    ax_k.legend(loc="lower right")

    for label, options, color, style in [("Published", PUBLISHED, ORANGE, "--"),
                                         *((name, options, color, "-") for name, options, color, _ in variants)]:
        run = simulate_pores(lattice, 54.3, 1.0, 20000, rng=9, time=time, **options)
        ax_t.plot(time, run.acf[:, 0]/(54.3**2/3), style, color=color, linewidth=1.5, label=label)
    ax_t.axhline(0, color=MUTED, linewidth=0.8)
    ax_t.set(title="(b) HCACF, aligned pores, Kn = 1", xlabel=r"Correlation time $\tau/\bar\theta$",
             ylabel=r"$A_{xx}(\tau)/A_\mathrm{bulk}(0)$")
    ax_t.legend()

    spectrum = load_silicon(300)
    spacings = np.logspace(1.5, 4, 26)
    for i, (layout, style) in enumerate((("aligned", "-"), ("staggered", "--"))):
        for (name, _, color, *_), table in zip(MODEL_STYLE, silicon[2*i:]):
            kappa = [multigray_conductivity(spectrum, table, 1e-9*spacing)[0] for spacing in spacings]
            ax_si.plot(spacings, kappa, style, color=color, label=f"{layout.capitalize()}, {name}")
    ax_si.set(title="(c) Silicon, 300 K, all phonons", xlabel="Spacing $d$ of the pores (nm)", xscale="log",
              ylabel=r"$\kappa_x$ (W/(m K)), per volume of solid", ylim=(0, None))
    ax_si.legend(loc="upper left")
    return fig


def drift_table_of_pores(layout):
    return pore_drift_table(PoreLattice(54.3, 13.03, 5.43, layout), None, 40000, rng=1)


def drift_correlation(normal):
    lattice = PoreLattice(1, 13.03/54.3, 0.1)  # Kn = 1
    return pore_drift_acf(NormalSpectrum([3.0], [1.0], [1.0], [normal], [1.0]), lattice, np.linspace(0, 4, 201), 10000, rng=2)


def normal_collisions():

    """
    Normal collisions that conserve momentum, between the diffuse pores of P3 Fig. 7: a gray gas, its HCACF, and silicon
    """

    fig, (ax_k, ax_t, ax_si) = plt.subplots(1, 3, figsize=(10.5, 3.9))
    layouts, shares = ("aligned", "staggered"), ((0.0, INK), (0.5, BLUE), (0.8, ORANGE))
    with ProcessPoolExecutor() as pool:
        tables, runs = pool.map(drift_table_of_pores, layouts), pool.map(drift_correlation, (0.5, 0.8))
        tables, runs = dict(zip(layouts, tables)), list(runs)

    kns = np.logspace(-1.5, 1.5, 25)
    for layout, style in zip(layouts, ("-", "--")):
        for normal, color in shares:
            kappa = [drift_conductivity(NormalSpectrum([3/kn], [1.0], [kn], [normal], [1.0]), tables[layout], 1.0).kappa
                     for kn in kns]
            ax_k.plot(kns, kappa, style, color=color, linewidth=1.5,
                      label=f"{100*normal:.0f} % normal" if layout == "aligned" else None)
    ax_k.plot([], [], "--", color=MUTED, label="staggered pores")
    ax_k.set(title="(a) One mean free path", xlabel="Kn, all collisions", ylabel=r"$\kappa_x$ over the bulk without drift",
             xscale="log", yscale="log")
    ax_k.legend()

    curves = [(runs[0].without, runs[0].without_se), *((run.acf, run.acf_se) for run in runs)]
    for (normal, color), (acf, error) in zip(shares, curves):
        ax_t.plot(runs[0].time, acf, color=color, linewidth=1.5, label=f"{100*normal:.0f} % normal")
        ax_t.fill_between(runs[0].time, acf - error, acf + error, color=color, alpha=0.2, linewidth=0)
    ax_t.axhline(0, color=MUTED, linewidth=0.8)
    ax_t.set(title="(b) HCACF, aligned pores, Kn = 1", xlabel=r"Correlation time $\tau/\bar\theta$",
             ylabel=r"$A_{xx}(\tau)/A_\mathrm{bulk}(0)$")
    ax_t.legend()

    spacings = np.logspace(1.5, 4.5, 25)
    for temperature, color in ((100, BLUE), (300, ORANGE)):
        file = SILICON_NORMAL / f"silicon-{temperature}K-normal.csv.gz"
        spectrum = NormalSpectrum(*np.loadtxt(file, delimiter=",", unpack=True))
        for layout, style in zip(layouts, ("-", "--")):
            gain = [100*drift_conductivity(spectrum, tables[layout], 1e-9*spacing).gain for spacing in spacings]
            ax_si.plot(spacings, gain, style, color=color, linewidth=1.5, label=f"{temperature} K, {layout}")
        ax_si.axhline(100*(callaway_conductivity(spectrum)/spectrum.kappa.sum() - 1), color=color, linestyle=":",
                      linewidth=1.2, label=f"{temperature} K, bulk")
    ax_si.set(title="(c) Silicon, all phonons", xlabel="Spacing $d$ of the pores (nm)", xscale="log",
              ylabel=r"Gain of $\kappa_x$ (%)", ylim=(0, None))
    ax_si.legend(fontsize=8)
    return fig


def rough_pores(layout):
    """Silicon at 300 K between the rough pores of P3 Fig. 7, for all roughnesses and sizes"""
    pores = PoreLattice(54.3e-9, 13.03e-9, 5.43e-9, layout)
    return transport(pores, load_silicon(300), kn=np.logspace(-2, 2, 25), num_phonons=40000, rng=31, roughness=0.3e-9)


def roughness():

    """
    Ziman's formula: which phonons see a pore as a mirror, and what that does to the heat between pores in silicon
    """

    with ProcessPoolExecutor() as pool:
        aligned, staggered = pool.map(rough_pores, ("aligned", "staggered"))
    silicon, smooth, very_rough = aligned.spectrum, 0.0, 1e-6  # [m]
    fig, ((ax_p, ax_k), (ax_f, ax_gain)) = plt.subplots(2, 2, figsize=(10, 7.4))
    chosen = [(0.1, RAMP(0.0)), (0.3, RAMP(0.5)), (1, RAMP(1.0))]  # Roughness [nm] and color

    wavelength = np.logspace(-0.5, 2, 300)  # [nm]
    moves = np.flatnonzero((silicon.wave_number > 0) & (silicon.kappa > 0))
    moves = moves[np.argsort(silicon.wave_number[moves])]
    ax_p.plot(2e9*np.pi/silicon.wave_number[moves], 100*np.cumsum(silicon.kappa[moves])/silicon.kappa.sum(), color=MUTED,
              linestyle="--", linewidth=1.4, label="Heat in the bulk\nfrom longer waves")
    for eta, color in chosen:
        ax_p.plot(wavelength, 100*mean_specularity(2*np.pi*eta/wavelength), color=color, label=f"Mirror, {eta} nm")
    ax_p.set(title="(a) Phonons that see a mirror", xlabel="Wavelength (nm)", xscale="log", xlim=(0.32, 100), ylim=(0, 100),
             ylabel="Share (%)")
    ax_p.legend(loc="lower right")

    eta = np.append(0, np.logspace(-2, 0.5, 26))  # [nm]
    for run, style, name in ((aligned, "-", "aligned"), (staggered, "--", "staggered")):
        for spacing, color in ((54.3, RAMP(1.0)), (200, RAMP(0.5)), (1000, RAMP(0.0))):
            diffuse = run.scaled(1e-9*spacing, very_rough).kappa
            ratio = [run.scaled(1e-9*spacing, 1e-9*value).kappa/diffuse for value in eta]
            ax_k.plot(eta[1:], ratio[1:], style, color=color, label=f"{name}, {spacing:.0f} nm apart")
    ax_k.set(title="(b) Conductivity against the roughness", xlabel="Rms roughness (nm)", xscale="log", xlim=(0.01, 3),
             ylabel=r"$\kappa_x$ over that of diffuse pores", ylim=(0.95, None))
    ax_k.legend(loc="upper right")

    edges = np.arange(0, 16.5, 0.5)  # [THz]
    curves = [(smooth, AQUA, "Mirror"), *((1e-9*value, color, f"Roughness {value} nm") for value, color in chosen[:2]),
              (very_rough, ORANGE, "Diffuse")]
    heat = {value: aligned.scaled(roughness=value).redistribution("frequency", edges)[2] for value, *_ in curves}
    for value, color, label in curves:
        ax_f.stairs(2*heat[value], edges, color=color, linewidth=1.8, label=label)
        run = aligned.scaled(roughness=value)
        print(f"  {label}: {run.kappa:.2f} +- {run.kappa_se:.2f} W/(m K), "
              f"{100*heat[value][edges[1:] <= 4].sum()/heat[value].sum():.0f} % below 4 THz")
        shown = edges[1:] <= 15.5
        if value != very_rough:
            ax_gain.stairs(np.where(shown, heat[value]/np.where(shown, heat[very_rough], 1), np.nan), edges, baseline=None,
                           color=color, linewidth=1.8, label=label)
    ax_f.set(title="(c) Heat at each frequency, aligned, 54 nm apart", xlabel="Frequency (THz)", xlim=(0, 16),
             ylabel=r"$\kappa_x$ per THz (W/(m K THz))", ylim=(0, None))
    ax_gain.axhline(1, color=ORANGE, linewidth=1.8, label="Diffuse")
    ax_gain.set(title="(d) The same over that between diffuse pores", xlabel="Frequency (THz)", xlim=(0, 16),
                ylabel="Ratio", ylim=(0.9, None))
    ax_f.legend(loc="upper right")
    ax_gain.legend(loc="upper right")
    return fig


def confined():

    """
    Closed forms for films, wires and spheres. Measured silicon films: refs. [18] and [19] of README.md
    """

    fig, (ax_shape, ax_plane, ax_si) = plt.subplots(1, 3, figsize=(10.5, 3.9))
    shapes = [("Film, along", film_in_plane, BLUE), ("Film, across", film_cross_plane, ORANGE),
              ("Round wire", wire_circular, AQUA), ("Sphere", sphere, YELLOW)]
    kn = np.logspace(-2, 2, 300)
    for label, function, color in shapes:
        ax_shape.plot(kn, function(kn, 1), color=color, label=label)
    points = np.logspace(-1, 1, 7)
    runs = run([("DiffWall", "cosine", 1.0, k, 20000, 0.5, 50 + i) for i, k in enumerate(points)])
    values, errors = (np.array([r[key][1] for r in runs]) for key in ("kappa", "kappa_se"))
    ax_shape.errorbar(points, values, errors, fmt="o", color=BLUE, markersize=6, markeredgecolor="white",
                      label="Ray tracing, film")
    print(f"  ray tracing: largest deviation {np.abs((values - film_in_plane(points, 1))/errors).max():.1f} s.e.")
    ax_shape.set(title="(a) One mean free path", xlabel="Mean free path / size", xscale="log", yscale="log",
                 ylabel=r"$\kappa/\kappa_\mathrm{bulk}$", ylim=(3e-3, 1.3))
    ax_shape.legend(loc="lower left")

    for reflection, color in ((0.5, BLUE), (0.9, ORANGE)):
        ax_plane.plot(kn, stack_cross_plane(kn, 1, reflection), color=color, label=f"Closed form, R = {reflection}")
        model = [wall_conductivity(k, reflection, "specular", re_emission=False)[0] for k in kn]
        ax_plane.plot(kn, model, "--", color=color, label=f"Published ray tracing, R = {reflection}")
    ax_plane.set(title="(b) Mirror planes, across", xlabel="Mean free path / distance", xscale="log", yscale="log",
                 ylabel=r"$\kappa/\kappa_\mathrm{bulk}$", ylim=(3e-4, 1.3))
    ax_plane.legend(loc="lower left")

    silicon = load_silicon(300)
    sizes = np.logspace(0.7, 4.3, 60)
    for label, function, color in shapes[:3]:
        ratio = [np.sum(silicon.kappa*function(silicon.mean_free_path, d*1e-9))/silicon.kappa.sum() for d in sizes]
        ax_si.plot(sizes, ratio, color=color, label=label)
    ax_si.errorbar([9], [9/148], [2/148], fmt="s", color=INK, markersize=6, label="Measured, along [18]")
    ax_si.plot([15, 1518], [0.13, 0.74], "D", color=INK, markersize=6, label="Measured, along [19]")
    ax_si.set(title="(c) Silicon, 300 K", xlabel="Thickness or diameter [nm]", xscale="log", ylim=(0, 1),
              ylabel=r"$\kappa/\kappa_\mathrm{bulk}$")
    ax_si.legend(loc="upper left")
    return fig


def silicon_packet():

    a, cells = 5.432, 1200  # Lattice parameter of the hessian [angstrom], and cells of the chain along z
    hessian, positions = DATA/"Si-hessian-mass-weighted-hessian.d", DATA/"data.Si-unwrapped"
    common = dict(num_atoms_unit_cell=2, central_unit_cell=14, lattice_parameter=a)
    frequency, _, points = acoustic_phonon(hessian, positions, num_atoms=54, skip_lines=9, num_qpoints=401, **common)
    q = points[2]

    atoms = np.loadtxt(positions, skiprows=9)
    atoms = atoms[np.argsort(atoms[:, 0])]
    basis = atoms[1, 2:5] - atoms[0, 2:5]
    lattice = np.arange(cells)[:, None]*np.array([a/2, 0, a/2])  # A line of primitive cells
    sites = np.stack([lattice, lattice + basis], axis=1).reshape(-1, 3)
    box_length = cells*a/2
    center = round(0.093*box_length/(2*np.pi))
    q_center = 2*np.pi*center/box_length
    velocity = np.interp(q_center, q, np.gradient(frequency[2], q))*1e-13  # [nm/ps] = [km/s]

    fig, (ax_w, ax_u) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=(1, 1.7))
    ax_w.plot(10*q, frequency[2]/2e12/np.pi, color=BLUE)
    ax_w.plot(10*q, frequency[0]/2e12/np.pi, color=ORANGE)
    ax_w.axvspan(10*(q_center - 0.005), 10*(q_center + 0.005), color=MUTED, alpha=0.3, linewidth=0)
    ax_w.text(4.6, 8.3, "longitudinal", ha="right")
    ax_w.text(5.6, 3.1, "transverse (two)")
    ax_w.text(10*q_center + 0.25, 12.2, r"$q_o\pm\sigma$")
    ax_w.set(xlabel="Wave vector along [001] (1/nm)", ylabel=r"$\omega/2\pi$ (THz)", xlim=(0, 10*q[-1]), ylim=(0, 13.5),
             title="(a) Acoustic branches of Si")

    with tempfile.TemporaryDirectory() as folder:
        chain = Path(folder)/"chain.txt"
        np.savetxt(chain, np.column_stack([np.arange(2*cells) + 1, np.ones(2*cells), sites]))
        for row, (time, color) in enumerate(((0, BLUE), (10, ORANGE))):
            packet = wavepacket(hessian, [positions, chain], [54, 2*cells], amplitude=1.27e-3, frq_mode=2,
                                idx_ko=center, sigma=0.005, replication=[1, 1, cells], time=time*1e-12,
                                origin_unit_cell=300, skip_lines=[9, 0], box_length=box_length, **common)
            z, u = sites[:, 2]/10, packet["wavepacket"][2]
            energy = np.sum(packet["velocity"]**2, axis=0)
            middle = np.sum(z*energy)/np.sum(energy)
            ax_u.plot(z[::2], u[::2]/np.abs(u).max() - 2.3*row, color=color, linewidth=0.9)
            ax_u.text(320, 0.25 - 2.3*row, f"$t={time}$ ps", ha="right")
            print(f"  t = {time} ps: center {middle:.2f} nm, largest displacement {np.abs(u).max():.4f} angstrom")
    print(f"  q_o = {10*q_center:.3f} 1/nm, group velocity {velocity:.3f} nm/ps, "
          f"frequency {np.interp(q_center, q, frequency[2])/2e12/np.pi:.3f} THz")
    ax_u.set(yticks=[], xlabel="z (nm)", ylabel="Displacement along z over its maximum", xlim=(0, box_length/10),
             title="(b) Longitudinal packet in perfect Si")
    return fig


def cubic_cell_of_silicon(a, folder):
    """Write the hessian and the positions of 3 x 3 x 3 cubic cells of 8 atoms, from those of the primitive cells"""

    small = np.loadtxt(DATA/"data.Si-unwrapped", skiprows=9)
    small = small[np.argsort(small[:, 0]), 2:5]
    blocks = np.loadtxt(DATA/"Si-hessian-mass-weighted-hessian.d").reshape(54, 3, 54, 3).transpose(0, 2, 1, 3)
    corners = a*np.stack(np.meshgrid(*[np.arange(3)]*3, indexing="ij"), axis=-1).reshape(-1, 1, 1, 3)
    faces = a/2*np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
    sites = (corners + faces[:, None] + a/4*np.array([[[0, 0, 0]], [[1, 1, 1]]]).reshape(1, 2, 3)).reshape(-1, 3)

    box = 3*a/2*np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])  # The small crystal repeats itself after these vectors
    center = 26  # Atom 1 of the central primitive cell, and atom 2 is the next one
    hessian = np.zeros((216, 3, 216, 3))
    for column in range(216):
        bond = sites - sites[column]
        bond -= 3*a*np.round(bond/(3*a))
        for row in np.flatnonzero(np.linalg.norm(bond, axis=1) < 1.05*a):  # The forces end before that
            cells = (small - small[center + column % 2] - bond[row]) @ np.linalg.inv(box)
            same = np.flatnonzero(np.abs(cells - np.round(cells)).max(axis=1) < 1e-3)
            hessian[row, :, column] = blocks[same[0], center + column % 2]
    np.savetxt(folder/"hessian.d", hessian.reshape(648, 648), fmt="%.10e")
    np.savetxt(folder/"positions", np.column_stack([np.arange(216) + 1, np.ones(216), sites]))
    return folder/"hessian.d", folder/"positions"


def band_crossing():

    a, cells, sigma = 5.432, 600, 0.005  # Lattice parameter [angstrom], length of the crystal, width [1/angstrom]
    settings = dict(num_atoms=216, num_atoms_unit_cell=8, central_unit_cell=14, lattice_parameter=a, skip_lines=0,
                    num_qpoints=cells + 1)  # The wave vectors that fit in the crystal
    with tempfile.TemporaryDirectory() as folder:
        files = cubic_cell_of_silicon(a, Path(folder))
        _, by_order, points = dynamical_matrix(*files, **settings)
        frequency, vectors, _ = phonon_bands(*files, **settings)
    q, thz = points[2], 2e12*np.pi
    by_order = by_order.T

    # What the third mode in ascending order is. It gets the smooth phases of phonon_bands, to show the order alone
    band = np.argmin(np.abs(frequency - by_order[2]), axis=0)
    first = np.flatnonzero(band != 2)
    center = first[first > 10][0]
    speed = np.gradient(frequency, q, axis=1)[:, center]*1e-13  # [nm/ps]
    print(f"  crossing at q = {10*q[center]:.2f} 1/nm, {frequency[2, center]/thz:.2f} THz, group velocities "
          f"{speed[2]:.2f} and {speed[band[center]]:.2f} nm/ps")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), width_ratios=(1, 1, 1.5))
    choices = [("(a) Third mode by frequency", by_order[2], band, ORANGE),
               ("(b) Longitudinal band, followed", frequency[2], np.full(cells + 1, 2), BLUE)]
    z = a*(np.arange(cells) - 200)
    weight = np.exp(-(q - q[center])**2/(2*sigma**2))
    for row, (ax, (title, chosen, index, color)) in enumerate(zip(axes, choices)):
        ax.plot(10*q, by_order.T/thz, color="#c4c4c4", linewidth=1)
        ax.plot(10*q, chosen/thz, color=color, linewidth=2.2)
        ax.axvspan(10*(q[center] - sigma), 10*(q[center] + sigma), color=MUTED, alpha=0.3, linewidth=0)
        ax.set(xlabel="Wave vector along [001] (1/nm)", ylabel=r"$\omega/2\pi$ (THz)", xlim=(0, 10*q[-1]), ylim=(0, 13.5),
               title=title)
        for time, shade in ((0, "#a3a3a3"), (10, color)):
            wave = -1j*chosen*weight*vectors[index, :, np.arange(cells + 1)].T*np.exp(-1j*chosen*time*1e-12)
            energy = np.sum(np.abs(wave @ np.exp(1j*np.outer(q, z)))**2, axis=0)  # Mean over a period
            if time == 0:
                top = energy.max()
            axes[2].fill_between(z/10, -1.2*row, energy/top - 1.2*row, color=shade, linewidth=0)
            print(f"  {title}: {energy[z < 0].sum()/energy.sum():.3f} of the kinetic energy at z < 0 after {time} ps")
        axes[2].text(210, 0.45 - 1.2*row, ("sorted", "followed")[row], ha="right")
    axes[2].text(0, 1.03, "$t=0$", ha="center")
    for x in (speed[2]*10, speed[band[center]]*10 - 25):
        axes[2].text(x, 0.63, "10 ps", ha="center")
    axes[2].set(yticks=[], xlabel="z (nm)", ylabel="Kinetic energy", ylim=(-1.25, 1.2), xlim=(-108, 216),
                title="(c) Packets built from (a) and (b)")
    axes[2].grid(False)
    return fig


def mismatch():

    speed, density = np.array([8433.0, 5400.0]), np.array([2329.0, 5323.0])  # Close to Si and Ge, [m/s], [kg/m^3]
    fig, (ax_t, ax_v) = plt.subplots(1, 2, figsize=(9, 3.5))
    for order, label, color in (((0, 1), "Si to Ge", BLUE), ((1, 0), "Ge to Si", ORANGE)):
        order = list(order)
        result = acoustic_mismatch(speed[order], density[order])
        coefficient = result["transmission_coeff"]
        angle = np.degrees(np.arccos(np.linspace(result["mu_critical"], 1, len(coefficient))))
        ax_t.plot(np.append(90, angle), np.append(0, coefficient), color=color, label=label)
        print(f"  {label}: mean {result['angle_independent_transmission_coeff']:.4f}, "
              f"critical angle {np.degrees(np.arccos(result['mu_critical'])):.1f} deg, normal {coefficient[-1]:.4f}")
    ax_t.legend(loc="lower left")
    ax_t.set(xlabel="Angle of incidence (deg)", ylabel=r"$t_{ij}(\mu_i)$", xlim=(0, 90), ylim=(0, 1.02),
             title="(a) Acoustic mismatch")

    ratio = np.append(np.linspace(0.25, 1, 60), np.linspace(1.01, 4, 120))
    mean = [acoustic_mismatch(np.array([1.0, r]), np.array([1.0, 1.0]))["angle_independent_transmission_coeff"]
            for r in ratio]
    ax_v.plot(ratio, mean, color=BLUE, label="acoustic, same density")
    ax_v.plot(ratio, 1/(1 + ratio**2), color=ORANGE, label="diffuse, Debye solids")
    ax_v.legend()
    ax_v.set(xlabel="Speed of sound ratio $v_j/v_i$", ylabel=r"Mean transmission $\langle t_{ij}\rangle$", ylim=(0, 1.05),
             xlim=(0.25, 4), title="(b) Mean over the incident hemisphere")
    return fig


def mismatch_full_band():

    crystals = [("Si-hessian-mass-weighted-hessian.d", "data.Si-unwrapped", 5.432),
                ("Ge-hessian-mass-weighted-hessian.d.gz", "data.Ge-unwrapped", 5.6567)]
    modes = [brillouin_zone_modes(DATA/hessian, DATA/positions, 54, 2, 14,
                                  a/2*np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]]), mesh=40, skip_lines=9)
             for hessian, positions, a in crystals]
    (si, ge), thz = modes, 2e12*np.pi
    width = 1e12  # [rad/s]
    # Each crystal against itself gives its flux up to its own top frequency
    flux = [full_band_diffuse_mismatch(*zip(crystal, crystal), eps_o=width, frq_sampling=400) for crystal in modes]
    full = full_band_diffuse_mismatch(*zip(si, ge), eps_o=width, frq_sampling=400)

    # The mean speeds of sound (Debye average over directions and branches) of the two Tersoff crystals [m/s]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # That the boxes are too small is what the figure shows
        box = np.array(diffuse_mismatch([DATA/crystal[0] for crystal in crystals], np.array([5206.0, 3633.0]),
                                        [3e12, 3e12], [20000, 20000], 1000, [27*si[2], 27*ge[2]])).T

    fig, (ax_i, ax_t) = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
    for result, label, color in zip(flux, ("Si", "Ge"), (BLUE, ORANGE)):
        ax_i.plot(np.append(result["omg"], result["omg"][-1])/thz, np.append(result["flux_i"], 0)*1e-18, color=color,
                  label=label)
    ax_i.legend()
    ax_i.set(xlabel="Frequency (THz)", ylabel=r"$I(\omega)$ ($10^{18}$ m$^{-2}$ s$^{-1}$ per rad/s)", ylim=(0, None),
             title="(a) Phonons that reach the interface")

    ax_t.plot(box[0]/thz, box[1], color="#a3a3a3", linewidth=1.2, label="one speed, 54-atom boxes")
    ax_t.plot(np.append(full["omg"], [full["omg"][-1], 16.5*thz])/thz, np.append(full["transmission_coeff"], [0, 0]),
              color=BLUE, label="full bands")
    ax_t.text(13.3, 0.04, "no modes in Ge", ha="center", color=MUTED, fontsize=8)
    ax_t.legend(loc="upper right")
    ax_t.set(xlabel="Frequency (THz)", ylabel=r"$t_{ij}(\omega)$, Si to Ge", xlim=(0, 16.5), ylim=(0, 1.05),
             title="(b) Diffuse mismatch")
    for name, (omega, value) in dict(full=(full["omg"], full["transmission_coeff"]), box=box).items():
        inside = (omega > thz) & (omega < 9*thz)
        print(f"  {name}: {value[inside].min():.2f} to {value[inside].max():.2f} from 1 to 9 THz")
    return fig


FIGURES = dict(fluctuations=fluctuations, trajectory=trajectory, emission=emission, palisade=palisade, hcacf=hcacf,
               conductivity=conductivity, super_suppression=super_suppression, pores=pores,
               redistribution=redistribution, spectrum=spectrum, paper=paper, re_emission=re_emission,
               normal_collisions=normal_collisions,
               roughness=roughness, confined=confined, silicon_packet=silicon_packet, band_crossing=band_crossing, mismatch=mismatch,
               mismatch_full_band=mismatch_full_band)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="name", help=f"any of {', '.join(FIGURES)}")
    names = parser.parse_args().names or list(FIGURES)
    for name in names:
        print(name)
        fig = FIGURES[name]()
        fig.savefig(HERE/f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
