"""
Sweep the four mean-field scattering models over alpha and Kn, as in Figs. 5 to 7 of P2

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2. Everything is in units where the group
velocity and the mean lifetime are 1. The diffuse models are run with both emission laws.

    python SWEEP.py sweep.npz --published         # The model of P2: paths end where a phonon scatters inside the crystal,
                                                  # and it leaves a palisade after one collision
    python SWEEP.py sweep.npz                     # Energy is emitted again, and all collisions: the default of the toolkit
    python SWEEP.py sweep.npz --phonons 1000      # quick look

With 20,000 phonons per point as in P2 this takes about 40 minutes on 4 cores with --published, and about 70 minutes without.

The file holds one array per quantity with the axes (model, alpha, Kn, ...). It is simulation output: do not commit it.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from interfacephonons.hcacf_analysis import find_dip, fit_dip_power_law, scattering_strength
from interfacephonons.phonon_ensemble import simulate_ensemble

MODELS = [("SpecCyli", "cosine"), ("DiffCyli", "uniform"), ("DiffCyli", "cosine"),
          ("SpecWall", "cosine"), ("DiffWall", "uniform"), ("DiffWall", "cosine")]
LABELS = ["specular palisade", "diffuse palisade, uniform", "diffuse palisade, cosine",
          "specular wall", "diffuse wall, uniform", "diffuse wall, cosine"]
ALPHAS = np.linspace(0, 1, 21)
KNS = np.sort(np.append(np.logspace(-1, 1, 11), 2.5))  # P2 Fig. S3 spacing, and the value of Fig. 5

MAX_FREQUENCY = 2.5  # Range of P2 Fig. 5(i-l), in units of 1/tau_mean


def run(job):
    """One point of the sweep: values over their bulk value, "job" is (mode, emission, alpha, kn, phonons, published, seed)"""
    mode, emission, alpha, kn, phonons, published, seed = job
    result = simulate_ensemble(mode, 1.0, 1.0, 1/kn, alpha, phonons, emission, np.random.default_rng(seed),
                               re_emission=not published, second_collision=not published)
    shown = result.frequency <= MAX_FREQUENCY
    return dict(time=result.time, acf=3*result.acf, acf_se=3*result.acf_se, kappa_time=3*result.kappa_time,
                kappa=3*result.kappa, kappa_se=3*result.kappa_se, v_squared=3*result.v_squared,
                frequency=result.frequency[shown], spectrum=3*result.spectrum[shown])


def dips(data):
    """Dip time over tau_mean and depth over the bulk HCACF at time 0, NaN without a dip, shape (model, alpha, Kn)"""
    shape = data["acf"].shape[:3]
    found = [find_dip(data["time"], data["acf"][i], data["acf_se"][i]) for i in np.ndindex(shape)]
    return np.array(found).reshape(*shape, 2).transpose(3, 0, 1, 2)


def summarize(data):
    """Print the numbers that P2 gives in the text or that can be read off Figs. 5 and 7"""
    time_dip, acf_dip = dips(data)
    at = np.argmin(np.abs(data["kns"] - 2.5))
    print("Kn = 2.5, alpha = 1: HCACF at time 0, dip depth, dip time, kappa_x, kappa_y")
    for m, label in enumerate(LABELS):
        print(f"  {label:27s} {data['acf'][m, -1, at, 0]:6.3f} {acf_dip[m, -1, at]:7.3f} {time_dip[m, -1, at]:6.3f}"
              f" {data['kappa'][m, -1, at, 0]:7.4f} {data['kappa'][m, -1, at, 1]:7.4f}")

    print("P2 Eq. 15 over all points with a dip: gamma, eta, rms residual, number of points")
    for m, label in enumerate(LABELS):
        seen = np.isfinite(time_dip[m])
        kn = np.broadcast_to(data["kns"], seen.shape)[seen]
        p, error, rms = fit_dip_power_law(kn*time_dip[m][seen], -acf_dip[m][seen], 1 - data["kappa"][m, ..., 0][seen])
        print(f"  {label:27s} {p[2]:.2f} +- {error[2]:.2f}  {p[3]:.2f} +- {error[3]:.2f}  {rms:.3f}  {seen.sum()}")

    print("1/C at the largest Kn over 3/4 (1/alpha - 1), for alpha = 0.25, 0.5, 0.75")
    for m, label in enumerate(LABELS):
        c, _ = scattering_strength(data["kappa"][m, [5, 10, 15], -1, 0], data["kns"][-1])
        print(f"  {label:27s}", np.round(1/c/(0.75*(1/ALPHAS[[5, 10, 15]] - 1)), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="npz file; an existing one is summarized, not computed again")
    parser.add_argument("--phonons", type=int, default=20000, help="phonons per point")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--published", action="store_true", help="the model of P2, see above")
    args = parser.parse_args()

    if not os.path.exists(args.output):
        grid = [(mode, emission, alpha, kn) for mode, emission in MODELS for alpha in ALPHAS for kn in KNS]
        seeds = np.random.SeedSequence(args.seed).spawn(len(grid))
        jobs = [(*point, args.phonons, args.published, seed) for point, seed in zip(grid, seeds)]
        with ProcessPoolExecutor() as pool:
            results = list(pool.map(run, jobs, chunksize=4))
        shape = (len(MODELS), len(ALPHAS), len(KNS))
        data = {key: np.array([r[key] for r in results]).reshape(*shape, -1)
                for key in results[0] if key not in ("time", "frequency")}
        data.update(time=results[0]["time"], frequency=results[0]["frequency"], alphas=ALPHAS, kns=KNS)
        np.savez_compressed(args.output, **data)

    summarize(dict(np.load(args.output)))


if __name__ == "__main__":
    main()
