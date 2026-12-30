"""
How much the ray tracing changes from the published model: cosine law, energy that is emitted again, second collisions

In P2 and P3 diffuse surfaces emit uniformly over the half-sphere, and the path of a phonon ends where it scatters inside the
crystal. By default this toolkit uses the cosine law and emits the energy again at the same place, see util/endless_paths.py.
In the palisades of P2 a phonon also leaves a row after one collision. By default it can strike the next cylinder too, see
util/palisade.py. The script runs the published model, each change alone, and all, for the four models of P2, for the
resolved pores of P3 Fig. 7 with diffuse surfaces, and for silicon with its phonon spectrum at 300 K between those pores.

    python COMPARE.py                  # about 4 minutes on 4 cores
    python COMPARE.py --phonons 1000   # quick look

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
Units: in the first table the group velocity and the mean lifetime are 1. Conductivities are over that of the bulk, or in
W/(m K) for silicon, per volume of solid.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from util.hcacf_analysis import find_dip
from util.phonon_ensemble import MODES, simulate_ensemble
from util.phonon_spectrum import PhononSpectrum, multigray_conductivity, suppression_table
from util.pore_ray_tracing import LAYOUTS, PoreLattice, pore_suppression_table, simulate_pores
from util.ray_tracing import PUBLISHED

SILICON = Path(__file__).parents[1] / "Ex11-Confined-Conductivity" / "Datafiles" / "silicon-300K.csv.gz"
VARIANTS = {"published": PUBLISHED, "cosine": PUBLISHED | dict(emission="cosine"),
            "re-emission": PUBLISHED | dict(re_emission=True), "all": {}, "collisions": PUBLISHED | dict(second_collision=True)}
SPACING, PITCH, RADIUS = 54.3, 13.03, 5.43  # [nm], P3 Fig. 7
ROWS = [(mode, alpha, kn) for mode in MODES for alpha in (0.5, 0.85, 1.0) for kn in (0.1, 0.3, 1.0, 2.5, 10.0)]
PORES = [(layout, None, kn) for layout in LAYOUTS for kn in (0.1, 0.32, 1.0, 3.2, 10.0, 100.0)]


def simulate(job):

    """
    One model, "job" is (kind, alpha, kn, variant, phonons, seed). "kind" is a model of P2 or a layout of pores

    :returns
        kappa, kappa_se: across the pores over the bulk [unit-less]
        dip, dip_se, time: depth of the dip over the HCACF of the bulk at time 0 [unit-less], and its place over the mean
            lifetime. NaN without a dip
    """

    kind, alpha, kn, variant, phonons, seed = job
    options = dict(VARIANTS[variant], rng=np.random.default_rng(seed))
    time = np.arange(300)*0.02*min(1, 1/kn)
    if alpha is None:
        lattice = PoreLattice(1/kn, PITCH/SPACING/kn, RADIUS/SPACING/kn, kind)  # In mean free paths
        run = simulate_pores(lattice, 1.0, 1.0, phonons, time=time, **options)
        acf, acf_se = run.acf[:, 0], run.acf_se[:, 0]
    else:
        run = simulate_ensemble(kind, 1.0, 1.0, 1/kn, alpha, phonons, time_step=time[1], max_lag=time[-1], chunk=1000,
                                **options)
        acf, acf_se = run.acf, run.acf_se

    # A table takes the conductivity from short flights, so there can be more phonons
    if variant == "re-emission" and alpha is None:  # The one case without a table
        kappa, kappa_se = 3*run.kappa_cv[0], 3*run.kappa_cv_se[0]
    else:
        options["correlation"] = False
        if alpha is None:
            table = pore_suppression_table(lattice, [kn], 10*phonons, **options)
        else:
            table = suppression_table(kind, alpha, [kn], 10*phonons, **options)
        kappa, kappa_se = table.suppression[0], table.suppression_se[0]
    dip_time, dip = find_dip(time, 3*acf, 3*acf_se)
    return kappa, kappa_se, dip, 3*acf_se[np.argmin(acf)], dip_time


def silicon(job):

    """
    Conductivity of silicon at 300 K across the pores of P3 Fig. 7, and with the same pores and distances scaled up

    :arg
        job: (layout, variant, spacings, phonons, seed)
            With the spacings of the pores [m]
    :returns
        kappa, kappa_se: np.ndarray
            For each spacing [W/(m K)], per volume of solid
    """

    layout, variant, spacings, phonons, seed = job
    spectrum = PhononSpectrum(*np.loadtxt(SILICON, delimiter=",", unpack=True))
    table = pore_suppression_table(PoreLattice(SPACING, PITCH, RADIUS, layout), None, phonons, rng=seed,
                                   correlation=False, **VARIANTS[variant])
    return np.array([multigray_conductivity(spectrum, table, spacing) for spacing in spacings]).T


def main(phonons=10000, seed=0, rows=ROWS, pores=PORES, spacings=(54.3e-9, 200e-9, 1000e-9)):

    """
    Print the tables

    :returns
        gray: {(kind, alpha, kn): array with one line for each of VARIANTS, see simulate}. "collisions" is NaN if there are no
            palisades
        crystal: {(layout, variant): result of silicon}
    """

    cases = [*rows, *pores]
    names = list(VARIANTS)[:4]
    palisades = [case for case in cases if case[0].endswith("Cyli")]
    seeds = iter(np.random.SeedSequence(seed).spawn(len(names)*len(cases) + 6 + len(palisades)))
    jobs = [(*case, name, phonons, next(seeds)) for case in cases for name in names]
    crystals = [(layout, name, spacings, 2*phonons, next(seeds)) for layout in LAYOUTS
                for name in ("published", "cosine", "all")]
    jobs += [(*case, "collisions", phonons, next(seeds)) for case in palisades]
    with ProcessPoolExecutor() as pool:
        values = {job[:4]: value for job, value in zip(jobs, pool.map(simulate, jobs))}
        crystal = {job[:2]: value for job, value in zip(crystals, pool.map(silicon, crystals))}
    gray = {case: np.array([values.get((*case, name), [np.nan]*5) for name in VARIANTS]) for case in cases}

    print("kappa_x over the bulk\nmodel      alpha      Kn" + "".join(f"{name:>19}" for name in VARIANTS) + "    all/published")
    for (kind, alpha, kn), lines in gray.items():
        ratio = lines[3, 0]/lines[0, 0]
        error = np.hypot(lines[3, 1], ratio*lines[0, 1])/lines[0, 0]
        print(f"{kind:10} {'' if alpha is None else alpha:5} {kn:7.2f}"
              + "".join(f"   {round(line[0], 6) + 0:.4f} +- {line[1]:.4f}" if np.isfinite(line[0]) else " "*19 for line in lines)
              + f"  {100*(ratio - 1):+6.1f} +- {100*error:.1f} %")
    print("\nDip of the HCACF over the bulk value at time 0, and its time over the mean lifetime")
    for (kind, alpha, kn), lines in gray.items():
        print(f"{kind:10} {'' if alpha is None else alpha:5} {kn:7.2f}"
              + "".join(f"   {line[2]:+.3f} +- {line[3]:.3f} at {line[4]:.2f}" if np.isfinite(line[2]) else
                        f"{'no dip' if np.isfinite(line[0]) else '':>26}" for line in lines))
    print("\nSilicon, 300 K, W/(m K)\npores      variant    " + "".join(f"{1e9*d:12.0f} nm" for d in spacings))
    for (layout, name), (kappa, kappa_se) in crystal.items():
        print(f"{layout:10} {name:11}" + "".join(f"{k:8.2f} +- {e:.2f}" for k, e in zip(kappa, kappa_se)))
    return gray, crystal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phonons", type=int, default=10000, help="for each point")
    parser.add_argument("--seed", type=int, default=0)
    main(**vars(parser.parse_args()))
