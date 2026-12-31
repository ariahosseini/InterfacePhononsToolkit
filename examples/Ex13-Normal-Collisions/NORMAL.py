"""
How much heat normal collisions let through between pores: silicon at 100 and 300 K, and a gray gas

By default every collision inside the crystal forgets the direction of the phonon. Here only Umklapp collisions and isotopes
do; normal ones conserve the total momentum, see interfacephonons/normal_scattering.py. The script compares the two for the resolved
pores of P3 Fig. 7 with diffuse surfaces: the conductivity across them and the dip of the HCACF.

    python NORMAL.py                   # about a minute on 4 cores
    python NORMAL.py --phonons 1000    # quick look

P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.

Datafiles/silicon-*K-normal.csv.gz has one row for each phonon mode: heat capacity [J/(m^3 K)], group velocity [m/s], mean
lifetime [s], share of normal collisions, and the momentum over the energy along and across the velocity [s/m].
../README.md says how it was made. Nothing is fitted here. Conductivities are in W/(m K), per volume of solid.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from interfacephonons.normal_scattering import (
    NormalSpectrum,
    callaway_conductivity,
    drift_conductivity,
    pore_drift_acf,
    pore_drift_table,
)
from interfacephonons.pore_ray_tracing import LAYOUTS, PoreLattice

DATA = Path(__file__).parent / "Datafiles"
SPACING, PITCH, RADIUS = 54.3, 13.03, 5.43  # [nm], P3 Fig. 7
SPACINGS = (54.3e-9, 200e-9, 1e-6, 10e-6)  # [m], all lengths scaled together
GRAY = [(kn, normal) for kn in (0.1, 0.32, 1.0, 3.2, 10.0) for normal in (0.5, 0.8)]
TEMPERATURES = (100, 300)  # [K]


def load_silicon(temperature: int) -> NormalSpectrum:
    """The stored spectrum at 100 or 300 K"""
    file = DATA / f"silicon-{temperature}K-normal.csv.gz"
    return NormalSpectrum(*np.loadtxt(file, delimiter=",", unpack=True))


def gray_gas(kn: float, normal: float) -> NormalSpectrum:
    """One mode, with lengths over the spacing of the pores. Its bulk conductivity without drift is 1 [unit-less]"""
    return NormalSpectrum([3/kn], [1.0], [kn], [normal], [1.0])


def conductivities(job):

    """
    :arg
        job: (layout, phonons, seed)
    :returns
        silicon: {(temperature, spacing): DriftConductivity [W/(m K)]}
        gray: {(kn, normal): DriftConductivity over the bulk without drift [unit-less]}
    """

    layout, phonons, seed = job
    table = pore_drift_table(PoreLattice(SPACING, PITCH, RADIUS, layout), None, phonons, rng=seed)
    silicon = {(t, d): drift_conductivity(load_silicon(t), table, d) for t in TEMPERATURES for d in SPACINGS}
    return silicon, {case: drift_conductivity(gray_gas(*case), table, 1.0) for case in GRAY}


def correlation(job):

    """
    HCACF over its bulk value at time 0

    :arg
        job: (layout, kn, normal, phonons, seed). "kn" None is silicon at 300 K with pores 54 nm apart
    :returns
        run: DriftCorrelation. Times over the mean lifetime, or in s for silicon
    """

    layout, kn, normal, phonons, seed = job
    if kn is None:
        spectrum, time = load_silicon(300), np.linspace(0, 40e-12, 161)
        lattice = PoreLattice(SPACING*1e-9, PITCH*1e-9, RADIUS*1e-9, layout)
    else:
        spectrum, time = NormalSpectrum([3.0], [1.0], [1.0], [normal], [1.0]), np.arange(200)*0.02*min(1, 1/kn)
        lattice = PoreLattice(SPACING, PITCH, RADIUS, layout).over(SPACING*kn)
    run = pore_drift_acf(spectrum, lattice, time, phonons, rng=seed)
    start = np.sum(spectrum.heat_capacity*spectrum.speed**2)/3
    for name in ("acf", "acf_se", "without", "without_se"):
        setattr(run, name, getattr(run, name)/start)
    return run


def main(phonons=20000, seed=0, correlations=((1.0, 0.5), (1.0, 0.8), (0.32, 0.8), (None, None))):

    """
    Print the tables

    :returns
        tables: {layout: result of "conductivities"}
        runs: {(layout, kn, normal): result of "correlation"}
    """

    seeds = np.random.SeedSequence(seed).spawn(2 + 2*len(correlations))
    cases = [(layout, *case) for layout in LAYOUTS for case in correlations]
    with ProcessPoolExecutor() as pool:
        first = pool.map(conductivities, [(layout, phonons, s) for layout, s in zip(LAYOUTS, seeds)])
        runs = pool.map(correlation, [(*case, phonons//5, s) for case, s in zip(cases, seeds[2:])])
        tables, runs = dict(zip(LAYOUTS, first)), dict(zip(cases, runs))

    print("Silicon\npores         T      d [nm]   all resist        normal ones conserve momentum")
    for t in TEMPERATURES:
        spectrum = load_silicon(t)
        bulk, callaway = spectrum.kappa.sum(), callaway_conductivity(spectrum)
        print(f"{'bulk':10} {t:4} K {'':8}   {bulk:7.2f}           {callaway:7.2f}           {100*(callaway/bulk - 1):+6.2f} %")
    for layout, (silicon, _) in tables.items():
        for (t, d), run in silicon.items():
            print(f"{layout:10} {t:4} K {1e9*d:8.0f}   {run.without:7.2f} +- {run.without_se:.2f}   {run.kappa:7.2f} +- "
                  f"{run.kappa_se:.2f}   {100*run.gain:+6.2f} +- {100*run.gain_se:.2f} %")
    print("\nGray gas, over the bulk without drift\npores           Kn   normal   all resist           conserve")
    for layout, (_, gray) in tables.items():
        for (kn, normal), run in gray.items():
            print(f"{layout:10} {kn:7.2f} {normal:7.1f}   {run.without:.4f} +- {run.without_se:.4f}   {run.kappa:.4f} +- "
                  f"{run.kappa_se:.4f}   {100*run.gain:+6.1f} +- {100*run.gain_se:.1f} %")
    print("\nLowest value of the HCACF over the bulk value at time 0\npores           Kn   normal   all resist         conserve")
    for (layout, kn, normal), run in runs.items():
        low, high = np.argmin(run.without), np.argmin(run.acf)
        name = "     Si, 300 K" if kn is None else f"{kn:7.2f} {normal:7.1f}"
        print(f"{layout:10} {name:15}   {run.without[low]:+.3f} +- {run.without_se[low]:.3f}   {run.acf[high]:+.3f} +- "
              f"{run.acf_se[high]:.3f}")
    return tables, runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phonons", type=int, default=20000, help="for each Knudsen number. The HCACF takes a fifth")
    parser.add_argument("--seed", type=int, default=0)
    main(**vars(parser.parse_args()))
