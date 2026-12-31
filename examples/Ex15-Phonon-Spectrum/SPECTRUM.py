"""
Heat between pores with the phonon spectrum of a crystal from phono3py, and which phonons still carry it

    python SPECTRUM.py                                                # silicon at 300 K, about a minute
    python SPECTRUM.py --temperature 100
    python SPECTRUM.py --file kappa-m313131.hdf5                      # another crystal, from phono3py
    python SPECTRUM.py --mean-free-path 100                           # one mean free path [nm] for all phonons instead
    python SPECTRUM.py --mean-free-path 0                             # the same, from kinetic theory
    python SPECTRUM.py --file kappa-m313131.hdf5 --classical --no-isotopes   # to compare with molecular dynamics
    python SPECTRUM.py --file kappa-m313131.hdf5 --classical --published     # the model of P3, as in its Fig. 7

The pores are the aligned and staggered diffuse cylinders of P3 Fig. 7, and the same with all lengths scaled together. run.sh
computes the file for Stillinger-Weber silicon with LAMMPS and phono3py. Datafiles/ has the result.

P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
Conductivities are in W/(m K) and per volume of solid.
"""

import argparse

import numpy as np

from interfacephonons.phonon_spectrum import load_phono3py, load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_ray_tracing import LAYOUTS, PoreLattice
from interfacephonons.ray_tracing import PUBLISHED

SPACING, PITCH, RADIUS = 54.3e-9, 13.03e-9, 5.43e-9  # [m], P3 Fig. 7
SPACINGS = np.array([54.3, 200, 1000, 5000])*1e-9  # [m]
FREQUENCIES = np.arange(0, 17, 2)  # [THz]


def main(file=None, temperature=300.0, classical=False, isotopes=True, mean_free_path=None, published=False,
         phonons=20000, seed=0):

    """
    Print the tables. mean_free_path is in nm

    :returns
        results: {layout: list of TransportResult for SPACINGS}
    """

    options = dict(classical=classical, isotopes=isotopes)
    spectrum = load_phono3py(file, temperature, **options) if file else load_silicon(temperature, **options)
    if mean_free_path is not None:
        spectrum = spectrum.gray(mean_free_path*1e-9 or None)
        print(f"One mean free path, {1e9*spectrum.mean_free_path[0]:.1f} nm")
    print(f"{file or 'Silicon'}, {temperature:g} K: bulk {spectrum.kappa.sum():.1f} W/(m K)")

    results = {}
    for layout in LAYOUTS:
        pores = PoreLattice(SPACING, PITCH, RADIUS, layout)
        # One table for all sizes
        kn = np.logspace(-2, 2, 33) if mean_free_path is None else spectrum.mean_free_path/SPACINGS
        run = transport(pores, spectrum, num_phonons=phonons, rng=seed, kn=kn, **(PUBLISHED if published else {}))
        results[layout] = [run.scaled(spacing) for spacing in SPACINGS]

    print("\nConductivity between the pores\nspacing [nm]" + "".join(f"{layout:>19}" for layout in LAYOUTS))
    for i, spacing in enumerate(SPACINGS):
        print(f"{1e9*spacing:12.0f}" + "".join(f"{runs[i].kappa:11.2f} +- {runs[i].kappa_se:.2f}" for runs in results.values()))
    if mean_free_path is None:
        print("\nPercent of the heat in each range of frequencies\nTHz         " + "".join(
            f"{f'{a}-{b}':>7}" for a, b in zip(FREQUENCIES, FREQUENCIES[1:])))
        _, bulk, _ = results["aligned"][0].redistribution("frequency", FREQUENCIES)
        rows = [("bulk", bulk)] + [(f"{layout[:7]} {1e9*run.spacing:.0f}", run.redistribution("frequency", FREQUENCIES)[2])
                                   for layout, runs in results.items() for run in runs]
        for name, heat in rows:
            print(f"{name:12}" + "".join(f"{100*share:7.1f}" for share in heat/heat.sum()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", help="kappa-m*.hdf5 of phono3py; default: silicon that comes with the toolkit")
    parser.add_argument("--temperature", type=float, default=300.0, help="[K]")
    parser.add_argument("--classical", action="store_true", help="heat capacity k_B for every mode")
    parser.add_argument("--no-isotopes", dest="isotopes", action="store_false", help="one mass for each element")
    parser.add_argument("--mean-free-path", type=float, help="one for all phonons [nm], 0 for that of kinetic theory")
    parser.add_argument("--published", action="store_true", help="the ray tracing model of P3")
    parser.add_argument("--phonons", type=int, default=20000, help="for each Knudsen number")
    parser.add_argument("--seed", type=int, default=0)
    main(**vars(parser.parse_args()))
