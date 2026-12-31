"""
Heat between rough pores in silicon: long waves see a smooth surface, short waves a rough one

    python ROUGHNESS.py                          # silicon at 300 K, about 3 minutes on 4 cores
    python ROUGHNESS.py --phonons 2000           # a quick look
    python ROUGHNESS.py --temperature 100

Each phonon with the wave number k is reflected like by a mirror with the probability exp(-4 k^2 eta^2 cos^2(theta)), where
eta is the rms roughness (Ziman's formula, see interfacephonons.rough_surface). The rest is diffuse. The pores are the aligned and
staggered cylinders of P3 Fig. 7, and the same with all lengths scaled together at a fixed roughness.

The values of the roughness are examples. For a real sample use the measured one.

P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
Conductivities are in W/(m K) and per volume of solid.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from interfacephonons.phonon_spectrum import load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_ray_tracing import LAYOUTS, PoreLattice, pore_spectrum_acf
from interfacephonons.rough_surface import mean_specularity

PORES = {layout: PoreLattice(54.3e-9, 13.03e-9, 5.43e-9, layout) for layout in LAYOUTS}  # [m], P3 Fig. 7
SPACINGS = np.array([54.3, 200, 1000])*1e-9  # [m]
ROUGHNESS = np.array([0, 0.1, 0.2, 0.3, 0.5, 1, 1000])*1e-9  # [m]. The last one stands for diffuse pores
NAMES = ["mirror", *(f"{1e9*value:g} nm" for value in ROUGHNESS[1:-1]), "diffuse"]
KN = np.logspace(-2, 2, 25)  # Knudsen numbers of the table [unit-less]
TIME = np.linspace(0, 40e-12, 101)  # [s]


def trace(job):
    """Result for one layout, which serves all sizes and roughnesses. "job" is (layout, temperature, phonons, seed)"""
    layout, temperature, phonons, seed = job
    return transport(PORES[layout], load_silicon(temperature), num_phonons=phonons, rng=seed, roughness=ROUGHNESS[1],
                     kn=KN)


def dip(job):
    """Lowest value of the HCACF between aligned pores over its value in the bulk at time 0, its error and time [ps]"""
    roughness, temperature, phonons, seed = job
    silicon = load_silicon(temperature)
    acf, acf_se = pore_spectrum_acf(silicon, PORES["aligned"], TIME, phonons, rng=seed, roughness=roughness)
    lowest, start = np.argmin(acf), np.sum(silicon.heat_capacity*silicon.speed**2)/3
    return acf[lowest]/start, acf_se[lowest]/start, 1e12*TIME[lowest]


def main(temperature=300.0, phonons=20000, seed=0):

    """
    Print the tables

    :returns
        runs: {layout: TransportResult}
        dips: list of (depth, error, time [ps]) for ROUGHNESS
    """

    with ProcessPoolExecutor() as pool:
        runs = pool.map(trace, [(layout, temperature, phonons, seed + i) for i, layout in enumerate(LAYOUTS)])
        dips = pool.map(dip, [(value, temperature, phonons, seed + 10 + i) for i, value in enumerate(ROUGHNESS)])
        runs, dips = dict(zip(LAYOUTS, runs)), list(dips)
    silicon = runs["aligned"].spectrum
    print(f"Silicon, {temperature:g} K, bulk {silicon.kappa.sum():.1f} W/(m K)")

    order = np.argsort(silicon.wave_number)
    below = np.cumsum(silicon.kappa[order])/silicon.kappa.sum()
    quarter, half, rest = (2e9*np.pi/silicon.wave_number[order][np.searchsorted(below, share)] for share in (0.25, 0.5, 0.75))
    print(f"Wavelength of the phonons that carry the heat in the bulk: median {half:.1f} nm, quartiles {rest:.1f} and "
          f"{quarter:.1f} nm")

    print("\nPercent of an isotropic gas that a pore reflects like a mirror\nwavelength [nm]"
          + "".join(f"{name:>9}" for name in NAMES[1:-1]))
    for wavelength in (1, 2, 5, 10, 50):
        print(f"{wavelength:15}" + "".join(
            f"{100*mean_specularity(2e9*np.pi/wavelength*value):9.1f}" for value in ROUGHNESS[1:-1]))

    print("\nConductivity" + " "*6 + "".join(f"{name:>15}" for name in NAMES))
    for layout, run in runs.items():
        for spacing in SPACINGS:
            results = [run.scaled(spacing, value) for value in ROUGHNESS]
            print(f"{layout:9} {1e9*spacing:5.0f} nm" + "".join(f"{one.kappa:8.2f} +- {one.kappa_se:.2f}" for one in results))

    print("\nPercent of the heat below 4 THz")
    for layout, run in runs.items():
        for spacing in SPACINGS:
            heat = [run.scaled(spacing, value).redistribution("frequency", [0, 4, 20])[2] for value in ROUGHNESS]
            print(f"{layout:9} {1e9*spacing:5.0f} nm" + "".join(f"{100*one[0]/one.sum():15.1f}" for one in heat))

    print("\nDip of the HCACF, aligned pores 54 nm apart, over the bulk value at time 0")
    for name, (depth, error, time) in zip(NAMES, dips):
        print(f"{name:>9} {depth:8.4f} +- {error:.4f} at {time:.1f} ps")
    return runs, dips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--temperature", type=float, default=300.0, help="100, 200, 300, 400, 500 or 600 [K]")
    parser.add_argument("--phonons", type=int, default=20000, help="for each Knudsen number and roughness")
    parser.add_argument("--seed", type=int, default=0)
    main(**vars(parser.parse_args()))
