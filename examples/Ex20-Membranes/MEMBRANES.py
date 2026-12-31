"""
Silicon membranes with holes, against the Monte Carlo of Lacroix et al., and pores at random places against a lattice

    python MEMBRANES.py                    # about a minute on 4 cores
    python MEMBRANES.py --phonons 1000     # a quick look

1. Silicon membranes of 145 nm with holes through them, aligned or staggered, at 300 K with diffuse surfaces. D. Lacroix, M.
   Isaiev, G. Pernot, J. Appl. Phys. 134, 025101 (2023) (L below) compute them with phonon Monte Carlo and the Green-Kubo
   formula, too. They fit their conductivities for each pitch a by Eq. 14, with one mean free path per pitch:

       kappa/kappa_membrane = 1/(1 + mfp/((1 - phi) D)),  D = (2 a^2 - pi R^2)/(pi R) aligned, with sqrt(3) a^2 staggered

   These fits, and not their single points, are compared here. Equation and mean free paths were read from a text copy of
   the paper. Their phonon lifetimes come from formulas of the Callaway type, those here from phono3py. Both ratios are to
   the membrane without holes, and ours is per volume of solid. Nothing is fitted here.

2. The pores of P3 Fig. 7 at random places, all of one radius or of mixed radii, with the same porosity and the same mean
   radius (of the logarithm). Average over several cells.

P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
Conductivities are in W/(m K) and per volume of solid.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from util.confined_conductivity import film_in_plane
from util.phonon_spectrum import load_silicon
from util.phonon_transport import transport
from util.pore_cell import PoreCell, random_pores
from util.pore_ray_tracing import PoreLattice, pore_spectrum_acf

NM = 1e-9
THICKNESS = 145  # [nm]
FITTED = {"aligned": {160: 227.7, 200: 226.2, 300: 222.2, 350: 254.0, 500: 282.9},  # {pitch [nm]: mfp [nm]}, L Fig. 8
          "staggered": {160: 217.7, 200: 223.7, 350: 260.2, 500: 257.2}}  # L Fig. 11
POROSITY = (0.05, 0.2, 0.4, 0.6)
P3 = {layout: PoreLattice(54.3*NM, 13.03*NM, 5.43*NM, layout) for layout in ("aligned", "staggered")}
CELLS, PORES, SPREAD = 6, 48, 0.4  # Random cells of each kind, pores in each, and standard deviation of log(radius)
TIME = np.linspace(0, 40e-12, 101)  # [s]


def hole_radius(layout: str, pitch: float, porosity: float) -> float:
    """Radius of the holes for a porosity, unit of the pitch"""
    return pitch*np.sqrt(porosity*(1 if layout == "aligned" else np.sqrt(3)/2)/np.pi)


def lacroix(layout: str, pitch: float, porosity: float) -> float:
    """L Eq. 14 with their mean free path for this pitch [unit-less]. "pitch" in nm"""
    circle = np.pi*hole_radius(layout, pitch, porosity)
    free = ((2 if layout == "aligned" else np.sqrt(3))*pitch**2 - circle**2/np.pi)/circle
    return 1/(1 + FITTED[layout][pitch]/((1 - porosity)*free))


def membrane(layout: str, pitch: float, porosity: float) -> PoreCell:
    """Holes on a square lattice (aligned) or a triangular one with close rows along x (staggered). "pitch" in nm"""
    radius = hole_radius(layout, pitch, porosity)
    if layout == "aligned":
        return PoreCell(pitch*NM, pitch*NM, [(0, 0, radius*NM)], THICKNESS*NM)
    high = np.sqrt(3)*pitch
    return PoreCell(pitch*NM, high*NM, np.array([(0, 0, radius), (pitch/2, high/2, radius)])*NM, THICKNESS*NM)


def trace_membrane(job):
    """Conductivity and its error for (layout, pitch [nm], porosity, phonons, seed)"""
    *shape, phonons, seed = job
    run = transport(membrane(*shape), load_silicon(300), num_phonons=phonons, rng=seed)
    return run.kappa, run.kappa_se


def pores(kind: str, seed: int = 0):
    """The pores of P3 Fig. 7: "aligned", "staggered", "random", or "mixed", random with a log-normal spread of the radii"""
    if kind in P3:
        return P3[kind]
    rng = np.random.default_rng(seed)
    radii = P3["aligned"].radius*(np.ones(PORES) if kind == "random" else rng.lognormal(0, SPREAD, PORES))
    return random_pores(radii, P3["aligned"].porosity, gap=0.5*NM, rng=rng)


def trace_pores(job):
    """Conductivity, its error, and the HCACF over its start with its error, for (kind, phonons, seed)"""
    kind, phonons, seed = job
    silicon, geometry = load_silicon(300), pores(kind, seed)
    run = transport(geometry, silicon, num_phonons=phonons, rng=seed)
    acf, acf_se = pore_spectrum_acf(silicon, geometry, TIME, phonons, rng=seed)
    return run.kappa, run.kappa_se, acf/acf[0], acf_se/acf[0]


def main(phonons=4000, seed=0):

    """
    Print the tables

    :returns
        plain: conductivity of the membrane without holes
        holes: {(layout, pitch, porosity): (kappa, error)}
        disorder: {kind: list of the results of trace_pores}
    """

    silicon = load_silicon(300)
    bulk, plain = silicon.kappa.sum(), np.sum(silicon.kappa*film_in_plane(silicon.mean_free_path, THICKNESS*NM))
    shapes = [(layout, pitch, phi) for layout, pitches in FITTED.items() for pitch in pitches for phi in POROSITY]
    kinds = [(kind, i) for kind in ("aligned", "staggered", "random", "mixed") for i in range(1 if kind in P3 else CELLS)]
    with ProcessPoolExecutor() as pool:
        holes = pool.map(trace_membrane, [(*shape, phonons, seed + i) for i, shape in enumerate(shapes)])
        runs = pool.map(trace_pores, [(kind, phonons, seed + i) for kind, i in kinds])
        holes = dict(zip(shapes, holes))
        disorder = {}
        for (kind, _), one in zip(kinds, runs):
            disorder.setdefault(kind, []).append(one)

    print(f"Silicon at 300 K: bulk {bulk:.1f}, membrane of {THICKNESS} nm {plain:.1f} W/(m K), ratio {plain/bulk:.3f} "
          f"(Lacroix 63.18/127.8 = {63.18/127.8:.3f})")
    print("\nMembranes with holes: kappa over that of the membrane without holes, and the fit of Lacroix et al.")
    print("pitch [nm]" + " "*9 + "".join(f"{f'porosity {phi:g}':>24}" for phi in POROSITY))
    for layout, pitches in FITTED.items():
        for pitch in pitches:
            print(f"{layout:9} {pitch:6}   " + "".join(
                f"{holes[layout, pitch, phi][0]/plain:10.3f} +- {holes[layout, pitch, phi][1]/plain:.3f} "
                f"{lacroix(layout, pitch, phi):.3f}" for phi in POROSITY))
    off = np.array([value[0]/plain - lacroix(*shape) for shape, value in holes.items()])
    print(f"Difference: mean {off.mean():+.3f}, root mean square {np.sqrt(np.mean(off**2)):.3f}, "
          f"largest {np.abs(off).max():.3f}")

    print("\nPores of P3 Fig. 7, without surfaces: kappa, and the lowest point of the HCACF over its start")
    for kind, results in disorder.items():
        kappa = np.array([one[0] for one in results])
        acf, error = np.mean([one[2] for one in results], axis=0), np.sqrt(np.sum([one[3]**2 for one in results], axis=0))
        low, spread = np.argmin(acf), kappa.std(ddof=1)/np.sqrt(len(kappa)) if len(kappa) > 1 else results[0][1]
        print(f"{kind:10} {kappa.mean():6.2f} +- {spread:.2f}   {acf[low]:7.3f} +- {error[low]/len(results):.3f} "
              f"at {1e12*TIME[low]:.0f} ps")
    return plain, holes, disorder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phonons", type=int, default=4000, help="for each Knudsen number, and for each HCACF")
    parser.add_argument("--seed", type=int, default=0)
    main(**vars(parser.parse_args()))
