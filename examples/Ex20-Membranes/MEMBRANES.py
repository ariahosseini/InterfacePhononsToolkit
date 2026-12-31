"""
Silicon membranes with holes, against the Monte Carlo of Lacroix et al. and measurements, and pores at random places

    python MEMBRANES.py                    # about 4 minutes on 4 cores

All at 300 K with diffuse surfaces and the phonons of phono3py. Nothing is fitted. Conductivities are in W/(m K) and per
volume of solid.

1. Membranes of 145 nm with aligned or staggered holes. D. Lacroix, M. Isaiev, G. Pernot, J. Appl. Phys. 134, 025101 (2023)
   (L below) compute them with phonon Monte Carlo and the Green-Kubo formula, too. Datafiles/lacroix-2023.csv has their
   points and the measured values they compare with, from the figures. Their phonon lifetimes come from formulas, so
   both conductivities are compared relative to the membrane without holes.
   Their domain is 5 um wide, with a rim without holes at both sides, while the lattice here has no end. Part 1b has the
   aligned holes of two pitches in such a strip.

2. Membranes of 100 nm with holes of many sizes at random places. M. Sledzinska et al., Nanotechnology 30, 265401 (2019)
   (S below) measure them and compute them with Monte Carlo. The diameters here follow the lines in the insets of S Fig. 1,
   read by eye to about 0.02. The holes do not overlap. Average over several cells and both directions.

3. The pores of P3 Fig. 7 at random places, all of one radius or of mixed radii, with the same porosity and the same mean
   radius (of the logarithm). Average over several cells.

P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from interfacephonons.confined_conductivity import film_in_plane
from interfacephonons.phonon_spectrum import load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_cell import PoreCell, random_pores
from interfacephonons.pore_ray_tracing import PoreLattice, pore_spectrum_acf

NM = 1e-9
THICKNESS = 145  # [nm], part 1
POINTS = {(row[0], float(row[1]), float(row[2])): tuple(float(value or "nan") for value in row[3:])  # {(layout, pitch [nm],
          for row in (line.split(",") for line in (Path(__file__).parent/"Datafiles"/"lacroix-2023.csv").read_text()
                      .splitlines() if line[0] != "#" and line[:6] != "layout")}  # radius [nm]): (kappa, error, measured)}
BULK, PLAIN = 127.8, 63.18  # Bulk silicon and the membrane without holes in L, Sec. 3
WIDTH, COLUMNS = 5000, {160: 30, 500: 9}  # Width of their domain [nm] and holes across it for each pitch [nm], L Sec. 3.2
SAMPLES = {0.25: ((73, 109, 133, 154, 187, 217, 250, 279, 310, 357, 431, 500),  # {porosity: (diameter [nm],
                  (0, 0.265, 0.375, 0.47, 0.617, 0.73, 0.818, 0.879, 0.929, 0.971, 0.993, 1)),  # share of smaller holes)}
           0.37: ((75, 106, 127, 158, 199, 241, 282, 324, 386, 443, 490, 552, 615, 677, 768, 797, 1134),
                  (0, 0.183, 0.275, 0.36, 0.466, 0.561, 0.64, 0.717, 0.799, 0.873, 0.915, 0.949, 0.971, 0.977, 0.99, 0.994, 1))}
RANDOM = {0: (59.26, 1.33, 60, 3), 0.25: (35.61, 0.14, 19, 3), 0.37: (30.01, 0.14, 11, 3)}  # S Table 1: {porosity: (Monte
SAMPLE_THICKNESS, SAMPLE_CELLS, HOLES = 100, 8, 40  # Carlo, error, measured, error)}. [nm], and holes in each cell
P3 = {layout: PoreLattice(54.3*NM, 13.03*NM, 5.43*NM, layout) for layout in ("aligned", "staggered")}
CELLS, PORES, SPREAD = 6, 48, 0.4  # Random cells of each kind, pores in each, and standard deviation of log(radius)
TIME = np.linspace(0, 40e-12, 101)  # [s]


def membrane(layout: str, pitch: float, radius: float, columns: int = 0) -> PoreCell:
    """Holes on a square lattice (aligned) or a triangular one with close rows along x (staggered). Lengths in nm

    With "columns" there are that many aligned holes across a strip of 5 um, with a rim without holes at both sides, as
    in L. The strips repeat along y here, while in L their sides are diffuse surfaces.
    """
    if columns:
        places = WIDTH/2 + pitch*(np.arange(columns) - (columns - 1)/2)
        return PoreCell(pitch*NM, WIDTH*NM, [(0, y*NM, radius*NM) for y in places], THICKNESS*NM)
    if layout == "aligned":
        return PoreCell(pitch*NM, pitch*NM, [(0, 0, radius*NM)], THICKNESS*NM)
    high = np.sqrt(3)*pitch
    return PoreCell(pitch*NM, high*NM, np.array([(0, 0, radius), (pitch/2, high/2, radius)])*NM, THICKNESS*NM)


def trace_membrane(job):
    """Conductivity and its error for (layout, pitch [nm], radius [nm], columns, phonons, seed)"""
    *shape, phonons, seed = job
    run = transport(membrane(*shape), load_silicon(300), num_phonons=phonons, rng=seed)
    return run.kappa, run.kappa_se


def sample(porosity: float, seed: int = 0) -> PoreCell:
    """A random cell with the hole sizes of S, one hole from each of HOLES equal parts of the distribution"""
    rng = np.random.default_rng(seed)
    diameters, share = SAMPLES[porosity]
    radii = np.interp((np.arange(HOLES) + rng.random(HOLES))/HOLES, share, diameters)/2
    return random_pores(radii*NM, porosity, SAMPLE_THICKNESS*NM, gap=5*NM, rng=rng)


def trace_sample(job):
    """Conductivity of one random cell, average of both directions, for (porosity, phonons, seed)"""
    porosity, phonons, seed = job
    cell = sample(porosity, seed)
    return np.mean([transport(one, load_silicon(300), num_phonons=phonons, rng=seed).kappa for one in (cell, cell.turned())])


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


def film(thickness: float) -> float:
    """Conductivity of the membrane without holes, by Fuchs's formula. "thickness" in nm"""
    silicon = load_silicon(300)
    return np.sum(silicon.kappa*film_in_plane(silicon.mean_free_path, thickness*NM))


def rms(values) -> float:
    """Root mean square"""
    return np.sqrt(np.mean(np.square(values)))


def main(phonons=3000, seed=0):

    """
    Print the tables

    :returns
        holes: {(layout, pitch, radius): (kappa, error)} at the points of L
        strip: the same for the aligned holes in a strip of 5 um
        samples: {porosity: array of the conductivity of each random cell}
        disorder: {kind: list of the results of trace_pores}
    """

    plain, bulk = film(THICKNESS), load_silicon(300).kappa.sum()
    wide = [shape for shape in POINTS if shape[0] == "aligned" and shape[1] in COLUMNS]
    jobs = [(*shape, 0) for shape in POINTS] + [(*shape, COLUMNS[shape[1]]) for shape in wide]
    cells = [(porosity, i) for porosity in SAMPLES for i in range(SAMPLE_CELLS)]
    kinds = [(kind, i) for kind in ("aligned", "staggered", "random", "mixed") for i in range(1 if kind in P3 else CELLS)]
    with ProcessPoolExecutor() as pool:
        traced = pool.map(trace_membrane, [(*one, phonons, seed + i) for i, one in enumerate(jobs)])
        mixed = pool.map(trace_sample, [(porosity, phonons, seed + i) for porosity, i in cells])
        runs = pool.map(trace_pores, [(kind, 3*phonons, seed + i) for kind, i in kinds])
        traced = list(traced)
        holes, strip = dict(zip(POINTS, traced)), dict(zip(wide, traced[len(POINTS):]))
        samples, disorder = {}, {}
        for (porosity, _), one in zip(cells, mixed):
            samples.setdefault(porosity, []).append(one)
        for (kind, _), one in zip(kinds, runs):
            disorder.setdefault(kind, []).append(one)
    samples = {porosity: np.array(values) for porosity, values in samples.items()}

    print(f"Silicon at 300 K: bulk {bulk:.1f}, membrane of {THICKNESS} nm {plain:.1f} W/(m K), ratio {plain/bulk:.3f} "
          f"(Lacroix {PLAIN}/{BULK} = {PLAIN/BULK:.3f})")
    print("\nMembranes with holes: kappa over that without holes, minus the same of Lacroix et al., and the conductivity itself "
          "over the measured one")
    print(f"{'':10}pitch [nm]  points  mean difference  root mean square  largest    ours/measured  theirs/measured")
    for name, results in (("", holes), (" 5 um", strip)):
        for layout, pitch in dict.fromkeys(shape[:2] for shape in results):
            ours, (theirs, _, measured) = (np.array([results[shape][0] for shape in results if shape[:2] == (layout, pitch)]),
                                           np.array([POINTS[shape] for shape in results if shape[:2] == (layout, pitch)]).T)
            off = ours/plain - theirs/PLAIN
            print(f"{layout + name:14} {pitch:5.0f} {len(off):7} {off.mean():+16.3f} {rms(off):17.3f} {np.abs(off).max():8.3f}"
                  f" {np.nanmean(ours/measured):16.2f} {np.nanmean(theirs/measured):16.2f}")
    off = np.array([results[0]/plain - POINTS[shape][0]/PLAIN for shape, results in holes.items()])
    print(f"All {len(off)} points: mean {off.mean():+.3f}, root mean square {rms(off):.3f}, largest {np.abs(off).max():.3f}")

    print(f"\nMembranes of {SAMPLE_THICKNESS} nm with random holes of many sizes: kappa, Monte Carlo of Sledzinska et al., measured")
    print(f"porosity  0 %   {film(SAMPLE_THICKNESS):5.1f}          " + "{:5.1f} +- {:.1f}   {} +- {}".format(*RANDOM[0]))
    for porosity, values in samples.items():
        print(f"porosity {100*porosity:2.0f} %   {values.mean():5.1f} +- {values.std(ddof=1)/np.sqrt(len(values)):.1f}   "
              + "{:5.1f} +- {:.1f}   {} +- {}".format(*RANDOM[porosity]))

    print("\nPores of P3 Fig. 7, without surfaces: kappa, and the lowest point of the HCACF over its start")
    for kind, results in disorder.items():
        kappa = np.array([one[0] for one in results])
        acf, error = np.mean([one[2] for one in results], axis=0), np.sqrt(np.sum([one[3]**2 for one in results], axis=0))
        low, spread = np.argmin(acf), kappa.std(ddof=1)/np.sqrt(len(kappa)) if len(kappa) > 1 else results[0][1]
        print(f"{kind:10} {kappa.mean():6.2f} +- {spread:.2f}   {acf[low]:7.3f} +- {error[low]/len(results):.3f} "
              f"at {1e12*TIME[low]:.0f} ps")
    return holes, strip, samples, disorder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phonons", type=int, default=3000, help="for each Knudsen number. Three times as many for part 3")
    parser.add_argument("--seed", type=int, default=0)
    main(**vars(parser.parse_args()))
