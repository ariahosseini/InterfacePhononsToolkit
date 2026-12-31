"""
Green-Kubo molecular dynamics against the ray tracing for the same pores: the whole HCACF and the conductivity

    python COMPARE.py small                 # reads run/current.small-*, prints a table, writes run/small-*.csv
    python COMPARE.py small --only none     # one of none, aligned, staggered

It takes the runs that are there, also while others still go on. The ray tracing has the phonons of the same potential
(Example 15), classical and with one atomic mass, and no parameter that is adjusted: the pores have the volume that the missing
atoms had. Its curves are

    rays         the default, diffuse pores
    mirror       the default, but every pore reflects like a mirror
    published    the model of the papers

All curves are per volume of solid, in W/(m K ps), and averaged over the same time step. For crystals that share A(0) the table
also has the depth of the dip over sum C v^2/3, where the curve of the crystal without pores starts.
"""

import argparse
from pathlib import Path

import numpy as np

from interfacephonons.green_kubo import heat_current_acf, read_current
from interfacephonons.phonon_spectrum import load_phono3py, multigray_acf
from interfacephonons.pore_ray_tracing import PoreLattice, pore_spectrum_acf, pore_suppression_table
from interfacephonons.ray_tracing import PUBLISHED

HERE = Path(__file__).parent
SPECTRUM = HERE.parent/"Ex15-Phonon-Spectrum"/"Datafiles"/"sw-silicon-kappa-m313131.hdf5"
CELLS = {"test": (24, 6), "small": (50, 12), "paper": (100, 24)}  # Cubic cells along x and y, as in run.sh
LAYOUTS = ("none", "aligned", "staggered")
SAMPLING = 0.02e-12  # [s], of in.current
STEP = 0.5e-12  # [s]
COLUMNS = ("time_ps", "md", "md_se", "usual", "usual_se", "kappa", "kappa_se", "kappa_usual", "kappa_usual_se", "rays",
           "rays_se", "mirror", "mirror_se", "published", "published_se")


def molecular_dynamics(folder, case, max_time, step=STEP, temperature=300.0):

    """
    :returns
        result: CurrentCorrelation
            Columns along x: the exact current, and that of LAMMPS. Without pores the mean over x, y and z
        lattice_constant: float
            [m]
        solid: float
            Volume fraction of the solid [unit-less]
        length: float
            Of all runs together [s]
    """

    runs, cells = [], []
    for cell in sorted(folder.glob(f"cell.{case}.*")):
        parts = folder.glob(f"current.{cell.name[5:]}.*")
        parts = sorted(parts, key=lambda path: int(path.suffix[1:]))
        if parts:
            runs.append(read_current(parts)[1])
            cells.append(np.loadtxt(cell))
    if not runs:
        return None
    a, volume, atoms, full = np.mean(cells, axis=0)
    result = heat_current_acf(runs, SAMPLING, 1e-30*volume*atoms/full, temperature, max_time, step)
    for name in ("acf", "kappa"):
        values, errors = getattr(result, name), getattr(result, f"{name}_se")
        if case.endswith("none"):  # x, y and z of a crystal are independent samples
            values = values.reshape(-1, 2, 3).mean(axis=2)
            errors = np.sqrt((errors.reshape(-1, 2, 3)**2).sum(axis=2))/3
        else:
            values, errors = values[:, [0, 3]], errors[:, [0, 3]]
        setattr(result, name, values)
        setattr(result, f"{name}_se", errors)
    return result, 1e-10*a, atoms/full, SAMPLING*sum(len(run) for run in runs)


def ray_tracing(phonons, pores, time, num_phonons, seed=0):

    """
    HCACF of the three models and its standard error [W/(m K s)], {name: (acf, acf_se)}. "pores" is None for the crystal
    """

    if pores is None:
        live = phonons.lifetime > 0
        amplitude, rate = (phonons.heat_capacity*phonons.speed**2/3)[live], 1/phonons.lifetime[live]
        half = rate*STEP/2
        shape = np.exp(-time[:, None]*rate)*(np.sinh(np.minimum(half, 300))/half)**2  # The mean over the time step
        shape[0] = (2*half - 1 + np.exp(-2*half))/(2*half**2)
        curve = shape @ amplitude
        return dict.fromkeys(("rays", "mirror", "published"), (curve, np.zeros(len(time))))
    seeds = np.random.default_rng(seed).spawn(3)
    table = pore_suppression_table(pores, np.logspace(-2, 2.5, 28), num_phonons//3, rng=seeds[2], **PUBLISHED)
    return {
        "rays": pore_spectrum_acf(phonons, pores, time, num_phonons, rng=seeds[0]),
        "mirror": pore_spectrum_acf(phonons, pores, time, num_phonons, specularity=1.0, rng=seeds[1]),
        "published": multigray_acf(phonons, table, pores.spacing, time)}


def lowest(time, acf, acf_se, width=5):

    """
    Lowest point of the running mean over "width" points, its time, and the mean error there. Noise makes the lowest point
    of a curve too low, by one or two errors if the curve is flat
    """

    mean = np.convolve(acf, np.ones(width)/width, "valid")
    i = np.argmin(mean)
    return mean[i], np.mean(acf_se[i:i + width]), time[i + width//2]


def compare(size, folder, layout, max_time=60e-12, num_phonons=20000, seed=0):

    """The table of one case with the columns COLUMNS, printed as a summary. None if there are no runs"""

    found = molecular_dynamics(folder, f"{size}-{layout}", max_time)
    if found is None:
        return None
    md, a, solid, length = found
    phonons = load_phono3py(SPECTRUM, 300, classical=True, isotopes=False)
    start = np.sum(phonons.heat_capacity*phonons.speed**2)/3
    pores = None
    if layout != "none":
        spacing, pitch = a*np.array(CELLS[size])
        pores = PoreLattice(spacing, pitch, np.sqrt((1 - solid)*spacing*pitch/np.pi), layout)
        print(f"\n{size}, {layout}: pores {1e9*spacing:.1f} nm apart, rows {1e9*pitch:.2f} nm, radius {1e9*pores.radius:.2f} nm, "
              f"porosity {1 - solid:.3f}")
    else:
        print(f"\n{size}, no pores")
    print(f"{1e9*length:.1f} ns of molecular dynamics in {md.num_segments} segments")
    rays = ray_tracing(phonons, pores, md.time, num_phonons, seed)

    curves = {"MD": (md.acf[:, 0], md.acf_se[:, 0]), "MD, current of LAMMPS": (md.acf[:, 1], md.acf_se[:, 1]),
              "rays, default": rays["rays"], "rays, mirror": rays["mirror"], "rays, published": rays["published"]}
    print(f"{'':24}{'lowest point/A(0)':>20}{'at [ps]':>9}{'integral to ' + format(1e12*max_time, '.0f') + ' ps [W/(m K)]':>34}")
    for i, (name, (acf, acf_se)) in enumerate(curves.items()):
        low, error, when = lowest(md.time, acf, acf_se)
        if i < 2:
            kappa = f"{md.kappa[-1, i]:.1f} +- {md.kappa_se[-1, i]:.1f}"
        else:
            kappa = f"{np.sum((acf[1:] + acf[:-1])/2)*STEP:.1f}"
        print(f"{name:24}{low/start:12.3f} +- {error/start:.3f}{1e12*when:9.1f}{kappa:>34}")

    ps = 1e-12
    table = np.column_stack([md.time/ps, md.acf[:, 0]*ps, md.acf_se[:, 0]*ps, md.acf[:, 1]*ps, md.acf_se[:, 1]*ps,
                             md.kappa[:, 0], md.kappa_se[:, 0], md.kappa[:, 1], md.kappa_se[:, 1],
                             *(values*ps for name in ("rays", "mirror", "published") for values in rays[name])])
    np.savetxt(folder/f"{size}-{layout}.csv", table, delimiter=",", header=",".join(COLUMNS), comments="", fmt="%.5g")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("size", choices=CELLS)
    parser.add_argument("--only", choices=LAYOUTS)
    parser.add_argument("--folder", type=Path, default=HERE/"run")
    parser.add_argument("--max-time", type=float, default=60, help="longest correlation time [ps]")
    parser.add_argument("--phonons", type=int, default=20000)
    args = parser.parse_args()
    layouts = [args.only] if args.only else LAYOUTS
    tables = [compare(args.size, args.folder, layout, 1e-12*args.max_time, args.phonons) for layout in layouts]
    if all(table is None for table in tables):
        raise SystemExit(f"no runs of {args.size} in {args.folder}")
