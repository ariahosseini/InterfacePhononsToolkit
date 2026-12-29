"""
Suppression of the conductivity by aligned and staggered cylindrical pores, against the fits of P3 (Fig. 7(b, c))

P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795. The geometry is that of the notebook in
Ex3-Google-Colab-Ray-Tracing: d = 54.3 nm, rows of pores 13.03 nm apart and a radius of 5.43 nm. P3 rounds it to
d = 54 nm, L = 26 nm (two rows) and r = 5.4 nm. Nothing is fitted here: the parameters of the curves are those of P3.

    python SUPPRESSION.py                     # diffuse pores with uniform emission, less than a minute
    python SUPPRESSION.py --emission cosine
    python SUPPRESSION.py --specularity 1
    python SUPPRESSION.py --thermalization 1  # no backscattering

The table has S(Kn) = (1 - porosity) kappa_x/kappa_bulk, its standard error, and the fit of P3.
"""

import argparse

import numpy as np

from util.phonon_spectrum import matthiessen_suppression
from util.pore_ray_tracing import PoreLattice, pore_suppression_table

SPACING, PITCH, RADIUS = 54.3, 13.03, 0.8335*13.03/2  # [nm]
FITS = {"aligned": (0.92, 0.17, 0.19), "staggered": (0.62,)}  # P3 Eqs. 11 and 12: beta_d, beta_b, K_X and beta


def main(phonons=20000, seed=0, points=17, **options):
    """Print the tables. "options" go to pore_suppression_table. Returns {layout: (kn, s, s_se, fit)}, all unit-less"""
    results = {}
    for layout, fit in FITS.items():
        lattice = PoreLattice(SPACING, PITCH, RADIUS, layout)
        solid = 1 - lattice.porosity
        table = pore_suppression_table(lattice, np.logspace(-2, 2, points), phonons, rng=seed, correlation=False,
                                       **options)
        published = solid*matthiessen_suppression(table.kn, *fit)
        results[layout] = table.kn, solid*table.suppression, solid*table.suppression_se, published
        print(f"{layout}, 1 - porosity = {solid:.4f}\n      Kn       S       +-   P3 fit")
        for row in zip(*results[layout]):
            print("{:8.3f}  {:.4f}  {:.4f}  {:.4f}".format(*row))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phonons", type=int, default=20000, help="phonons per Knudsen number")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--specularity", type=float, default=0.0)
    parser.add_argument("--thermalization", type=float, default=0.0)
    parser.add_argument("--emission", default="uniform")
    main(**vars(parser.parse_args()))
