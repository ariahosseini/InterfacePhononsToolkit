"""
How much the conductivity and the dip of the HCACF change when phonons are emitted again where they scatter in the crystal

In P2 and P3 the path of a phonon ends there, see util/endless_paths.py. The palisade models of P2 are compared for
several alpha and Kn, and the resolved pores for the geometry of P3 Fig. 7, with diffuse pores and uniform emission.

    python COMPARE.py                  # a few minutes on 4 cores
    python COMPARE.py --phonons 1000   # quick look

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
Units: the group velocity and the mean lifetime are 1. Conductivities are over that of the bulk, per volume of solid.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from util.endless_paths import default_window
from util.hcacf_analysis import find_dip
from util.phonon_ensemble import simulate_ensemble
from util.pore_ray_tracing import LAYOUTS, PoreLattice, simulate_pores

SPACING, PITCH, RADIUS = 54.3, 13.03, 5.43  # [nm], P3 Fig. 7
PALISADES = [(mode, alpha, kn) for mode in ("SpecCyli", "DiffCyli") for alpha in (0.5, 0.85, 1.0)
             for kn in (0.1, 0.3, 1.0, 2.5, 10.0)]
PORES = [(layout, None, kn) for layout in LAYOUTS for kn in np.logspace(-1.5, 2, 8)]


def simulate(job):

    """
    One model, "job" is (kind, alpha, kn, re_emission, phonons, seed). "kind" is a palisade model or a layout of pores

    :returns
        kappa, kappa_se: across the pores over the bulk [unit-less]
        dip, dip_se, time: depth of the dip over the HCACF of the bulk at time 0 [unit-less], and its place over the mean
            lifetime. NaN without a dip
    """

    kind, alpha, kn, re_emission, phonons, seed = job
    options = dict(emission="uniform", rng=np.random.default_rng(seed), re_emission=re_emission)
    step, lags = 0.02*min(1, 1/kn), 300

    def run(num, correlation):
        if alpha is None:
            lattice = PoreLattice(1/kn, PITCH/SPACING/kn, RADIUS/SPACING/kn, kind)  # In mean free paths
            result = simulate_pores(lattice, 1.0, 1.0, num, time=np.arange(lags)*step if correlation else [], **options)
            return result, result.acf[:, 0], result.acf_se[:, 0]
        # Without the HCACF the time bins can be coarse, because the conductivity has no time-step error
        result = simulate_ensemble(kind, 1.0, 1.0, 1/kn, alpha, num, time_step=step if correlation else 0.5,
                                   max_lag=lags*step if correlation else 1.0, chunk=1000, max_time=20.0, **options)
        return result, result.acf, result.acf_se

    # Few phonons fly far between the pores, and they matter at large Kn. Paths that end are short, so take more of them.
    # Endless paths last long at small Kn, and an average over time replaces the one over phonons
    many = max(int(phonons*min(1, 200/default_window(kn))), 100) if re_emission else 10*phonons
    result, *_ = run(many, False)
    _, acf, acf_se = run(min(many, phonons), True)
    time, dip = find_dip(np.arange(lags)*step, 3*acf[:lags], 3*acf_se[:lags])
    return 3*result.kappa_cv[0], 3*result.kappa_cv_se[0], dip, 3*acf_se[np.argmin(acf)], time


def main(phonons=10000, seed=0, palisades=PALISADES, pores=PORES):
    """Print the table and return its rows, as {(kind, alpha, kn): array with one line per model, see simulate}"""
    cases = [*palisades, *pores]
    seeds = np.random.SeedSequence(seed).spawn(2*len(cases))
    jobs = [(*case, again, phonons, seeds[2*i + again]) for i, case in enumerate(cases) for again in (False, True)]
    with ProcessPoolExecutor() as pool:
        values = list(pool.map(simulate, jobs))
    rows = {case: np.array(values[2*i:2*i + 2]) for i, case in enumerate(cases)}

    print("                         kappa_x / bulk                                    dip of the HCACF / bulk at time 0, and its time\n"
          "model      alpha     Kn  path ends        emitted again    change          path ends          emitted again      +-")
    for (kind, alpha, kn), (ends, again) in rows.items():
        ratio = again[0]/ends[0]
        error = ratio*np.hypot(ends[1]/ends[0], again[1]/again[0]) if again[0] > 3*again[1] else again[1]/ends[0]
        print(f"{kind:10} {'' if alpha is None else alpha:5} {kn:6.2f}  {ends[0]:.4f} +- {ends[1]:.4f}  "
              f"{again[0]:.4f} +- {again[1]:.4f}  {100*(ratio - 1):+5.1f} +- {100*error:4.1f} %  "
              f"{ends[2]:+.4f} at {ends[4]:.2f}    {again[2]:+.4f} at {again[4]:.2f}    {again[3]:.4f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phonons", type=int, default=10000, help="for each point")
    parser.add_argument("--seed", type=int, default=0)
    main(**vars(parser.parse_args()))
