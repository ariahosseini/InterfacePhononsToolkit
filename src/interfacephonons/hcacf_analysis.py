"""
Descriptors of a heat current auto-correlation function (HCACF): the anticorrelation dip, the scattering strength C and
the power law that links them to the conductivity

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
"""

import numpy as np
from scipy.optimize import least_squares


def find_dip(time, acf, acf_se, num_se: float = 4.0):

    """
    Time and depth of the minimum of the HCACF, the descriptors of P2 section 3.2.3

    P2 does not say what counts as a "detectable" anticorrelation. Here the minimum has to lie num_se standard errors
    below zero. The onset found in a parameter sweep therefore moves to weaker scattering with more phonons.

    :arg
        time: np.ndarray
            Correlation time [time], shape (n,)
        acf: np.ndarray
            HCACF, any unit, shape (n,)
        acf_se: np.ndarray
            Standard error of the HCACF, same unit as "acf", shape (n,)
        num_se: float
            Number of standard errors [unit-less]
    :returns
        time_dip: float
            Time of the minimum [time], or NaN if there is no detectable dip
        acf_dip: float
            HCACF at the minimum, negative, same unit as "acf", or NaN
    """

    index = np.argmin(acf)
    if acf[index] < -num_se*acf_se[index]:
        return float(time[index]), float(acf[index])
    return np.nan, np.nan


def scattering_strength(kappa_ratio, kn, kappa_ratio_se=0.0):

    """
    Scattering strength constant C of P2 Eq. 1, 1/kappa = (1 + C lambda/d)/kappa_bulk, for a gray phonon population

    :arg
        kappa_ratio: float or np.ndarray
            kappa/kappa_bulk [unit-less]
        kn: float or np.ndarray
            Knudsen number lambda/d, with d the distance between the rows of pores [unit-less]
        kappa_ratio_se: float or np.ndarray
            Standard error of kappa_ratio [unit-less]
    :returns
        C, C_se: scattering strength and its standard error [unit-less]
    """

    return (1/kappa_ratio - 1)/kn, kappa_ratio_se/kappa_ratio**2/kn


def fit_dip_power_law(tau_dip, a_dip, reduction):

    """
    Least-squares fit of P2 Eq. 15: reduction = a + b tau_dip^gamma a_dip^eta

    The four parameters are strongly correlated. If the data prefer a logarithm, both exponents run towards 0 while a and
    b grow without bound, and the values are then meaningless although the residual is small: look at "errors" and at a.

    :arg
        tau_dip: np.ndarray
            Kn times dip time over mean lifetime [unit-less]
        a_dip: np.ndarray
            Magnitude of the dip over the bulk HCACF at time 0, positive [unit-less]
        reduction: np.ndarray
            1 - kappa/kappa_bulk [unit-less]
    :returns
        parameters: np.ndarray
            a, b, gamma, eta [unit-less], shape (4,)
        errors: np.ndarray
            Standard errors from the scatter about the fit [unit-less], shape (4,)
        rms: float
            Root mean square residual [unit-less]
    """

    tau_dip, a_dip, reduction = (np.asarray(values, dtype=float) for values in (tau_dip, a_dip, reduction))

    def basis(exponents):
        return tau_dip**exponents[0]*a_dip**exponents[1]

    def residual(p):
        return p[0] + p[1]*basis(p[2:]) - reduction

    # a and b are linear, so a scan over the exponents gives a starting point that needs no guess
    best = None
    for gamma in np.linspace(0.1, 2, 20):
        for eta in np.linspace(0.05, 1, 20):
            design = np.column_stack([np.ones_like(tau_dip), basis((gamma, eta))])
            linear = np.linalg.lstsq(design, reduction, rcond=None)[0]
            cost = np.sum((design @ linear - reduction)**2)
            if best is None or cost < best[0]:
                best = cost, [*linear, gamma, eta]
    fit = least_squares(residual, best[1], x_scale=np.maximum(np.abs(best[1]), 1e-3))

    variance = np.sum(fit.fun**2)/(len(reduction) - 4)
    errors = np.sqrt(np.diag(np.linalg.pinv(fit.jac.T @ fit.jac))*variance)
    return fit.x, errors, float(np.sqrt(np.mean(fit.fun**2)))
