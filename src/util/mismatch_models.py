"""
A set of methods to characterize the interfacial thermal conductivity using mismatch models

References
    Song & Chen: Q. Song and G. Chen, Evaluation of diffuse mismatch model for phonon scattering at disordered
        interfaces, arXiv:2106.04745
    Monachon et al.: C. Monachon, L. Weber and C. Dames, Thermal boundary conductance: a materials science
        perspective, Annu. Rev. Mater. Res. 46 (2016), author version
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator as interpolator

from .dynam import vibrational_density_state as vib_dos


def acoustic_mismatch(speed_of_sound: np.ndarray, mass_density: np.ndarray, n_mu: int = 2e4) -> dict:

    """
    Acoustic Mismatch Model (AMM).

    This function assumed single Debye phonon band approximation and an effective bulk stiffness: one speed of sound
    per material and no conversion between polarizations. The angle-dependent coefficient is Song & Chen Eq. A48.

    The angular averages run over the whole incident hemisphere and are weighted by the incident heat flux, which goes
    as mu = cos(theta) (Monachon et al. Eqs. 1 and 3). With mu as the variable the normalized weight is 2 mu:

        average(f) = integral from 0 to 1 of 2 mu f(mu) d(mu)

    Beyond the critical angle nothing is transmitted. With this weight the averages in the two directions obey
    detailed balance: average(t_ij) / v_i^2 = average(t_ji) / v_j^2.

    :arg
        speed_of_sound: np.ndarray
            Materials speed of sound [m/s], size: (2,)
        mass_density: np.ndarray
            Materials mass density [kg/m^3], size: (2,)
        n_mu: int
            Angular space mesh size
    :returns
        output: dict
        output['mu_critical']           : Cosine of the critical angle [unit-less], float number
        output['transmission_coeff']    : Angle-dependent transmission coefficient from i to j [unit-less],
                                          on n_mu evenly spaced values of mu from mu_critical to 1
        output['angle_independent_transmission_coeff']  : Flux-weighted average of the transmission coefficient
                                                          from i to j [unit-less]
        output['suppression']           : Flux-weighted average of the transmission coefficient relative to its value
                                          at normal incidence [unit-less]
    """

    z_i, z_j = mass_density * speed_of_sound  # Acoustic impedance
    ratio = speed_of_sound[1] / speed_of_sound[0]

    # Critical angle; no critical angle (zero) when the transmission is not from the soft to the stiff material
    mu_critical = np.sqrt(1 - 1 / ratio**2) if ratio > 1 else 0.0

    mu_i = np.linspace(mu_critical, 1, int(n_mu))  # Sampling the incoming angle

    # Sampling the outgoing angle, Snell's law. The clip removes a round-off below zero at the critical angle
    mu_j = np.sqrt(np.clip((1 - ratio**2) + ratio**2 * mu_i**2, 0, None))

    trans_normal = 4 * z_i * z_j / (z_i + z_j) ** 2  # Transmission coefficient at normal incidence
    denominator = (z_i * mu_i + z_j * mu_j) ** 2
    # Angle-dependent transmission coefficient. The denominator is zero only at grazing incidence between materials
    # with the same speed; the coefficient does not depend on the angle there, so the limit is the normal value
    trans_ij = np.divide(4 * z_i * z_j * mu_i * mu_j, denominator,
                         out=np.full_like(mu_i, trans_normal), where=denominator != 0)

    trans = trapezoid(y=2 * mu_i * trans_ij, x=mu_i)  # Angle-independent transmission coefficient
    suppression = trans / trans_normal  # Angle-averaged suppression function

    output = {'mu_critical': mu_critical, 'transmission_coeff': trans_ij,
              'angle_independent_transmission_coeff': trans, 'suppression': suppression}

    return output


def diffuse_mismatch(path_to_mass_weighted_hessian: list, speed_of_sound: np.ndarray,
                     eps_o: list, num_qpoints: list, frq_sampling: int, volume: list) -> list:

    """
    Diffuse Mismatch Model (DMM), from the densities of states of the two materials

    Song & Chen Eq. 4 for isotropic materials, with one speed of sound per material in place of the group velocity
    of each mode:

        t_ij = v_j D_j / (v_i D_i + v_j D_j)

    D is the density of states per unit volume. The two directions obey detailed balance at each frequency,
    v_i D_i t_ij = v_j D_j t_ji, and t_ij + t_ji = 1.

    Close to zero frequency (within about eps_o) the density of states is only the broadened rigid translations of the
    simulation box, 3 modes whatever its size, so the result there depends on the box and is not physical.

    :arg
        path_to_mass_weighted_hessian: list['str', 'str']
            Point to mass weighted hessian files
        speed_of_sound: np.ndarray
            Materials speed of sound [m/s], size: (2,)
        eps_o: list[float, float]
            DoS Gaussian width to approximate the delta function [rad/s]
        num_qpoints: list[int, int]
            Frequency grid size of each density of states
        frq_sampling: int
            Frequency sampling size
        volume: list[float, float]
            Volume of the simulation box behind each hessian, in the same unit for both, e.g. [m^3]
    :returns
    output: list of (omg, trs_ij) pairs
        omg: float
            Phonon angular frequency [rad/s]
        trs_ij: float
            Transmission coefficient from i to j [unit-less], zero where neither material has states
    """

    vib_prop_i = vib_dos(path_to_mass_weighted_hessian=path_to_mass_weighted_hessian[0],
                                                        eps_o=eps_o[0], nq=num_qpoints[0])
    vib_prop_j = vib_dos(path_to_mass_weighted_hessian=path_to_mass_weighted_hessian[1],
                                                        eps_o=eps_o[1], nq=num_qpoints[1])

    omg_cut = np.min([np.max(vib_prop_i[-1]), np.max(vib_prop_j[-1])])
    omg = np.linspace(0, omg_cut, int(frq_sampling))

    frq_i = interpolator(vib_prop_i[-1][0], vib_prop_i[2][0], extrapolate=None)
    frq_j = interpolator(vib_prop_j[-1][0], vib_prop_j[2][0], extrapolate=None)

    dos_i = frq_i(omg) / volume[0]  # Density of state per unit volume in material i
    dos_j = frq_j(omg) / volume[1]  # Density of state per unit volume in material j

    trs_ij = np.divide(speed_of_sound[1] * dos_j, speed_of_sound[0] * dos_i + speed_of_sound[1] * dos_j,
                    out=np.zeros_like(speed_of_sound[1] * dos_j),
                    where=speed_of_sound[0] * dos_i + speed_of_sound[1] * dos_j != 0)  # Transmission coefficient
    output = list(zip(omg, trs_ij))

    return output
