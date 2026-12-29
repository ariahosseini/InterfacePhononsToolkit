"""
A set of methods to characterize the interfacial thermal conductivity using mismatch models

References
    Song & Chen: Q. Song and G. Chen, Evaluation of diffuse mismatch model for phonon scattering at disordered
        interfaces, arXiv:2106.04745
    Monachon et al.: C. Monachon, L. Weber and C. Dames, Thermal boundary conductance: a materials science
        perspective, Annu. Rev. Mater. Res. 46 (2016), author version
    Kakodkar & Feser: R. R. Kakodkar and J. P. Feser, Probing the validity of the diffuse mismatch model for phonons
        using atomistic simulations, arXiv:1607.08572
"""

import warnings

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

    A small box holds few modes, and the density of states then has gaps and peaks that the crystal does not have. The
    function warns if the lowest vibration of a box is more than 2 eps_o above zero, where a crystal has acoustic modes.
    full_band_diffuse_mismatch does not have this problem, nor that of a single speed of sound. Prefer it.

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

    for side, vib_prop, width in zip(('first', 'second'), (vib_prop_i, vib_prop_j), eps_o):
        if vib_prop[1][0, 3] > 2 * width:  # The first three modes are the rigid translations
            warnings.warn(f"the box of the {side} material is too small for eps_o = {width:.3g} rad/s: it has no "
                          f"vibration below {vib_prop[1][0, 3]:.3g} rad/s. The transmission is not reliable; use "
                          "full_band_diffuse_mismatch", stacklevel=2)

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


def _forward_flux(frequency, velocity, volume, normal, omg, eps_o):

    """
    Modes that arrive at the interface, per area, time and angular frequency [1/(m^2 s) per rad/s], at omg [rad/s]
    """

    frequency, velocity = np.asarray(frequency, dtype=float), np.asarray(velocity, dtype=float)
    if velocity.shape != frequency.shape + (3,):
        raise ValueError(f"velocities of shape {velocity.shape} do not fit frequencies of shape {frequency.shape}")
    normal = np.asarray(normal, dtype=float)
    speed = (velocity @ (normal / np.linalg.norm(normal))).ravel()
    forward = speed > 0
    frequency_forward, speed = frequency.ravel()[forward], speed[forward]
    total = [np.sum(speed * np.exp(-((center - frequency_forward) / eps_o) ** 2)) for center in omg]

    return np.array(total) / (np.sqrt(np.pi) * eps_o * len(frequency) * volume)


def full_band_diffuse_mismatch(frequency: list, velocity: list, volume: list, normal: list = None,
                               eps_o: float = 3e12, frq_sampling: int = 200) -> dict:

    """
    Diffuse Mismatch Model (DMM) with the frequency and the group velocity of every phonon mode

    Song & Chen Eq. 4, the same as Kakodkar & Feser Eqs. 2 and 3:

        t_ij(omega) = I_j / (I_i + I_j),  I(omega) = 1/(N V) sum over modes with v_n > 0 of v_n delta(omega - omega_mode)

    N is the number of wave vectors, V the volume of the unit cell and v_n the velocity along the interface normal. The
    delta function is broadened to a Gaussian, as in vibrational_density_state. The two directions obey detailed
    balance, I_i t_ij = I_j t_ji. For small frequencies t_ij tends to the ratio of the sums of 1/v^2 over the acoustic
    branches, averaged over the directions.

    The model knows only the two bulk crystals and elastic scattering, not the structure of the interface.

    :arg
        frequency: list[np.ndarray, np.ndarray]
            Angular frequencies of the modes of each material [rad/s], shape (wave vectors, branches). The wave vectors
            have to fill the whole Brillouin zone evenly, without use of symmetry. dynam.brillouin_zone_modes gives
            them, and so does any lattice dynamics code
        velocity: list[np.ndarray, np.ndarray]
            Group velocities [m/s], shape (wave vectors, branches, 3)
        volume: list[float, float]
            Volume of the unit cell of each material [m^3]
        normal: list
            Interface normal, from i to j, in the coordinates of both materials. Default: [0, 0, 1]
        eps_o: float
            Width of the Gaussian [rad/s]. It has to be larger than the steps in frequency from one wave vector to the
            next, and the result means little within eps_o of zero
        frq_sampling: int
            Number of frequencies, from 0 to the lower one of the two top frequencies. Above it nothing is transmitted
    :returns
        output: dict
        output['omg']                : Angular frequency [rad/s], shape (frq_sampling,)
        output['transmission_coeff'] : Transmission coefficient from i to j [unit-less]
        output['flux_i'], output['flux_j'] : I of the two materials [1/(m^2 s) per rad/s]. A mode carries hbar*omega
                                       times its occupancy. The integral of hbar*omega (df/dT) I_i t_ij over omega, f
                                       the Bose-Einstein occupancy, is the Landauer conductance [W/(m^2 K)] for the
                                       temperatures of the emitted phonons
    """

    normal = [0, 0, 1] if normal is None else normal
    omg = np.linspace(0, min(np.max(frequency[0]), np.max(frequency[1])), int(frq_sampling))
    flux_i, flux_j = (_forward_flux(frequency[side], velocity[side], volume[side], normal, omg, eps_o)
                      for side in (0, 1))
    transmission = np.divide(flux_j, flux_i + flux_j, out=np.zeros_like(omg), where=flux_i + flux_j > 0)

    return {'omg': omg, 'transmission_coeff': transmission, 'flux_i': flux_i, 'flux_j': flux_j}
