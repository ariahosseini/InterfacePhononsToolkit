"""
Analytic limits of the mean-field scattering models, to test the Monte Carlo ray tracing against

Derived here for the models of P2 section 3.2.2, not taken from the paper. P2 is Hosseini et al., Materials Today
Physics 27, 100719 (2022), arXiv:2110.11566v2.

Every function returns values relative to the bulk and takes the Knudsen number kn = v_g*tau_mean/d [unit-less] and
alpha, the reflection probability of a wall or the pore diameter over the pore spacing of a palisade [unit-less].

Method: a phonon annihilates at a constant rate, so its expected future displacement F depends only on its present state,
and half the mean squared displacement is the time integral of <v F>. The conductivity over kappa_bulk is three times
that, averaged over an isotropic birth, in units where v_g = tau_mean = 1.
"""

import numpy as np

from .ray_tracing import check_emission


def _quadrature(num: int = 400):

    """
    Gauss-Legendre nodes and weights on (0, 1) [unit-less]
    """

    nodes, weights = np.polynomial.legendre.leggauss(num)
    return (nodes + 1)/2, weights/2


def specular_wall_acf(time, kn: float, alpha: float) -> np.ndarray:

    """
    Exact x auto-correlation of the specular wall model over its bulk value at time 0 [unit-less], shape of "time"

    A phonon with direction cosine mu meets floor(u) walls, or one more with probability u - floor(u), in the time
    u*d/(mu*v_g), and each wall multiplies its mean velocity by 1 - 2 alpha.

    :arg
        time: array_like
            Correlation time over the mean lifetime [unit-less]
    """

    mu, weights = _quadrature(2000)
    time = np.atleast_1d(np.asarray(time, dtype=float))
    crossings = time[:, None]*kn*mu
    walls = np.floor(crossings)
    part = crossings - walls
    factor = 1 - 2*alpha
    return 3*np.exp(-time)*np.sum(weights*mu**2*factor**walls*(1 - part + part*factor), axis=1)


def wall_conductivity(kn: float, alpha: float, reflection: str) -> np.ndarray:

    """
    Exact conductivity of the wall models over kappa_bulk along x, y, z [unit-less], shape (3,)

    :arg
        reflection: str
            "specular", or the emission law of a diffuse wall, "uniform" or "cosine"
    """

    mu, weights = _quadrature()
    flight = 1/(kn*mu)  # Time between walls over tau_mean
    decay = np.exp(-flight)
    chain = 1 - (1 - alpha)*decay

    if reflection == "specular":
        emitted = None
    else:
        check_emission(reflection)
        emitted = weights*(2*mu if reflection == "cosine" else 1)  # Distribution of mu after a reflection

    def solve(velocity, returns):
        """
        "velocity" along the axis of interest, and "returns": factor on the velocity after a specular reflection
        (-1 for x, 1 for y), or for a diffuse one the sign of the mean velocity after it (-1 for x, 0 for y)
        """
        gain = velocity*(1 - decay)
        if emitted is None:
            future = gain/(1 - (1 - alpha + alpha*returns)*decay)  # F for a phonon that leaves a wall
            reflected = returns*future
        else:
            # future = (gain + alpha*decay*reflected)/chain with reflected = returns*<future> over the emission law
            mean = np.sum(emitted*gain/chain)/(1 - returns*np.sum(emitted*alpha*decay/chain))
            reflected = returns*mean
            future = (gain + alpha*decay*reflected)/chain
        arrive = (1 - alpha)*future + alpha*reflected - velocity

        # Half the squared displacement: of a phonon that leaves a wall, then of one that is born between two
        flight_part = velocity*(velocity*(1 - decay) + flight*decay*arrive)
        if emitted is None:
            wall = flight_part/(1 - decay)
            scattered = wall
        else:
            scattered = np.sum(emitted*flight_part/chain)/(1 - np.sum(emitted*alpha*decay/chain))
            wall = (flight_part + alpha*decay*scattered)/chain
        survive = (1 - decay)/flight
        born = velocity*(velocity*(1 - survive) + (1 - decay*(1 + flight))/flight*arrive) \
            + survive*((1 - alpha)*wall + alpha*scattered)
        return 3*np.sum(weights*born)

    along_y = solve(np.sqrt((1 - mu**2)/2), 1 if emitted is None else 0)
    return np.array([solve(mu, -1), along_y, along_y])


def dilute_palisade_conductivity(alpha_kn: float, reflection: str) -> np.ndarray:

    """
    Conductivity of the palisade models over kappa_bulk along x, y, z [unit-less], shape (3,), for alpha -> 0 at a fixed
    product alpha*kn

    Phonons then cross many rows between collisions and no pore shadows another, so collisions are a Poisson process: a
    phonon with speed fraction s in the x-z plane hits cylinders at the rate alpha*s*v_g/d, with cos(beta)/2 as the
    density of the angle of incidence (P2 SI D).

    :arg
        alpha_kn: float
            alpha*v_g*tau_mean/d [unit-less]
        reflection: str
            "specular", or the emission law of a diffuse cylinder, "uniform" or "cosine"
    """

    y, weights = _quadrature()  # Direction cosine along the pores
    s = np.sqrt(1 - y**2)
    leave = 1 + alpha_kn*s

    if reflection == "specular":
        # Mean cosine of the deflection pi - 2 beta: -<cos(2 beta)> = -1/3
        in_plane = 3*np.sum(weights*s**2/2/(1 + 4/3*alpha_kn*s))
        return np.array([in_plane, 1, in_plane])

    check_emission(reflection)
    # Directions after a collision: cosine c to the normal, angle phi about it measured from the pore axis
    c, weights_c = _quadrature(200)
    phi = (np.arange(200) + 0.5)*np.pi/200
    c, phi = np.meshgrid(c, phi, indexing="ij")
    emitted = np.repeat(weights_c[:, None], 200, axis=1)/200
    if reflection == "cosine":
        emitted = emitted*2*c
    y_out = np.sqrt(1 - c**2)*np.cos(phi)
    s_out = np.sqrt(1 - y_out**2)
    leave_out = 1 + alpha_kn*s_out

    # Mean of F after a collision, against the direction of incidence. pi/4 is <cos(beta)>
    overlap = np.pi/4*np.sum(emitted*c/leave_out)
    back = overlap/(1 + alpha_kn*overlap)

    def solve(squared, squared_out):
        """Half the squared displacement from <v F> in the present state and after a collision"""
        scattered = np.sum(emitted*squared_out/leave_out)/(1 - np.sum(emitted*alpha_kn*s_out/leave_out))
        return 3*np.sum(weights*(squared + alpha_kn*s*scattered)/leave)

    in_plane = solve(s**2/2*(1 - alpha_kn*back)/leave, s_out**2/2*(1 - alpha_kn*back)/leave_out)
    along_y = solve(y**2/leave, y_out**2/leave_out)
    return np.array([in_plane, along_y, in_plane])
