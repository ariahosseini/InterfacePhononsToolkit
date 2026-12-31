"""
Closed-form thermal conductivity of films, wires and spheres, relative to the bulk

Every function returns the suppression S = kappa/kappa_bulk [unit-less] of a gray phonon gas with the mean free path
"mfp". Lengths can have any unit, the same one for all arguments of a call. A crystal is a sum of gray gases, one per
mode, as in P3 section 5: kappa = sum(spectrum.kappa*film_in_plane(spectrum.mean_free_path, thickness)), with a
PhononSpectrum of phonon_spectrum.py in SI units.

Assumptions: the relaxation time approximation, an isotropic crystal, and surfaces that emit diffusely by the cosine law,
unless a specularity is given. Surfaces parallel to the heat flow (film_in_plane, wire_circular, wire_rectangular): exact.
Surfaces that face it send energy back, and phonons that scatter inside also do, because their energy is emitted again
close to where they scattered. film_cross_plane and stack_cross_plane include both. The ray tracing of phonon_ensemble.py
and pore_ray_tracing.py includes only the first: there a phonon that scatters inside is gone.

M is the manuscript "Stochastic model of phonon mean-free-path suppression in confined materials" (S. A. Hosseini and
P. A. Greaney), on which this module is based. P3 is Greaney et al., Nanomaterials 14, 795 (2024),
doi:10.3390/nano14090795. BCM is Hosseini, Greaney, Romano, arXiv:2308.00981.

How the forms for wires follow: a phonon starts at a random point and goes the distance mfp*(1 - exp(-d/mfp)) on average
if the surface is d away (M Eq. 21), and after a diffuse surface its mean velocity along the wire is zero. So
S = 3 <cos^2(theta) (1 - exp(-d/mfp))>, averaged over points and directions, with theta from the axis (M Eqs. 19, 20).
"""

import numpy as np
from scipy.special import expn, ive, kve

MILNE = 0.7104460895987  # Extrapolation length of the Milne problem over the mean free path [unit-less]


def _optical_size(size, mfp) -> np.ndarray:

    """
    size/mfp [unit-less], infinite where mfp is zero
    """

    size, mfp = np.asarray(size, dtype=float), np.asarray(mfp, dtype=float)
    if not (np.all(np.isfinite(size)) and np.all(size > 0)):
        raise ValueError("sizes must be finite and positive")
    if not (np.all(np.isfinite(mfp)) and np.all(mfp >= 0)):
        raise ValueError("mean free paths must be finite and not negative")
    with np.errstate(divide="ignore"):
        return size/mfp


def _fraction(value, name: str) -> np.ndarray:

    """
    "value" as an array, checked to lie between 0 and 1 [unit-less]
    """

    value = np.asarray(value, dtype=float)
    if not np.all((value >= 0) & (value <= 1)):
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def _diffuse_film(x: np.ndarray) -> np.ndarray:

    """
    M Eq. 24, written with exponential integrals, for x = thickness/mfp [unit-less]
    """

    thin = x < 1e-3  # There the terms cancel, so use the expansion. Its relative error is below 1e-6
    y = np.where(thin, 1, x)
    exact = 1 - 3/(8*y) + 3/(2*y)*(expn(3, y) - expn(5, y))
    y = np.where(thin, x, 1)
    return np.where(thin, 3*y/4*(1 - np.euler_gamma - np.log(y)) + y**2/2, exact)


def _diffuse_wire(x: np.ndarray) -> np.ndarray:

    """
    Circular wire for x = radius/mfp [unit-less]

    I0, I1, K0, K1 are modified Bessel functions. Derived here: the average of exp(-d/mfp) without the cos^2 is the escape
    probability P(x) of neutron transport, a sum of products of these functions, and the cos^2 turns it into
    S = 1 - 3 x^3 int_x^inf P(t)/t^4 dt, which can be integrated.
    """

    thick = x > 20  # There the terms cancel, so use the expansion. Its error is below 1e-12
    y = np.where(thick, 1, x)
    i0, i1, k0, k1 = ive(0, y), ive(1, y), kve(0, y), kve(1, y)  # The exponential factors cancel in the products
    exact = 1 + 2*y - 16*y**3/15 + 4*y**2/15*(4*y**2 - 9)*i0*k0 + 2/15*(8*y**4 - 14*y**2 - 3)*i1*k1 \
        + 4*y/15*(2*y**2 - 3)*(i0*k1 - i1*k0)
    z = 1/np.where(thick, x, 1)
    return np.where(thick, 1 - 3*z/8 + 3*z**3/64 + 45*z**5/2048 + 945*z**7/16384, exact)


def _with_specularity(diffuse, x: np.ndarray, specularity) -> np.ndarray:

    """
    Suppression by a surface that reflects like a mirror with the probability "specularity" [unit-less]

    In a film and in a circular wire a phonon that is reflected n times flies n equal chords, as in a body n times as
    thick. The sum over n is S = (1 - p)^2 sum_n n p^(n-1) S_diffuse(n x). It is stopped when the rest is below 1e-8.

    :arg
        diffuse: callable
            Suppression at specularity 0 as a function of x = size/mfp
    """

    p = _fraction(specularity, "specularity")
    x, p = np.broadcast_arrays(x, p)
    if not np.any(p):
        return diffuse(x)
    total = np.zeros(x.shape)
    mirror = p == 1
    q = np.where(mirror, 0, p)
    n = 1
    while True:
        value = diffuse(n*x)
        rest = q**n*(1 + n*(1 - q))  # Weight of all terms after n. Their S lies between "value" and 1
        total += (1 - q)**2*n*q**(n - 1)*value
        if np.all(rest*(1 - value) < 1e-8):
            return np.where(mirror, 1, total + rest*value)
        n += 1


def film_in_plane(mfp, thickness, specularity=0) -> np.ndarray:

    """
    Film, heat flow along the film: the Fuchs-Sondheimer result [unit-less]

    S = 1 - 3 K/8 + 3 K/2 [E3(1/K) - E5(1/K)], K = mfp/thickness (M Eq. 24, BCM Eq. 5). Limits: 1 - 3 K/8 for small K, and
    3/(4 K) (ln K + 0.4228) for large K.

    :arg
        mfp: float or np.ndarray
            Mean free path in the bulk [any length]
        thickness: float or np.ndarray
            Thickness [same unit]
        specularity: float or np.ndarray
            Probability of a mirror reflection at a surface, for example one value per mode [unit-less]
    """

    return _with_specularity(_diffuse_film, _optical_size(thickness, mfp), specularity)


def film_in_plane_acf(time, mfp: float, thickness: float) -> np.ndarray:

    """
    Heat current auto-correlation along a film with diffuse surfaces over its value at time 0 [unit-less], shape of "time"

    Derived here. A phonon with the direction cosine mu to the normal has not met a surface after the time t with the
    probability 1 - u*mu, u = t*mfp/thickness, and one that has met it does not contribute. The integral over "time" is
    film_in_plane. It is never negative: surfaces along the heat flow do not cause anticorrelation.

    :arg
        time: float or np.ndarray
            Correlation time over the mean lifetime [unit-less]
    """

    time = np.asarray(time, dtype=float)
    u = time/_optical_size(thickness, mfp)
    top = 1/np.maximum(u, 1)
    return 1.5*np.exp(-time)*(top - top**3/3 - u*(top**2/2 - top**4/4))


def film_cross_plane(mfp, thickness, transmission=1) -> np.ndarray:

    """
    Film between two reservoirs, heat flow through the film [unit-less]

    kappa is the heat flux times the thickness over the temperature difference of the reservoirs, so it includes the
    resistance of both contacts. With K = mfp/thickness and the transmission T of a contact

        1/S = 1 + (4/3) K (2/T - 1) + c K/(1 + 3 c K),    c = 2*0.71045 - 4/3 = 0.0876

    Without the last term and for T = 1 this is M Eq. 28, which is up to 3.4 % too high. The last term is derived here
    from two exact limits, and nothing is fitted: the slope 1.4209 of 1/S for small K (Milne problem) and
    1/S = 4 K/3 + 4/3 for large K. The error against a numerical solution of the transport equation is then below 0.3 %.
    BCM Eq. 5 is within 1 % of it.

    :arg
        transmission: float or np.ndarray
            Probability that a phonon passes a contact, in either direction. What is reflected, or enters the film, has a
            random direction by the cosine law. 1 for black contacts, and 0 gives S = 0 (M Eq. 29) [unit-less]
    """

    kn = 1/_optical_size(thickness, mfp)
    t = _fraction(transmission, "transmission")
    c = 2*MILNE - 4/3
    return t/(t + kn*(4/3*(2 - t) + t*c/(1 + 3*c*kn)))


def stack_cross_plane(mfp, period, reflection) -> np.ndarray:

    """
    Crystal with parallel planes that reflect phonons, heat flow through the planes [unit-less]

    S = 1/(1 + (4/3) K R/(1 - R)), K = mfp/period, for planes with the reflection probability R, alike for all angles.
    Derived here: a plane has the thermal resistance 4/(C v) R/(1 - R), in series with the crystal. It is an
    approximation: within 5 % of a simulation of phonons that are emitted again where they scatter (K = 0.3 to 3,
    R = 0.2 to 0.9, mirror and diffuse planes). For large K and mirror planes it has the exact limit 3 (1 - R)/(4 K R).

    :arg
        period: float or np.ndarray
            Distance between planes [same unit as mfp]
        reflection: float or np.ndarray
            Probability of reflection at a plane [unit-less]
    """

    kn = 1/_optical_size(period, mfp)
    r = _fraction(reflection, "reflection")
    return (1 - r)/(1 - r + 4/3*kn*r)


def wire_circular(mfp, diameter, specularity=0) -> np.ndarray:

    """
    Circular wire, heat flow along the wire [unit-less]

    With x = diameter/(2 mfp) and the modified Bessel functions I and K of x

        S = 1 + 2 x - 16 x^3/15 + (4 x^2/15) (4 x^2 - 9) I0 K0 + (2/15) (8 x^4 - 14 x^2 - 3) I1 K1
            + (4 x/15) (2 x^2 - 3) (I0 K1 - I1 K0)

    This is the exact value of the triple integral M Eq. 42 and of the single integral BCM Eq. 6 (Dingle). Limits:
    1 - 3 mfp/(4 diameter) for short mean free paths and diameter/mfp (Casimir) for long ones.

    :arg
        specularity: float or np.ndarray
            Probability of a mirror reflection at the surface, for example one value per mode [unit-less]
    """

    return _with_specularity(_diffuse_wire, _optical_size(diameter, mfp)/2, specularity)


def casimir_length(width, height) -> np.ndarray:

    """
    Mean free path in a rectangular wire if phonons scatter only at its diffuse surface [unit of the arguments]

    L = 3/(8 A) int int dA dA'/|r - r'|, which has a closed form. It is 1.115 widths for a square. In a circular wire it
    is the diameter, so wire_circular(mfp, casimir_length(w, h)) approximates wire_rectangular(mfp, w, h). The error is
    below 1.1 % for a square, 2.4 % up to h = 2 w, and 4.3 % up to h = 3 w.
    """

    w, h = np.asarray(width, dtype=float), np.asarray(height, dtype=float)
    pairs = 2*w*h*(w*np.arcsinh(h/w) + h*np.arcsinh(w/h)) + 2/3*(w**3 + h**3 - np.hypot(w, h)**3)
    return 3*pairs/(8*w*h)


def wire_rectangular(mfp, width, height, num: int = 32) -> np.ndarray:

    """
    Rectangular wire with diffuse surfaces, heat flow along the wire [unit-less]

    S = 3 < o_z^2 int_0^inf ds exp(-s) max(1 - a s, 0) max(1 - b s, 0) >, a = |o_x| mfp/width, b = |o_y| mfp/height,
    averaged over the directions o. A phonon that has flown s mean free paths is still inside with the probability
    max(1 - a s, 0) in x, and independently in y. The integral over s is done by hand and the average over directions
    numerically. This equals M Eqs. 30 to 39. For short mean free paths it is 1 - (3/8) mfp (1/width + 1/height).

    :arg
        num: int
            Gauss-Legendre nodes per angle. The default gives a relative error below 1e-6
    """

    x, y = np.broadcast_arrays(_optical_size(width, mfp), _optical_size(height, mfp))
    shape, x, y = x.shape, x.ravel(), y.ravel()
    nodes, weights = np.polynomial.legendre.leggauss(num)
    nodes, weights = (nodes + 1)/2, weights/2
    theta = np.pi/2*nodes**3  # Dense near the axis, where the free paths are long
    weight_theta = 3*np.pi/2*3*nodes**2*weights*np.sin(theta)*np.cos(theta)**2

    result = np.empty(len(x))
    for start in range(0, len(x), 1000):
        part = slice(start, start + 1000)
        with np.errstate(invalid="ignore"):
            corner = np.where(np.isinf(x[part]), np.pi/4, np.arctan2(y[part], x[part]))[:, None, None]
        total = 0
        # The nearest wall changes from x to y at tan(phi) = height/width
        for low, high in ((0, corner), (corner, np.pi/2)):
            phi = low + (high - low)*nodes
            to_x = x[part, None, None]/(np.sin(theta)[:, None]*np.cos(phi))  # Across the whole width, in mfp
            to_y = y[part, None, None]/(np.sin(theta)[:, None]*np.sin(phi))
            end = np.minimum(to_x, to_y)
            j0, j1, j2 = _exponential_moments(end)
            with np.errstate(invalid="ignore"):
                a, b = np.where(np.isinf(end), 1, end/to_x), np.where(np.isinf(end), 1, end/to_y)
            inner = j0 - (a + b)*j1 + a*b*j2
            total = total + np.sum(weight_theta[:, None]*weights*2/np.pi*(high - low)*inner, axis=(1, 2))
        result[part] = total
    return result.reshape(shape)


def _exponential_moments(m: np.ndarray):

    """
    m int_0^1 v^k exp(-m v) dv for k = 0, 1, 2 [unit-less]
    """

    small = m < 0.5
    y = np.where(small, 1, m)
    decay = np.exp(-y)
    j0 = 1 - decay
    j1 = j0/y - decay
    j2 = 2*j1/y - decay
    exact = j0, j1, j2
    y = np.where(small, m, 0)
    series = [0, 0, 0]
    term = y  # m (-m)^n/n!
    for n in range(12):
        series = [value + term/(n + k + 1) for k, value in enumerate(series)]
        term = -term*y/(n + 1)
    return [np.where(small, first, second) for first, second in zip(series, exact)]


def sphere(mfp, diameter) -> np.ndarray:

    """
    Sphere whose surface absorbs phonons and emits uncorrelated ones, for example a grain in a polycrystal [unit-less]

    S = 1 - (3/(2 y)) [1 - (2/y^2) (1 - (1 + y) exp(-y))], y = diameter/mfp. Derived here from the distribution of the
    chords; it is the value of the double integral M Eq. 47. Limits: 1 - 3 mfp/(2 diameter), and 3 diameter/(8 mfp).
    It counts free flights only and leaves out all energy that is sent back. A sphere with a closed surface conducts
    nothing from one side to the other, as in M Eq. 29.
    """

    y = _optical_size(diameter, mfp)
    small = y < 0.5
    z = np.where(small, 1, y)
    exact = 1 - 3/(2*z)*(1 - 2/z**2*(1 - (1 + np.where(np.isinf(z), 0, z))*np.exp(-z)))
    z = np.where(small, y, 0)
    series, factorial = 0, 6
    for k in range(4, 16):
        factorial *= k
        series = series + 3*(-1)**k*(k - 1)*z**(k - 3)/factorial
    return np.where(small, series, exact)
