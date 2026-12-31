"""
Phonons at a rough surface: mirror reflection for long waves, diffuse scattering for short ones

A wave with the wave number k = 2 pi/wavelength that meets a surface with the rms roughness eta at the angle theta from its
normal is reflected like by a mirror with the probability

    p = exp(-4 k^2 eta^2 cos^2(theta))

This is known as Ziman's formula. Ziman's book (Electrons and Phonons, 1960, Eqs. 6.9.14 and 11.3.8) prints it without the
angle and with an extra factor pi in the exponent. The form above is that of Soffer, J. Appl. Phys. 38, 1710 (1967), and of
Maznev, Phys. Rev. B 91, 134306 (2015), arXiv:1411.1721, Eq. 1, who explains the difference in note 21.

The rest, 1 - p, is scattered diffusely. Its directions cannot follow the cosine law, because the surface takes more phonons
out of the steep directions than out of the grazing ones. In equilibrium it has to return as many in each direction as it
takes (detailed balance), so the diffuse part leaves at the angle theta' with a density in proportion to

    (1 - p(theta')) cos(theta')

In a film this is the boundary condition of Fuchs with a p that depends on the angle. For a very rough surface it is the
cosine law. With the cosine law instead, an isotropic phonon gas would not stay isotropic.

Limits. The formula needs a roughness that varies slowly along the surface, over lengths much longer than the wavelength
(Kirchhoff approximation). For shorter ones it gives too much diffuse scattering (Maznev). It does not turn longitudinal
into transverse waves, or the other way round. A phonon keeps its mode at the surface.

Units: only the product k_eta = k*eta [unit-less] matters, 2 pi times the roughness over the wavelength.
"""

import numpy as np


def ziman_specularity(k_eta, cosine) -> np.ndarray:

    """
    Probability of a mirror reflection, p = exp(-4 k_eta^2 cosine^2) [unit-less]

    :arg
        k_eta: float or np.ndarray
            Wave number times rms roughness [unit-less]. np.inf gives p = 0
        cosine: float or np.ndarray
            Cosine of the angle between the path and the surface normal, of any sign [unit-less]
    """

    k_eta, cosine = np.asarray(k_eta, dtype=float), np.asarray(cosine, dtype=float)
    return np.where(np.isinf(k_eta), 0.0, np.exp(-4*np.square(np.where(np.isinf(k_eta), 0, k_eta)*cosine)))


def mean_specularity(k_eta) -> np.ndarray:

    """
    Share of an isotropic phonon gas that a surface reflects like a mirror [unit-less]

    The average of ziman_specularity over the cosine law of the phonons that arrive: (1 - exp(-a))/a with a = 4 k_eta^2. For
    large k_eta it falls only as 1/(4 k_eta^2), because of the phonons at grazing angles.
    """

    a = 4*np.square(np.asarray(k_eta, dtype=float))
    with np.errstate(invalid="ignore"):
        return np.where(a == 0, 1.0, -np.expm1(-a)/np.where(a == 0, 1, a))


def check_k_eta(k_eta, specularity: float = 0.0, emission: str = "cosine") -> None:

    """
    Raise ValueError if k_eta is negative, or is given together with options that contradict it
    """

    if k_eta is None:
        return
    if not np.all(np.asarray(k_eta, dtype=float) >= 0):
        raise ValueError("the roughness must not be negative")
    if specularity != 0:
        raise ValueError("give either a specularity or a roughness, which fixes the specularity of each phonon")
    if emission != "cosine":
        raise ValueError("a rough surface has its own emission law, which needs emission='cosine'")


def _emission_cosine(k_eta: np.ndarray, rng) -> np.ndarray:

    """
    Cosines of the angle to the normal for phonons that leave diffusely [unit-less], shape of k_eta

    u = cosine^2 has the density 1 - exp(-a u) between 0 and 1, a = 4 k_eta^2. It lies between 0.63 and 1 times
    min(a u, 1), so draws from the latter are accepted with at least that probability.
    """

    a = 4*np.square(np.maximum(k_eta, 1e-9))  # The limit for k_eta -> 0 is reached long before
    u = np.empty(len(a))
    todo = np.arange(len(a))
    while todo.size:
        b = a[todo]
        knee = np.minimum(1/b, 1)  # min(b u, 1) rises up to here and is constant from here to 1
        rises = rng.random(len(b))*(1 - knee/2) < knee/2
        r = rng.random(len(b))
        new = np.where(rises, knee*np.sqrt(r), knee + (1 - knee)*r)
        with np.errstate(invalid="ignore"):
            ratio = np.where(new < knee, -np.expm1(-b*new)/np.where(new > 0, b*new, 1), -np.expm1(-b*new))
        accepted = rng.random(len(b)) < ratio
        u[todo[accepted]] = new[accepted]
        todo = todo[~accepted]
    return np.sqrt(u)


def reflect_rough(direction: np.ndarray, normal: np.ndarray, k_eta, rng) -> np.ndarray:

    """
    Directions after a collision with a rough surface

    :arg
        direction, normal: np.ndarray
            Unit vectors along the velocity, and along the surface normal on the side of the phonons [unit-less], shape
            (n, 3)
        k_eta: float or np.ndarray
            Wave number times rms roughness [unit-less], for all phonons or for each, shape (n,)
    """

    k_eta = np.broadcast_to(np.asarray(k_eta, dtype=float), len(direction))
    cosine = np.sum(direction*normal, axis=1)
    new = direction - 2*cosine[:, None]*normal
    diffuse = np.flatnonzero(rng.random(len(new)) >= ziman_specularity(k_eta, cosine))
    if not diffuse.size:
        return new

    normal, cosine = normal[diffuse], _emission_cosine(k_eta[diffuse], rng)
    # Two unit vectors along the surface, the first one normal to the axis that is farthest from the surface normal
    axis = np.eye(3)[np.argmin(np.abs(normal), axis=1)]
    first = np.cross(normal, axis)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(normal, first)
    phi = rng.uniform(-np.pi, np.pi, len(diffuse))
    sine = np.sqrt(1 - cosine**2)
    new[diffuse] = cosine[:, None]*normal + (sine*np.cos(phi))[:, None]*first + (sine*np.sin(phi))[:, None]*second
    return new


def rough_film_conductivity(kn: float, k_eta: float) -> float:

    """
    Conductivity along a film between two rough surfaces over that of the bulk [unit-less], exact

    The formula of Fuchs with a specularity that depends on the angle. With mu the direction cosine to the normal of the
    film and E = exp(-1/(kn mu)):

        S = 1 - (3/2) kn int_0^1 dmu (mu - mu^3) (1 - p(mu)) (1 - E)/(1 - p(mu) E)

    It is independent of energy that is emitted again, because nothing varies along the film.

    :arg
        kn: float
            Mean free path over the thickness of the film [unit-less]
        k_eta: float
            Wave number times rms roughness [unit-less]
    """

    nodes, weights = np.polynomial.legendre.leggauss(400)
    t, weights = (nodes + 1)/2, weights/2
    mu, weights = t**3, weights*3*t**2  # Dense at grazing angles, where p changes for a very rough surface
    p, decay = ziman_specularity(k_eta, mu), np.exp(-1/(kn*mu))
    return float(1 - 1.5*kn*np.sum(weights*(mu - mu**3)*(1 - p)*(1 - decay)/(1 - p*decay)))
