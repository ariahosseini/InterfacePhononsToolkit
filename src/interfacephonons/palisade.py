"""
What happens to phonons that meet a row of cylindrical pores (a palisade), for the mean-field models of P2

A row has pores of diameter alpha at a distance of 1 along z, with their axes along y. Its thickness is neglected against the
distance d between rows. A phonon meets it at a random place along z. P2 Eqs. 36 to 38 give the chance that it strikes a
cylinder, and where.

P2 (section 3.2.2 and SI D) stops there: "the possibility of multiple scattering between neighboring cylinders within a
palisade is not considered". The phonon leaves in its new direction even if the next cylinder is in the way, so heat gets
through cylinders that touch, and an isotropic gas does not stay isotropic. Here the phonon goes on from the point that it
struck. If the next cylinder is in the way it is scattered there too, until it leaves the row. This needs no new parameter:
alpha fixes the geometry of the row. second_collision=False restores P2.

Exact results for an isotropic gas, by detailed balance for specular reflection and the cosine law: the gas stays
isotropic, and a phonon that meets a row strikes pi*alpha/2 cylinders on average, the surface of the cylinders over that of
the two sides of the row. Mirror cylinders let the share 1 - alpha through, the open part of the row: a phonon that has
passed the middle of a gap is only sent further ahead.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
"""

import numpy as np


def mirror(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:

    """
    Directions after a specular reflection. For a cylinder this is P2 Eq. 39

    :arg
        direction, normal: np.ndarray
            Unit vectors [unit-less], shape (n, 3)
    """

    return direction - 2*np.sum(direction*normal, axis=1, keepdims=True)*normal


def meet_row(direction: np.ndarray, alpha: float, reflect, rng, second_collision: bool = True) -> np.ndarray:

    """
    Directions of travel after phonons have met one row of cylinders

    First collision: transmission probability P2 Eq. 36, angle of incidence beta from P(beta) with the limits of Eqs. 37 and
    38, with |cos(chi)| for the printed cos(chi) so that phonons moving to -x are covered. The surface normal is at the angle
    chi + pi - beta in the x-z plane (SI D).

    :arg
        direction: np.ndarray
            Unit vectors along the velocity [unit-less], shape (n, 3). Columns after the third are only handed on to
            "reflect", which may change them
        alpha: float
            Pore diameter over the distance between the pores of the row [unit-less], 0 to 1
        reflect: callable
            reflect(direction, normal) gives the directions after a collision, all of shape (m, 3), for example "mirror"
        rng: np.random.Generator
            Source of random numbers
        second_collision: bool
            True follows a phonon from cylinder to cylinder until it leaves the row. False lets it leave after the first, as
            in P2
    :returns
        direction: np.ndarray
            New unit vectors [unit-less], shape (n, 3). A phonon leaves to the side that its x component points to
    """

    direction = direction.copy()
    if alpha == 0:
        return direction

    chi = np.arctan2(direction[:, 2], direction[:, 0])
    index = np.flatnonzero(rng.random(len(direction)) < alpha/np.abs(np.cos(chi)))
    chi = chi[index]
    cos = np.abs(np.cos(chi))

    # Limits of sin(beta). They are -1 and 1 unless the neighbouring cylinder casts a shadow (cos < alpha)
    limit = np.where(cos < alpha, 1 - 2*cos/alpha, -1)
    side = np.where(np.sin(chi)*np.cos(chi) >= 0, 1, -1)
    angle = chi + np.pi - np.arcsin(side*(limit + rng.random(len(chi))*(1 - limit)))
    normal = np.column_stack([np.cos(angle), np.zeros(len(angle)), np.sin(angle)])

    while index.size:
        direction[index] = reflect(direction[index], normal)
        if not second_collision:
            break
        # Only the next cylinder on the side that the phonon moves to can be in the way. In the x-z plane, from the point
        # that was struck: the way to the center of that cylinder, and its parts along and across the path
        radius = alpha/2
        path = direction[index][:, [0, 2]]
        path /= np.linalg.norm(path, axis=1, keepdims=True)
        center = -radius*normal[:, ::2]
        center[:, 1] += np.where(path[:, 1] >= 0, 1, -1)
        across = center[:, 0]*path[:, 1] - center[:, 1]*path[:, 0]
        again = np.abs(across) < radius
        index, path, center, across = index[again], path[again], center[again], across[again]
        flown = np.sum(center*path, axis=1) - np.sqrt(radius**2 - across**2)
        normal = np.zeros((len(index), 3))
        normal[:, ::2] = flown[:, None]*path - center
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return direction
