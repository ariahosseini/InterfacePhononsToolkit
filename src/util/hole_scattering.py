"""
Scattering of a wavepacket by cylindrical holes in a crystal: structure, absorbing layers and energy budget

The holes run along y through the crystal and the packet travels along +z. Absorbing layers at the sides (x) and ends (z)
take up the waves that leave, so the holes are alone in an infinite crystal. Every bit of energy then ends in a layer or is
still inside, and the budget closes:

    1 = reflected + transmitted + sideways + inside

For one hole, all that leaves in the half space in front of its axis is reflected, the rest is transmitted. For two holes,
waves that leave between the two axes went sideways out of the gap. This is bookkeeping, not an equation of the papers.

Units: lengths in angstrom, times in ps, rates in 1/ps, energies in eV or as a share of the energy of the packet.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erf


def cut_holes(positions: np.ndarray, box: np.ndarray, centers: np.ndarray, radius: float, bond: float = 2.2):

    """
    Atoms that stay when cylinders along y are cut out of a periodic crystal

    Atoms that keep fewer than two neighbours are taken out as well, because they hang on one bond.

    :arg
        positions: np.ndarray
            [angstrom], shape (num_atoms, 3)
        box: np.ndarray
            Edges of the box [angstrom], shape (3,)
        centers: np.ndarray
            x and z of the axis of each hole [angstrom], shape (num_holes, 2)
        radius: float
            [angstrom]
        bond: float
            Atoms closer than this are neighbours [angstrom]. 2.2 fits SiC, with bonds of 1.87
    :returns
        kept: np.ndarray
            True for the atoms that stay, shape (num_atoms,)
    """

    positions, box = np.asarray(positions, dtype=float), np.asarray(box, dtype=float)
    kept = np.ones(len(positions), dtype=bool)
    for center in np.reshape(centers, (-1, 2)):
        away = positions[:, [0, 2]] - center
        away -= box[[0, 2]] * np.round(away / box[[0, 2]])
        kept &= np.hypot(*away.T) >= radius
    pairs = cKDTree(positions % box, boxsize=box).query_pairs(bond, output_type='ndarray')
    while True:
        whole = pairs[kept[pairs].all(axis=1)]
        loose = kept & (np.bincount(whole.ravel(), minlength=len(kept)) < 2)
        if not loose.any():
            return kept
        kept &= ~loose


def absorbing_layers(positions: np.ndarray, box: np.ndarray, thickness: float, speed: float, passes: float = 12.0,
                     axes: tuple = (0, 2)):

    """
    Damping rate g of each atom for the force -m g v, smooth enough that waves enter without a reflection

    A layer on each side of the periodic boundary: g = g_max s^3, where s goes from 0 at the inner edge to 1 at the boundary.
    g_max makes the energy of a wave at normal incidence fall by exp(-passes) up to the boundary, and by exp(-2 passes)
    before it is back inside. With 12 and a layer of four wavelengths, 1e-5 of the energy comes back

    :arg
        positions: np.ndarray
            [angstrom], shape (num_atoms, 3)
        box: np.ndarray
            Edges of the box [angstrom], shape (3,)
        thickness: float
            Of the layer on each side [angstrom]
        speed: float
            Group velocity of the fastest wave to absorb [angstrom/ps]
        passes: float
            See above
        axes: tuple
            Directions with absorbing layers
    :returns
        rate: np.ndarray
            g [1/ps], shape (num_atoms,)
    """

    rate = np.zeros(len(positions))
    for axis in axes:
        place = np.asarray(positions)[:, axis] % box[axis]
        depth = np.clip(1 - np.minimum(place, box[axis] - place) / thickness, 0, None)
        rate += 4 * passes * speed / thickness * depth ** 3

    return rate


def energy_budget(dissipated: np.ndarray, kinetic: np.ndarray, z: np.ndarray, axes_of_holes: np.ndarray):

    """
    Where the energy of the packet went, from maps of the absorbed energy and of the kinetic energy that is left

    :arg
        dissipated: np.ndarray
            Energy that each column has absorbed so far, shape (..., num_z), in any unit
        kinetic: np.ndarray
            Kinetic energy of each column now, averaged over a period, in the same unit and shape. A wave holds as much
            potential energy, so the energy that is still inside is twice the sum
        z: np.ndarray
            Middle of the columns [angstrom], shape (num_z,)
        axes_of_holes: np.ndarray
            z of the axis of each hole [angstrom]
    :returns
        budget: dict
            'reflected', 'transmitted', 'sideways' (0 for one hole) and 'inside', as shares of their sum, and 'total', the
            sum in the unit of the arguments
    """

    lost = np.asarray(dissipated).reshape(-1, len(z)).sum(axis=0)
    first, last = np.min(axes_of_holes), np.max(axes_of_holes)
    result = {'reflected': lost[z < first].sum(), 'transmitted': lost[z >= last].sum(),
              'sideways': lost[(z >= first) & (z < last)].sum(), 'inside': 2 * np.sum(kinetic)}
    total = sum(result.values())

    return {**{key: value / total for key, value in result.items()}, 'total': total}


def dwell_time(time: np.ndarray, energy: np.ndarray):

    """
    Dwell time of the energy in a region: the integral of its share of the energy of the packet over time [ps]

    :arg
        time: np.ndarray
            [ps], shape (num,)
        energy: np.ndarray
            Energy in the region as a share of the energy of the packet, shape (..., num)
    """

    return np.trapezoid(energy, time, axis=-1)


def ray_shares(radius: float, width: float):

    """
    Reflected and missed shares of a beam of rays at a cylinder with a mirror surface

    A ray with the distance b to the axis turns by pi - 2 arcsin(b / radius). It goes back if |b| < radius / sqrt(2). The
    limit of waves much shorter than the radius, without conversion between longitudinal and transverse waves.

    :arg
        radius: float
            Of the cylinder [angstrom]
        width: float
            Standard deviation of the energy of the beam across its direction, at the hole [angstrom]. The beam is centered
            on the axis
    :returns
        reflected: float
            Share that goes back into the half space it came from
        missed: float
            Share that does not touch the cylinder
    """

    return float(erf(radius / (2 * width))), float(1 - erf(radius / (np.sqrt(2) * width)))
