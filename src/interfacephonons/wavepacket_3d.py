"""
Wavepackets that are localized in all three directions, from the phonons of a crystal

The packet of interfacephonons.dynam.wavepacket is a sum over wave vectors on one line, so it fills the cross section of the box.
Here the sum runs over all wave vectors of the periodic box around q_o (Phys. Rev. B 102, 205405, Eq. 2, in 3D):

    u(l, j, t) = Re sum_q G(q) w_j(q, t) / sqrt(m_j) exp(i q.(r_l + b_j - r_o))
    G(q) = exp(-(q - q_o)_along^2 / (2 sigma_along^2) - (q - q_o)_across^2 / (2 sigma_across^2))
    w(q, t) = sum_n e_n(q) [e_n(q)^H p] exp(-i omega_n(q) t) / |sum_n e_n(q) [e_n(q)^H p]|

p is the polarization of the chosen band at q_o, and n runs over this band and the ones that coincide with it at q_o. The
projection on the eigenvectors does not depend on the phases that a solver gives them, and is as smooth in q as the
bands themselves. Transverse bands that touch at q_o, such as those along [001] and [111], are not smooth one by one:
the polarization of each turns by a full circle around the axis. Their sum is, and each part keeps its own frequency.

Units: force constants are mass weighted, in 1/s^2 with eigenvalues +omega^2, angular frequency in rad/s, lengths in
angstrom, wave vectors in 1/angstrom, times in ps, velocities in angstrom/ps and masses in g/mol.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from interfacephonons.dynam import _force_blocks, _named_bands, _structure
from interfacephonons.interface_conductance import Crystal, Interface


@dataclass
class WaveSet:

    """
    The plane waves of a packet

    :arg
        points: np.ndarray
            Wave vectors [1/angstrom], shape (num, 3)
        frequency: np.ndarray
            Angular frequency of each part [rad/s], shape (num, parts). parts is 1 unless bands coincide at q_o
        amplitude: np.ndarray
            Mass weighted amplitude at the origin of time, without the phase exp(i q.b_j), shape (num, 3 * sites, parts)
        velocity: np.ndarray
            Group velocity of each part [angstrom/ps], shape (num, parts, 3)
    """

    points: np.ndarray
    frequency: np.ndarray
    amplitude: np.ndarray
    velocity: np.ndarray

    def energy(self):
        """Share of each part in the energy of the packet, shape (num, parts)"""
        energy = self.frequency ** 2 * np.sum(np.abs(self.amplitude) ** 2, axis=1)
        return energy / energy.sum()

    def group_velocity(self):
        """Velocity of the center of energy [angstrom/ps], and the covariance of the velocities [angstrom^2/ps^2]"""
        share = self.energy()
        mean = np.einsum('qn,qna->a', share, self.velocity)
        away = self.velocity - mean
        return mean, np.einsum('qn,qna,qnb->ab', share, away, away)


def crystal_from_files(path_to_mass_weighted_hessian: str, path_to_atoms_positions: str, num_atoms: int,
                       num_atoms_unit_cell: int, central_unit_cell: int, skip_lines: int = 16):

    """
    Crystal and basis from the files that interfacephonons.dynam reads. The arguments are those of interfacephonons.dynam.dynamical_matrix

    :returns
        crystal: Crystal
            Its "steps" are all 0, since the cells are not sorted into layers
        basis: np.ndarray
            Atoms of a cell from its lattice point [angstrom], shape (num_atoms_unit_cell, 3)
    """

    _, vectors, basis = _structure(path_to_atoms_positions, num_atoms, num_atoms_unit_cell, central_unit_cell,
                                   skip_lines)
    blocks = _force_blocks(path_to_mass_weighted_hessian, len(vectors), num_atoms_unit_cell, central_unit_cell)

    return Crystal(-blocks.transpose(0, 2, 1), vectors, np.zeros(len(vectors), dtype=int)), basis


def _modes(crystal, basis, points):

    """
    omega^2 [1/s^2], shape (num, modes), and eigenvectors without the phase exp(i q.b_j), shape (num, components, modes)
    """

    matrix = crystal.matrix(points)
    value, vector = np.linalg.eigh((matrix + matrix.conj().transpose(0, 2, 1)) / 2)

    return value, vector * np.repeat(np.exp(-1j * points @ basis.T), 3, axis=1)[:, :, None]


def _box_waves(box, center, widths, reach):

    """
    Wave vectors that fit the periodic box, with their integers, where the Gaussian is above exp(-reach^2 / 2), and the
    Gaussian. "widths" are those along and across the direction of center
    """

    along = center / np.linalg.norm(center)
    middle = box @ center / (2 * np.pi)
    span = np.ceil(reach * max(widths) * np.linalg.norm(box, axis=1) / (2 * np.pi)).astype(int) + 1
    axes = [np.arange(int(np.round(m)) - s, int(np.round(m)) + s + 1) for m, s in zip(middle, span)]
    numbers = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    points = 2 * np.pi * numbers @ np.linalg.inv(box).T
    away = points - center
    forward = away @ along
    across = np.linalg.norm(away - forward[:, None] * along, axis=1)
    exponent = np.zeros(len(points))
    for distance, width in ((forward, widths[0]), (across, widths[1])):
        if width > 0:
            exponent += (distance / width) ** 2 / 2
        else:  # A plane wave in this direction
            exponent[np.abs(distance) > 1e-6 * np.linalg.norm(center)] = np.inf
    kept = exponent < reach ** 2 / 2

    return points[kept], numbers[kept], np.exp(-exponent[kept])


def packet_waves(crystal: Crystal, basis: np.ndarray, points: np.ndarray, weights: np.ndarray, center: np.ndarray,
                 band: int, tolerance: float = 1e-6):

    """
    Frequencies, amplitudes and group velocities of the plane waves of a packet

    :arg
        crystal: Crystal
            Mass weighted force constants of the primitive cell
        basis: np.ndarray
            Atoms of the cell [angstrom], shape (sites, 3)
        points: np.ndarray
            Wave vectors [1/angstrom], shape (num, 3)
        weights: np.ndarray
            Weight of each wave vector, shape (num,)
        center: np.ndarray
            Wave vector q_o at which the band is chosen [1/angstrom], shape (3,)
        band: int
            Band as in interfacephonons.dynam.phonon_bands, on the straight line from 0 to q_o: 0 and 1 transverse, 2 longitudinal,
            then optical
        tolerance: float
            Bands with a smaller difference in omega^2 than this fraction of the largest omega^2 coincide
    :returns
        waves: WaveSet
    """

    basis, points, center = (np.asarray(x, dtype=float) for x in (basis, points, center))
    frequency, named = _named_bands(-crystal.blocks, -crystal.vectors, basis, center, 101, tolerance)
    phase = np.repeat(np.exp(-1j * basis @ center), 3)
    top = tolerance * frequency.max() ** 2
    together = np.flatnonzero(np.abs(frequency[:, -1] ** 2 - frequency[band, -1] ** 2) <= top)
    wanted = named[band, :, -1] * phase
    space = named[together, :, -1].T * phase[:, None]

    value, vector = _modes(crystal, basis, points)
    likeness = np.sum(np.abs(np.einsum('qam,ab->qmb', vector.conj(), space)) ** 2, axis=2)
    chosen = np.argsort(-likeness, axis=1, kind='stable')[:, :len(together)]
    least = np.take_along_axis(likeness, chosen, 1).sum(axis=1) / len(together)
    if np.any(least[weights > 0.05 * weights.max()] < 0.6):
        warnings.warn("another band comes so close to this one that its polarization changes within the packet. Use a "
                      "smaller sigma or another center", RuntimeWarning, stacklevel=3)
    vector = np.take_along_axis(vector, chosen[:, None, :], 2)
    omega = np.sqrt(np.clip(np.take_along_axis(value, chosen, 1), 0, None))
    share = np.einsum('qan,a->qn', vector.conj(), wanted)
    size = np.linalg.norm(share, axis=1, keepdims=True)
    share = np.divide(share, size, out=np.zeros_like(share), where=size > 1e-6)

    # Group velocity (Hellmann-Feynman), with the eigenvectors of crystal.matrix, which have the phase exp(i q.b_j)
    velocity = np.empty(omega.shape + (3,))
    wave = np.exp(1j * points @ crystal.vectors.T)
    site = np.repeat(np.exp(1j * points @ basis.T), 3, axis=1)
    bare = vector * site[:, :, None]
    for axis in range(3):
        slope = np.tensordot(wave, 1j * crystal.vectors[:, axis, None, None] * crystal.blocks, 1)
        velocity[..., axis] = np.einsum('qan,qab,qbn->qn', bare.conj(), slope, bare, optimize=True).real
    velocity = 1e-12 * np.divide(velocity, 2 * omega[..., None], out=np.zeros_like(velocity), where=omega[..., None] > 0)

    return WaveSet(points, omega, np.asarray(weights)[:, None, None] * vector * share[:, None, :], velocity)


def _lattice_points(vectors, cell):

    """Points of the lattice with the given vectors, which hold its primitive ones, in a cell of it [angstrom]"""

    fraction = np.asarray(vectors) @ np.linalg.inv(cell)

    def distinct(points):
        points = points - np.floor(points + 1e-3)
        _, first = np.unique(np.round(points, 2) + 0.0, axis=0, return_index=True)
        return points[np.sort(first)]

    found = distinct(np.vstack([np.zeros(3), fraction]))
    while True:
        more = distinct((found[:, None] + found).reshape(-1, 3))
        if len(more) == len(found):
            # The coordinates are multiples of 1 / n for n points. Vectors from a file are not this exact, and an error of
            # 1e-5 angstrom would make the atoms swing as much as a packet does
            return (np.round(found * len(found)) / len(found))[np.lexsort(np.round(found, 2).T)] @ cell
        if len(more) > 1000:
            raise ValueError("cell is not a cell of the lattice")
        found = more


def wavepacket_3d(crystal: Crystal, basis: np.ndarray, masses: np.ndarray, cell: np.ndarray, replication: list,
                  wave_vector: np.ndarray, sigma: tuple, band: int, start: np.ndarray, time: float = 0,
                  max_displacement: float = 1e-3, tolerance: float = 1e-6, reach: float = 4.5):

    """
    Displacements and velocities of a packet that is localized in all three directions, in a periodic perfect crystal

    The result is the exact harmonic motion at any time. The packet has a Gaussian envelope exp(-(sigma x)^2 / 2), so
    its energy has the standard deviation 1 / (sqrt(2) sigma) in each direction at time 0. The variance then grows by
    time^2 times the covariance of the group velocities.

    :arg
        crystal: Crystal
            Mass weighted force constants of the primitive cell, from crystal_from_files or
            interfacephonons.interface_conductance.crystal_from_hessian
        basis: np.ndarray
            Atoms of the primitive cell from its lattice point [angstrom], shape (sites, 3)
        masses: np.ndarray
            Masses of these atoms [g/mol]
        cell: np.ndarray
            Vectors in rows of a cell of the lattice [angstrom], such as the cubic cell of silicon, shape (3, 3)
        replication: list
            Number of these cells along each vector
        wave_vector: np.ndarray
            Center q_o [1/angstrom], shape (3,). It does not have to fit the box
        sigma: tuple
            Width of the Gaussian along and across q_o [1/angstrom]. A width of 0 gives a plane wave in that direction, so
            (sigma, 0) is the packet of interfacephonons.dynam.wavepacket. The box has to be about 6 / sigma wide
        band: int
            0 or 1 transverse, 2 longitudinal, 3 and up optical, see packet_waves
        start: np.ndarray
            Center r_o of the packet at time 0 [angstrom], shape (3,)
        time: float
            Time [ps]
        max_displacement: float
            Largest displacement of an atom at time 0 [angstrom]
        tolerance: float
            See packet_waves
        reach: float
            Waves are left out where the Gaussian is below exp(-reach^2 / 2)
    :returns
        output: dict
            output['positions'] — Atoms of the perfect crystal [angstrom], sorted by cell (the third vector is the
            slowest), then lattice point, then site, shape (num_atoms, 3)
            output['displacements'] — [angstrom], same shape
            output['velocities'] — [angstrom/ps], same shape
            output['waves'] — WaveSet, for the group velocity and the spreading
    """

    basis, masses, cell = (np.asarray(x, dtype=float) for x in (basis, masses, cell))
    wave_vector, start = np.asarray(wave_vector, dtype=float), np.asarray(start, dtype=float)
    replication = np.asarray(replication, dtype=int)
    if not np.linalg.norm(wave_vector) > 0:
        raise ValueError("the center of the packet cannot be q = 0")
    box = replication[:, None] * cell
    along = wave_vector / np.linalg.norm(wave_vector)
    for vector, normal in zip(box, np.linalg.inv(box).T):
        normal = normal / np.linalg.norm(normal)  # Of the faces that repeat along this box vector
        width = np.hypot(sigma[0] * (normal @ along), sigma[1] * np.sqrt(max(0, 1 - (normal @ along) ** 2)))
        if 1e-9 < width * (vector @ normal) < 5.9:
            warnings.warn(f"the box is {vector @ normal:.0f} angstrom wide along {np.round(normal, 2)}, but the packet "
                          f"needs about {6 / width:.0f}. It overlaps with its periodic images", RuntimeWarning,
                          stacklevel=2)

    points, numbers, weights = _box_waves(box, wave_vector, sigma, reach)
    if len(points) == 0:
        raise ValueError("no wave vector of the box is within the packet")
    waves = packet_waves(crystal, basis, points, weights, wave_vector, band, tolerance)

    lattice = _lattice_points(crystal.vectors, cell)
    n = np.stack(np.meshgrid(*[np.arange(r) for r in replication[::-1]], indexing='ij'), -1).reshape(-1, 3)[:, ::-1]
    positions = (n @ cell)[:, None, None] + lattice[:, None] + basis

    index = tuple((numbers % replication).T[::-1])
    root = np.sqrt(np.repeat(masses, 3))
    count = np.prod(replication)

    def motion(moment, rate):
        omega = waves.frequency * 1e-12  # [rad/ps]
        turn = np.exp(-1j * omega * moment) * (-1j * omega if rate else 1)
        amplitude = np.einsum('qan,qn->qa', waves.amplitude, turn) / root
        amplitude = amplitude * np.repeat(np.exp(1j * points @ basis.T), 3, axis=1)
        result = np.empty((count, len(lattice), len(root)))
        for s, point in enumerate(lattice):
            grid = np.zeros((*replication[::-1], len(root)), dtype=complex)
            np.add.at(grid, index, amplitude * np.exp(1j * points @ (point - start))[:, None])
            result[:, s] = count * np.fft.ifftn(grid, axes=(0, 1, 2)).real.reshape(count, -1)
        return result.reshape(-1, 3)

    scale = max_displacement / np.abs(motion(0, False)).max()

    return {'positions': positions.reshape(-1, 3), 'displacements': scale * motion(time, False),
            'velocities': scale * motion(time, True), 'waves': waves}


def packet_moments(positions: np.ndarray, energy: np.ndarray, box: np.ndarray, near: np.ndarray):

    """
    Center and covariance of an energy density in a periodic box

    :arg
        positions: np.ndarray
            [angstrom], shape (num_atoms, 3)
        energy: np.ndarray
            Energy of each atom in any unit, shape (num_atoms,)
        box: np.ndarray
            Box vectors in rows [angstrom], shape (3, 3)
        near: np.ndarray
            A point close to the center [angstrom]. Each atom counts at its periodic image nearest to this point
    :returns
        center: np.ndarray
            [angstrom], shape (3,)
        covariance: np.ndarray
            [angstrom^2], shape (3, 3)
    """

    away = positions - np.asarray(near)
    away = away - np.round(away @ np.linalg.inv(box)) @ box
    share = np.asarray(energy) / np.sum(energy)
    mean = share @ away

    return near + mean, (away * share[:, None]).T @ away - np.outer(mean, mean)


def packet_transmission(interface: Interface, waves: WaveSet, basis: np.ndarray, thickness: float, direction: int = 1):

    """
    Share of the energy of a packet that passes a flat interface, from the harmonic Green's function

    :arg
        interface: Interface
            Its crystal on the side of the packet is the one that the packet was made of
        waves: WaveSet
            Plane waves of the packet
        basis: np.ndarray
            Atoms of the cell [angstrom], shape (sites, 3)
        thickness: float
            Height of a layer of this crystal [angstrom]
        direction: int
            1 for a packet that travels up, -1 for down
    :returns
        transmission: float
        parts: np.ndarray
            Transmission of each part of each plane wave, 0 where it does not travel to the interface, shape (num, parts)
    """

    points = interface.points[0 if direction > 0 else 1]
    # Weak waves do not count, and the ones that hardly move do not arrive
    energy = waves.energy()
    used = (energy > 1e-6 * energy.max()) & (direction * waves.velocity[..., 2] > 1e-2)
    bare = waves.amplitude * np.repeat(np.exp(1j * waves.points @ np.transpose(basis)), 3, axis=1)[:, :, None]
    result = np.zeros(energy.shape)
    for k in np.unique(np.round(waves.points[:, :2], 9), axis=0):
        here, part = np.nonzero(used & np.all(np.abs(waves.points[:, :2] - k) < 1e-8, axis=1)[:, None])
        if len(here) == 0:
            continue
        contact = np.exp(1j * points @ k)[:, None, None] * bare[here, :, part].T
        result[here, part] = interface.mode_transmission(waves.frequency[here, part], contact.reshape(-1, len(here)),
                                                         waves.points[here, 2] * thickness, direction, k)

    return np.sum(energy * result), result
