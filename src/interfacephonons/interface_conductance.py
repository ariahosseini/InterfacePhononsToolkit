"""
Phonon transmission and thermal conductance of an interface with any periodic cell, from the harmonic Green's function

This is the non-equilibrium Green's function method (NEGF) without phonon-phonon scattering, also called the atomistic
Green's function method (AGF): Ong, J. Appl. Phys. 124, 151101 (2018), arXiv:1809.10894, and Wang, Wang and Lu, Eur.
Phys. J. B 62, 381 (2008), arXiv:0802.2761. The README derives the equations.

The two crystals beside the interface are described by the force constants of their smallest layers, and the interface
by those of a region that reaches into both. The cross section of the region is a supercell of the small cells, so two
crystals with different lattice constants, such as 4 x 4 cells of Si on 5 x 5 cells of SiC, fit together.

A layer is a piece of crystal that interacts only with the layers next to it. The interface is normal to z, and "up"
means towards +z. A displacement wave is u(r + R) = u(r) exp(i k.R), with R a lattice vector.

Units: force constants are mass weighted, in 1/s^2 with eigenvalues +omega^2, angular frequency in rad/s, lengths in
angstrom, wave vectors in 1/angstrom, conductance in W/m^2/K.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig
from scipy.sparse import csr_array

from interfacephonons.dynam import _named_bands

HBAR, BOLTZMANN = 1.054571817e-34, 1.380649e-23  # [J s], [J/K]
EV = 1.66053907e-27 * 1e4 / 1.602176634e-19  # g/mol (angstrom/ps)^2 [eV]


@dataclass
class Crystal:

    """
    Force constants of a crystal in cells of one layer

    :arg
        blocks: np.ndarray
            Mass weighted force constants [1/s^2] between the cell at the origin (rows) and the cell at each lattice
            vector (columns), shape (num, 3 * sites, 3 * sites)
        vectors: np.ndarray
            Lattice vectors [angstrom], shape (num, 3)
        steps: np.ndarray
            How many layers each vector goes up: -1, 0 or 1, shape (num,)
    """

    blocks: np.ndarray
    vectors: np.ndarray
    steps: np.ndarray

    def matrix(self, wave_vector, step=None):

        """
        sum_R K(0, R) exp(i k.R) [1/s^2] at wave vectors of shape (..., 3), over the cells "step" layers up, or over all
        of them, which is the dynamical matrix
        """

        chosen = slice(None) if step is None else self.steps == step
        phase = np.exp(1j * np.asarray(wave_vector) @ self.vectors[chosen].T)

        return np.tensordot(phase, self.blocks[chosen], axes=1)

    @property
    def thickness(self) -> float:

        """Thickness of a layer [angstrom]"""

        return float(np.mean(self.vectors[self.steps == 1, 2]))

    def waves(self, plane: np.ndarray, omega: float, tolerance: float = 1e-6):

        """
        All phonons with the frequency omega [rad/s] and the in-plane wave vector "plane" [1/angstrom]

        With the displacements u of a layer and lambda u of the next one, the equation of motion is a quadratic
        eigenvalue problem for lambda = exp(i k_z thickness). It is solved as a linear one of twice the size. Waves have
        |lambda| = 1, all other solutions decay.

        :returns
            wave_vector: np.ndarray
                [1/angstrom], shape (num, 3)
            velocity: np.ndarray
                Group velocity [angstrom/ps], shape (num, 3)
            vectors: np.ndarray
                Unit eigenvectors, shape (num, 3 * sites)
        """

        k = np.append(plane, 0.0)
        down, onsite, up = (self.matrix(k, step) for step in (-1, 0, 1))
        size, scale = len(onsite), np.abs(onsite).max()
        unit, zero = np.eye(size), np.zeros((size, size))
        left = np.block([[(omega ** 2 * unit - onsite) / scale, -down / scale], [unit, zero]])
        right = np.block([[up / scale, zero], [zero, unit]])
        values, both = eig(left, right)
        # A pair of waves that is about to merge, where a band ends, is only known to the root of the rounding error
        found = np.flatnonzero(np.isfinite(values) & (np.abs(np.abs(values) - 1) < tolerance))
        found = found[np.argsort(np.angle(values[found]))]
        result = []
        while found.size:
            same = np.abs(values[found] - values[found[0]]) < 10 * tolerance
            group, found = found[same], found[~same]
            k = np.append(plane, np.angle(values[group].mean()) / self.thickness)
            slope = self._slopes(k)
            vectors = np.linalg.qr(both[:size, group] / np.linalg.norm(both[:size, group], axis=0))[0]
            # Waves with the same wave vector: those that carry no energy together
            vectors = vectors @ np.linalg.eigh(vectors.conj().T @ slope[2] @ vectors)[1]
            for vector in vectors.T:
                result.append((k, np.einsum('a,xab,b->x', vector.conj(), slope, vector).real / (2e12 * omega), vector))
        if not result:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, size), dtype=complex)

        return tuple(np.array(part) for part in zip(*result))

    def _slopes(self, wave_vector):
        """Derivative of the dynamical matrix along x, y and z [angstrom/s^2], shape (3, 3 * sites, 3 * sites)"""
        phase = 1j * np.exp(1j * self.vectors @ wave_vector)

        return np.einsum('rx,rab->xab', self.vectors * phase[:, None], self.blocks, optimize=True)


@dataclass
class Scattering:

    """
    What an interface does to every phonon with one frequency and one in-plane wave vector of the supercell

    :arg
        amplitude: np.ndarray
            S matrix [unit-less], shape (num, num): amplitude of each outgoing wave (rows) for each incoming one
            (columns), normalized to the energy that the waves carry. The square of its size is the share of the energy.
            The matrix is unitary: no energy is lost, and a gas in equilibrium stays in equilibrium
        side_in, side_out: np.ndarray
            0 for waves in the lower crystal and 1 in the upper one, shape (num,)
        wave_vector_in, wave_vector_out: np.ndarray
            [1/angstrom], shape (num, 3)
        velocity_in, velocity_out: np.ndarray
            Group velocity [angstrom/ps], shape (num, 3)
        vectors_in, vectors_out: list of np.ndarray
            Unit eigenvector of each wave
    """

    amplitude: np.ndarray
    side_in: np.ndarray
    side_out: np.ndarray
    wave_vector_in: np.ndarray
    wave_vector_out: np.ndarray
    velocity_in: np.ndarray
    velocity_out: np.ndarray
    vectors_in: list
    vectors_out: list

    @property
    def probability(self) -> np.ndarray:

        """Share of the energy of each incoming wave (columns) that leaves in each outgoing one (rows)"""

        return np.abs(self.amplitude) ** 2


def _nearest_images(difference, box):

    """
    Box vectors to add to the differences of positions, shape (..., 3), to make them as short as possible
    """

    images = -np.round(difference @ np.linalg.inv(box))
    around = np.stack(np.meshgrid(*[[0, -1, 1]] * 3, indexing='ij'), -1).reshape(-1, 3)
    length = np.linalg.norm(difference[..., None, :] + (images[..., None, :] + around) @ box, axis=-1)
    # Among equally short ones, the first. These are only found for atoms that are too far apart to interact
    best = np.argmin(np.round(length, 6), axis=-1)

    return (images + around[best]) @ box


def crystal_from_hessian(force_constants: np.ndarray, positions: np.ndarray, box: np.ndarray, sites: int,
                         cells_per_layer: int, layer: int):

    """
    Force constants of a crystal from those of a periodic box of it

    :arg
        force_constants: np.ndarray
            Mass weighted force constants of the box [1/s^2], with eigenvalues +omega^2
        positions: np.ndarray
            Positions [angstrom], sorted by layer, then cell, then site, shape (num_atoms, 3)
        box: np.ndarray
            Box vectors in rows [angstrom], shape (3, 3). It has at least four layers
        sites: int
            Number of atoms in a cell
        cells_per_layer: int
            Number of cells in a layer of the box
        layer: int
            Layer of the cell at the origin, not the first or the last one
    :returns
        crystal: Crystal
    """

    size = 3 * sites
    origin = layer * cells_per_layer
    points = np.asarray(positions).reshape(-1, sites, 3)[:, 0]
    vectors = points - points[origin]
    vectors = vectors + _nearest_images(vectors, box)
    blocks = force_constants[size * origin:size * (origin + 1)] + force_constants[:, size * origin:size * (origin + 1)].T
    blocks = blocks.reshape(size, -1, size).transpose(1, 0, 2) / 2
    steps = np.arange(len(points)) // cells_per_layer - layer
    layers = len(points) // cells_per_layer
    steps = (steps + layers // 2) % layers - layers // 2
    reach = np.abs(blocks).max(axis=(1, 2))
    if np.any(reach[np.abs(steps) > 1] > 1e-6 * reach.max()):
        raise ValueError("layers that are not neighbours interact. Use thicker layers")
    kept = (reach > 1e-9 * reach.max()) & (np.abs(steps) <= 1)

    return Crystal(blocks[kept], vectors[kept], steps[kept])


def normal_bands(force_constants: np.ndarray, positions: np.ndarray, box: np.ndarray, sublattice: np.ndarray,
                 atom: int, spacing: float, num_qpoints: int = 401, tolerance: float = 1e-6):

    """
    Phonon bands of a crystal with two sublattices for wave vectors along z, in the largest possible zone

    :arg
        force_constants, positions, box: np.ndarray
            See crystal_from_hessian, in any order of the atoms
        sublattice: np.ndarray
            0 or 1 for each atom
        atom: int
            An atom of sublattice 0 away from the ends of the box. The atoms at equivalent sites have the same
            surroundings, so any other one gives the same bands
        spacing: float
            Smallest step of the lattice along z [angstrom]. The bands end at pi / spacing
        num_qpoints, tolerance:
            See interfacephonons.dynam.phonon_bands
    :returns
        frequency: np.ndarray
            Angular frequency [rad/s], shape (6, num_qpoints): 0 and 1 transverse along x and y, 2 longitudinal, then
            optical bands
        polarization: np.ndarray
            Unit vectors p, shape (6, 2, 3, num_qpoints). The wave moves atom j, on the sublattice s, by
            p[s] exp(i q z_j) / sqrt(mass of j)
        wave_vector: np.ndarray
            Wave vector along z [1/angstrom], shape (num_qpoints,)
    """

    positions = np.asarray(positions, dtype=float)
    sublattice = np.asarray(sublattice)
    away = positions - positions[atom]
    away = away + _nearest_images(away, box)
    others = np.flatnonzero(sublattice == 1)
    partner = others[np.argmin(np.round(np.linalg.norm(away[others], axis=1), 3))]
    basis = away[[atom, partner]]

    # The two atoms are a primitive cell. K(j, i) for i in this cell, by the lattice vector of the cell of j
    keys, blocks = {}, []
    for column, i in enumerate((atom, partner)):
        part = (force_constants[:, 3 * i:3 * i + 3] + force_constants[3 * i:3 * i + 3].T) / 2
        part = part.reshape(-1, 3, 3)
        from_i = positions - positions[i]
        from_i = from_i + _nearest_images(from_i, box) + basis[column]
        for j in np.flatnonzero(np.abs(part).max(axis=(1, 2)) > 1e-9 * np.abs(part).max()):
            vector = from_i[j] - basis[sublattice[j]]
            key = tuple(np.round(vector, 1) + 0.0)
            if key not in keys:
                keys[key] = len(blocks)
                blocks.append([vector, np.zeros((6, 6))])
            row = 3 * sublattice[j]
            blocks[keys[key]][1][row:row + 3, 3 * column:3 * column + 3] = part[j]
    vectors = np.array([vector for vector, _ in blocks])
    blocks = -np.array([block for _, block in blocks])

    end = np.array([0, 0, np.pi / spacing])
    frequency, eig_vector = _named_bands(blocks, vectors, basis, end, num_qpoints, tolerance)
    wave_vector = np.linspace(0, end[2], num_qpoints)
    polarization = eig_vector.reshape(6, 2, 3, -1) * np.exp(-1j * np.multiply.outer(basis[:, 2], wave_vector))[:, None]

    return frequency, polarization, wave_vector


def surface_green(onsite: np.ndarray, away: np.ndarray, omega2: np.ndarray, tolerance: float = 1e-12):

    """
    Green's function of the last layer of half-infinite crystals, by decimation (Lopez Sancho et al., J. Phys. F 15,
    851 (1985))

    :arg
        onsite: np.ndarray
            Matrix of a layer [1/s^2], shape (..., size, size)
        away: np.ndarray
            Coupling of a layer (rows) to the next one away from the surface (columns), same shape
        omega2: np.ndarray
            Square of the complex angular frequency [1/s^2], shape (...)
    :returns
        green: np.ndarray
            [s^2], shape (..., size, size)
    """

    shift = np.asarray(omega2)[..., None, None] * np.eye(onsite.shape[-1])
    bulk = surface = onsite
    down, up = away, np.conj(np.swapaxes(away, -1, -2))
    for _ in range(100):
        green = np.linalg.inv(shift - bulk)
        there, back = down @ green, up @ green
        change = there @ up
        surface = surface + change
        bulk = bulk + change + back @ down
        down, up = there @ down, back @ up
        if np.abs(down).max() < tolerance * np.abs(onsite).max():
            break

    return np.linalg.inv(shift - surface)


class Interface:

    """
    An interface between two crystals, for waves with any wave vector in the plane

    :arg
        lower, upper: Crystal
            The crystals below and above
        force_constants: np.ndarray
            Mass weighted force constants [1/s^2] of the region around the interface, shape (3 * num_atoms *
            num_copies, same). The first num_atoms atoms are one supercell and the others are copies of it, which only
            a supercell needs that is too small to tell the images of an atom apart
        positions: np.ndarray
            Positions of all these atoms [angstrom]
        box: np.ndarray
            In-plane vectors in rows [angstrom] by which these atoms repeat, shape (2, 2)
        supercell: np.ndarray
            In-plane vectors of one supercell in rows [angstrom], shape (2, 2)
        num_atoms: int
            Number of atoms in a supercell. They start with a whole layer of the lower crystal and end with one of the
            upper crystal, both far enough from the interface to look like the bulk. In these two layers they are
            sorted by cell, then site, as in the crystals
        lower_points, upper_points: np.ndarray
            In-plane lattice points of the cells of these two layers [angstrom], shape (num_cells, 2)
        masses: np.ndarray
            Masses of the num_atoms atoms, in any unit. If they are given, the force constants are corrected so that no
            force acts when all atoms move together. Small differences between the ends of the region and the bulk break
            this rule, which holds the atoms in place and reflects long waves
        loss: float
            Small imaginary part of the frequency, relative to the frequency
    """

    def __init__(self, lower, upper, force_constants, positions, box, supercell, num_atoms, lower_points, upper_points,
                 masses=None, loss=1e-6):

        self.crystals = lower, upper
        self.points = np.asarray(lower_points, dtype=float), np.asarray(upper_points, dtype=float)
        self.supercell = np.asarray(supercell, dtype=float)
        self.area = abs(np.linalg.det(self.supercell))
        self.loss = loss
        self.folds = [self._folds(crystal, points) for crystal, points in zip(self.crystals, self.points)]

        positions = np.asarray(positions, dtype=float)
        self.positions = positions[:num_atoms]
        copies = len(positions) // num_atoms
        size = 3 * num_atoms
        rows = force_constants[:size].reshape(num_atoms, 3, copies, num_atoms, 3)
        columns = force_constants[:, :size].reshape(copies, num_atoms, 3, num_atoms, 3).transpose(3, 4, 0, 1, 2)
        blocks = ((rows + columns) / 2).transpose(0, 2, 3, 1, 4)
        i, copy, j = np.nonzero(np.abs(blocks).max(axis=(3, 4)) > 1e-7 * np.abs(blocks).max())
        away = positions[copy * num_atoms + j] - positions[i]
        box3 = np.eye(3) * 1e6
        box3[:2, :2] = box
        images = _nearest_images(away, box3) + positions[copy * num_atoms + j] - positions[j]
        self._links = i, j, images[:, :2], blocks[i, copy, j]
        self.masses = None if masses is None else np.asarray(masses, dtype=float)
        if masses is not None:
            self._links = self._at_rest(np.sqrt(masses), *self._links)
        self._parts = self._partition(num_atoms, i, j)

    def _folds(self, crystal, points):
        """Wave vectors of the crystal [1/angstrom] that are 0 in the supercell, shape (num_cells, 2)"""
        count = len(points)
        reciprocal = 2 * np.pi * np.linalg.inv(self.supercell).T
        plane = crystal.vectors[crystal.steps == 0][:, :2]
        n = np.arange(-count, count + 1)
        grid = np.stack(np.meshgrid(n, n, indexing='ij'), -1).reshape(-1, 2)
        grid = grid[np.argsort(np.linalg.norm(grid @ reciprocal, axis=1), kind='stable')] @ reciprocal
        found = []
        for g in grid:  # Different ones have different phases on the lattice of the crystal
            if all(np.abs(np.exp(1j * plane @ (g - other)) - 1).max() > 1e-2 for other in found):
                found.append(g)
            if len(found) == count:
                break
        waves = np.exp(1j * points @ np.transpose(found))
        if len(found) == count and np.abs(waves.conj().T @ waves / count - np.eye(count)).max() < 1e-2:
            return np.array(found)
        raise ValueError("the supercell does not fit the lattice of the crystal")

    def _at_rest(self, weight, i, j, images, blocks):
        """The links with new on-site blocks: no force on an atom, in the direction of any of them, if all move together"""
        force = np.zeros((len(weight), 3, 3))
        np.add.at(force, i, blocks * (weight[j] / weight[i])[:, None, None])
        for crystal, points, step in zip(self.crystals, self.points, (-1, 1)):
            sites = crystal.blocks.shape[1] // 3
            atoms = np.arange(len(points) * sites) + (0 if step < 0 else len(weight) - len(points) * sites)
            root = weight[atoms[:sites]]
            outside = crystal.blocks[crystal.steps == step].sum(axis=0).reshape(sites, 3, sites, 3)
            force[atoms] += np.tile(np.einsum('aibj,b->aij', outside, root) / root[:, None, None], (len(points), 1, 1))
        own = np.flatnonzero((i == j) & (np.abs(images).max(axis=1) < 1e-6))
        blocks = blocks.copy()
        blocks[own] -= (force[i[own]] + force[i[own]].transpose(0, 2, 1)) / 2

        return i, j, images, blocks

    def _partition(self, num_atoms, i, j):
        """Split the atoms into parts that only interact with the parts before and after them"""
        first, last = (len(points) * crystal.blocks.shape[1] // 3
                       for points, crystal in zip(self.points, self.crystals))
        linked = np.zeros((num_atoms, num_atoms), dtype=bool)
        linked[i, j] = linked[j, i] = True
        part = np.full(num_atoms, -1)
        part[:first] = number = 0
        while np.any(part < 0):
            following = linked[part == number].any(axis=0) & (part < 0)
            if not following.any():
                raise ValueError("the region falls into pieces that do not interact")
            number += 1
            part[following] = number
        contact = part[num_atoms - last:].min()
        part[part > contact] = contact
        if contact < 1:
            raise ValueError("the region is too thin")
        order = [np.flatnonzero(part == n) for n in range(contact + 1)]
        order[-1] = np.concatenate([np.setdiff1d(order[-1], np.arange(num_atoms - last, num_atoms)),
                                    np.arange(num_atoms - last, num_atoms)])

        return [(3 * atoms[:, None] + np.arange(3)).ravel() for atoms in order]

    def _region(self, wave_vector):
        """On-site matrix of each part, and coupling of each part (rows) to the one before (columns)"""
        i, j, images, blocks = self._links
        order = np.concatenate(self._parts)
        ends = np.cumsum([0] + [len(part) for part in self._parts])
        place = np.empty(len(order), dtype=int)
        place[order] = np.arange(len(order))
        rows = place[3 * i[:, None, None] + np.arange(3)[:, None]] + np.zeros(3, dtype=int)
        columns = place[3 * j[:, None, None] + np.arange(3)] + np.zeros((3, 1), dtype=int)
        values = np.exp(1j * images @ wave_vector)[:, None, None] * blocks
        matrix = csr_array((values.ravel(), (rows.ravel(), columns.ravel())), shape=(len(order),) * 2)
        matrix = (matrix + matrix.conj().T).tocsr() / 2
        pieces = [slice(*pair) for pair in zip(ends, ends[1:])]
        onsite = [matrix[part, part].toarray() for part in pieces]
        onward = [matrix[b, a].toarray() for a, b in zip(pieces, pieces[1:])]

        return onsite, onward

    def _contact(self, side, wave_vector, omega2):
        """
        Self energy of a crystal in the basis of its small cells, shape (folds, omega, size, size), and the matrix from
        this basis to the atoms of the contact layer, shape (3 * atoms, folds, size)
        """
        crystal, points = self.crystals[side], self.points[side]
        size = crystal.blocks.shape[1]
        k = np.zeros((len(points), 3))
        k[:, :2] = self.folds[side] + wave_vector
        away = crystal.matrix(k, -1 if side == 0 else 1)[:, None]
        onsite = crystal.matrix(k, 0)[:, None]
        green = surface_green(np.broadcast_to(onsite, (len(k), len(omega2), size, size)),
                              np.broadcast_to(away, (len(k), len(omega2), size, size)),
                              np.broadcast_to(omega2, (len(k), len(omega2))))
        sigma = away @ green @ np.conj(np.swapaxes(away, -1, -2))
        phase = np.exp(1j * points @ k[:, :2].T) / np.sqrt(len(points))
        basis = np.einsum('pf,ab->pafb', phase, np.eye(size)).reshape(len(points) * size, len(k), size)

        return sigma, basis

    def _solve(self, wave_vector, omega, direction, drive):
        """
        Send waves through the interface. drive(n, sigma) returns the columns that push the contact layer of the source
        at the frequency n, and the result is a list of (columns in the layer of the drain, Gamma of the drain)
        """
        omega2 = (omega * (1 + 1j * self.loss)) ** 2
        contacts = [self._contact(side, wave_vector, omega2) for side in (0, 1)]
        onsite, onward = self._region(wave_vector)
        if direction < 0:
            onsite, onward = onsite[::-1], [link.conj().T for link in onward[::-1]]
            contacts = contacts[::-1]
        full = [[np.einsum('ifa,fab,jfb->ij', basis, sigma[:, n], basis.conj(), optimize=True)
                 for n in range(len(omega))] for sigma, basis in contacts]
        # The contact atoms are the first ones of the first part and the last ones of the last part
        at_source, at_drain = ((slice(None, len(full[0][0])), slice(-len(full[1][0]), None)) if direction > 0 else
                               (slice(-len(full[0][0]), None), slice(None, len(full[1][0]))))
        result = []
        for n in range(len(omega)):
            matrix = omega2[n] * np.eye(len(onsite[0])) - onsite[0]
            matrix[at_source, at_source] -= full[0][n]
            columns = drive(n, full[0][n])
            push = np.zeros((len(matrix), columns.shape[1]), dtype=complex)
            push[at_source] = columns
            for link, block in zip(onward, onsite[1:]):
                solved = np.linalg.solve(matrix, np.hstack([link.conj().T, push]))
                carried = link @ solved
                matrix = omega2[n] * np.eye(len(block)) - block - carried[:, :len(block)]
                push = carried[:, len(block):]
            matrix[at_drain, at_drain] -= full[1][n]
            out = np.linalg.solve(matrix, push)[at_drain]
            result.append((out, 1j * (full[1][n] - full[1][n].conj().T)))

        return result

    def transmission(self, wave_vector: np.ndarray, omega: np.ndarray, direction: int = 1):

        """
        Sum of the transmission of all modes that come in with the in-plane wave vector, Tr[Gamma_2 G Gamma_1 G^H]

        This is the Caroli formula, Eq. 57 of arXiv:0802.2761 and Eq. 9 of arXiv:1809.10894, with the self energies Sigma
        of the source (1) and the drain (2) and Gamma = i (Sigma - Sigma^H), in 1/s^2, and the Green's function G in s^2.
        It is the same in both directions. For a perfect crystal it is the number of modes that travel up.

        :arg
            wave_vector: np.ndarray
                In-plane wave vector in the Brillouin zone of the supercell [1/angstrom], shape (2,)
            omega: np.ndarray
                Angular frequencies [rad/s]
            direction: int
                1 for waves that travel up, -1 for down
        :returns
            transmission: np.ndarray
                Shape (len(omega),)
        """

        def drive(n, sigma):  # Gamma is positive, so it is a sum of a few waves, one for each mode that travels
            value, vector = np.linalg.eigh(1j * (sigma - sigma.conj().T))
            kept = value > 10 * self.loss * omega[n] ** 2
            return vector[:, kept] * np.sqrt(value[kept])

        return np.array([np.einsum('ic,ij,jc->', out.conj(), gamma, out, optimize=True).real
                         for out, gamma in self._solve(np.asarray(wave_vector), np.asarray(omega), direction, drive)])

    def modes(self, side: int, wave_vector: np.ndarray, omega: np.ndarray):

        """
        Number of modes of one crystal that travel up with the in-plane wave vector: the transmission of the perfect
        crystal in the area of the supercell. side is 0 for the lower crystal and 1 for the upper one.
        """

        omega2 = (np.asarray(omega) * (1 + 1j * self.loss)) ** 2
        crystal = self.crystals[side]
        k = np.zeros((len(self.points[side]), 3))
        k[:, :2] = self.folds[side] + wave_vector
        shape = (len(k), len(omega2)) + crystal.blocks.shape[1:]
        onsite = np.broadcast_to(crystal.matrix(k, 0)[:, None], shape)
        up = np.broadcast_to(crystal.matrix(k, 1)[:, None], shape)
        down = np.conj(np.swapaxes(up, -1, -2))
        omega2 = np.broadcast_to(omega2, shape[:2])
        above = up @ surface_green(onsite, up, omega2) @ down
        below = down @ surface_green(onsite, down, omega2) @ up
        green = np.linalg.inv(omega2[..., None, None] * np.eye(shape[-1]) - onsite - above - below)
        gammas = [1j * (s - np.conj(np.swapaxes(s, -1, -2))) for s in (below, above)]

        return np.einsum('fnab,fnbc,fncd,fnad->n', gammas[0], green, gammas[1], green.conj(), optimize=True).real

    def mode_transmission(self, frequency: np.ndarray, waves: np.ndarray, phase: np.ndarray, direction: int,
                          wave_vector: np.ndarray = (0, 0)):

        """
        Transmission of single modes with one in-plane wave vector into all modes of the other side

        :arg
            frequency: np.ndarray
                Angular frequencies [rad/s], shape (num,)
            waves: np.ndarray
                Mass weighted displacements in the contact layer of the source, sorted as its atoms, shape (3 * atoms,
                num)
            phase: np.ndarray
                Displacements one layer up are those of the layer times exp(i phase), shape (num,). At oblique incidence,
                without the phase exp(i k.shift) from the lateral shift of the layer
            direction: int
                1 for waves that travel up, -1 for down. Their group velocity has to have this sign
            wave_vector: np.ndarray
                In-plane wave vector k [1/angstrom], shape (2,). Normal incidence by default
        :returns
            transmission: np.ndarray
                Shape (num,)
        """

        side = 0 if direction > 0 else 1
        crystal = self.crystals[side]
        k = np.zeros((len(self.points[side]), 3))
        k[:, :2] = self.folds[side] + wave_vector
        # The crystal is continued without end behind the contact layer, whose atoms see the wave there as this
        behind = crystal.matrix(k, -direction)
        size = crystal.blocks.shape[1]
        incoming = []

        phases = np.exp(1j * self.points[side] @ k[:, :2].T) / np.sqrt(len(k))
        small = np.einsum('pf,pan->fan', phases.conj(), waves.reshape(len(k), size, -1))  # By fold
        pushed = np.einsum('fab,fbn->fan', behind, small)
        # crystal.matrix holds the lateral part of the step to the next layer, so only the phase along z is missing
        pushed = np.einsum('pf,fan->pan', phases, pushed).reshape(waves.shape) * np.exp(-1j * direction * phase)

        def drive(n, sigma):
            gamma = 1j * (sigma - sigma.conj().T)
            incoming.append((waves[:, n].conj() @ gamma @ waves[:, n]).real)
            return (pushed[:, n] - sigma @ waves[:, n])[:, None]

        solved = self._solve(np.asarray(wave_vector, dtype=float), np.asarray(frequency), direction, drive)
        out = [(u[:, 0].conj() @ gamma @ u[:, 0]).real for u, gamma in solved]

        return np.array(out) / np.array(incoming)

    def _between(self, wave_vector, omega2, sigmas):
        """Green's function between the atoms of both contact layers, in the order (lower, upper)"""
        onsite, onward = self._region(wave_vector)
        first, last = len(sigmas[0]), len(sigmas[1])
        blocks = [omega2 * np.eye(len(block)) - block for block in onsite]
        blocks[0][:first, :first] -= sigmas[0]
        blocks[-1][-last:, -last:] -= sigmas[1]
        # Eliminate one part after the other. What is left is the first contact layer and the current part
        rest = np.arange(first, len(blocks[0]))
        corner = blocks[0][:first, :first]
        if rest.size:
            solved = np.linalg.solve(blocks[0][np.ix_(rest, rest)], np.hstack([blocks[0][rest, :first],
                                                                               -onward[0].conj().T[rest]]))
            corner = corner - blocks[0][:first, rest] @ solved[:, :first]
            to_next = -onward[0].conj().T[:first] - blocks[0][:first, rest] @ solved[:, first:]
            from_first = -onward[0][:, :first] + onward[0][:, rest] @ solved[:, :first]
            current = blocks[1] + onward[0][:, rest] @ solved[:, first:]
        else:
            to_next, from_first, current = -onward[0].conj().T, -onward[0], blocks[1]
        for link, block in zip(onward[1:], blocks[2:]):
            solved = np.linalg.solve(current, np.hstack([from_first, -link.conj().T]))
            corner = corner - to_next @ solved[:, :first]
            following = -to_next @ solved[:, first:]
            from_first, to_next, current = link @ solved[:, :first], following, block + link @ solved[:, first:]
        green = np.linalg.inv(np.block([[corner, to_next], [from_first, current]]))
        kept = np.r_[np.arange(first), np.arange(len(green) - last, len(green))]

        return green[np.ix_(kept, kept)]

    def scattering(self, wave_vector: np.ndarray, omega: float) -> Scattering:

        """
        Every way in which phonons with one frequency can be scattered, wave by wave

        A wave comes in, the Green's function gives the displacements of both contact layers, and the energy current
        between a contact layer and the layer behind it picks out each outgoing wave: two waves that both solve the
        equations of the crystal have no current in common, unless they are the same. This gives the S matrix of
        Ong, arXiv:1809.10894, without the inverse of its matrices of eigenvectors.

        :arg
            wave_vector: np.ndarray
                In-plane wave vector in the Brillouin zone of the supercell [1/angstrom], shape (2,)
            omega: float
                Angular frequency [rad/s]
        """

        wave_vector = np.asarray(wave_vector, dtype=float)
        omega2 = (omega * (1 + 1j * self.loss)) ** 2
        found = [[crystal.waves(fold + wave_vector, omega) for fold in folds]
                 for crystal, folds in zip(self.crystals, self.folds)]
        if not any(len(waves[0]) for side in found for waves in side):
            none, empty = np.zeros(0, dtype=int), np.zeros((0, 3))
            return Scattering(np.zeros((0, 0), dtype=complex), none, none, empty, empty, empty, empty, [], [])
        sigmas, lists = [], []
        for side, (crystal, points) in enumerate(zip(self.crystals, self.points)):
            size, count, behind = crystal.blocks.shape[1], len(points), -1 if side == 0 else 1
            sigma, waves = np.zeros((2, size * count, size * count), dtype=complex), []
            for fold, modes in zip(self.folds[side], found[side]):
                plane = fold + wave_vector
                away, onsite = crystal.matrix([*plane, 0], behind), crystal.matrix([*plane, 0], 0)
                back = surface_green(onsite, away, omega2) @ away.conj().T  # Contact layer to the one behind it
                lateral = np.exp(1j * points @ plane) / np.sqrt(count)
                basis = np.einsum('p,ab->pab', lateral, np.eye(size)).reshape(-1, size)
                sigma += np.array([basis @ away @ back @ basis.conj().T, basis @ away @ basis.conj().T])
                for k, velocity, vector in zip(*modes):
                    step = np.exp(1j * behind * k[2] * crystal.thickness)
                    # Unit energy current: |v_z| / thickness times 2 omega
                    vector_1 = vector / np.sqrt(2e12 * omega * abs(velocity[2]) / crystal.thickness)
                    here = basis @ vector_1
                    # Column that drives the contact layer if the wave comes in, row that picks the wave if it goes out
                    push = basis @ (away @ (step * vector_1)) - basis @ (away @ (back @ vector_1))
                    pick = 1j * ((here.conj() @ basis) @ away @ back - (step * vector_1).conj() @ away.conj().T)
                    waves.append((k, velocity, vector, here, push, pick @ basis.conj().T))
            sigmas.append(sigma[0])
            lists.append(waves)

        first, total = len(sigmas[0]), len(sigmas[0]) + len(sigmas[1])
        green = self._between(wave_vector, omega2, sigmas)
        places = slice(0, first), slice(first, total)
        incoming = [(side, wave) for side in (0, 1) for wave in lists[side] if (wave[1][2] > 0) == (side == 0)]
        outgoing = [(side, wave) for side in (0, 1) for wave in lists[side] if (wave[1][2] > 0) == (side == 1)]
        push, here = np.zeros((2, total, len(incoming)), dtype=complex)
        pick = np.zeros((len(outgoing), total), dtype=complex)
        for n, (side, wave) in enumerate(incoming):
            here[places[side], n], push[places[side], n] = wave[3], wave[4]
        for n, (side, wave) in enumerate(outgoing):
            pick[n, places[side]] = wave[5]

        def collect(waves, item):
            return np.array([wave[item] for _, wave in waves]).reshape(-1, 3)

        return Scattering(pick @ (green @ push - here), np.array([side for side, _ in incoming], dtype=int),
                          np.array([side for side, _ in outgoing], dtype=int), collect(incoming, 0), collect(outgoing, 0),
                          collect(incoming, 1), collect(outgoing, 1), [wave[2] for _, wave in incoming],
                          [wave[2] for _, wave in outgoing])


def plane_mesh(supercell: np.ndarray, mesh: int):

    """
    Even mesh of in-plane wave vectors [1/angstrom] in the Brillouin zone, without those that time reversal makes equal

    :arg
        supercell: np.ndarray
            In-plane lattice vectors in rows [angstrom], shape (2, 2)
        mesh: int
            Number of wave vectors along each reciprocal vector. The mesh is shifted by half a step
    :returns
        points: np.ndarray
            Shape (num, 2)
        weights: np.ndarray
            Their sum is 1
    """

    fraction = (np.arange(mesh) + 0.5) / mesh
    grid = np.stack(np.meshgrid(fraction, fraction, indexing='ij'), -1).reshape(-1, 2)
    index = np.arange(mesh ** 2)
    kept = index <= index[::-1]  # The point 1 - x is the last one but as many
    weights = np.where(index == index[::-1], 1, 2)[kept] / mesh ** 2

    return grid[kept] @ (2 * np.pi * np.linalg.inv(supercell).T), weights


def landauer_conductance(omega: np.ndarray, transmission: np.ndarray, area: float, temperature: np.ndarray,
                         classical: bool = False):

    """
    Thermal conductance from the Landauer formula

    h = 1 / (2 pi A) integral hbar omega (dn/dT) T(omega) d omega, with the Bose-Einstein occupation n and the sum T of
    the transmission of all modes that arrive at the area A, averaged over the in-plane wave vectors.

    This conductance is the heat flux over the difference of the temperatures of the phonons that the two crystals
    emit towards the interface. A perfect crystal has a finite value too, see interface_resistance().

    :arg
        omega: np.ndarray
            Evenly spaced angular frequencies [rad/s]
        transmission: np.ndarray
            Shape (len(omega),) or (..., len(omega))
        area: float
            Area of the supercell [angstrom^2]
        temperature: np.ndarray
            Temperature [K]
        classical: bool
            Give all modes the energy kB T, as molecular dynamics does
    :returns
        conductance: np.ndarray
            [W/m^2/K], shape (..., len(temperature)) or (...) for a single temperature
    """

    temperature = np.asarray(temperature, dtype=float)
    x = HBAR * np.asarray(omega) / (BOLTZMANN * temperature[..., None])
    if classical:
        heat = np.full(x.shape, BOLTZMANN)
    else:
        half = np.clip(x / 2, 1e-9, 300)
        heat = BOLTZMANN * (half / np.sinh(half)) ** 2  # hbar omega dn/dT [J/K]
    step = omega[1] - omega[0]

    return np.asarray(transmission) @ (heat * step).T / (2 * np.pi * area * 1e-20)


def interface_resistance(conductance, lower, upper):

    """
    Resistance of the interface alone [m^2 K/W], from equilibrium temperatures on both sides

    The Landauer conductance counts the resistance that every crystal has to a flow of phonons from one reservoir to
    another, half of it for each side. It is taken off here, so the result is 0 for a perfect crystal: 1 / h - (1 /
    h_lower + 1 / h_upper) / 2, with the conductance of the interface and of both perfect crystals [W/m^2/K].
    """

    return 1 / np.asarray(conductance) - (1 / np.asarray(lower) + 1 / np.asarray(upper)) / 2


def normal_packet(frequency: np.ndarray, polarization: np.ndarray, wave_vector: np.ndarray, heights: np.ndarray,
                  sublattice: np.ndarray, masses: np.ndarray, center: float, sigma: float, start: float,
                  direction: int = 1, max_displacement: float = 2e-4):

    """
    Displacements and velocities of a packet of one band at normal incidence, see interfacephonons.transmission.layer_packet

    :arg
        frequency, polarization, wave_vector: np.ndarray
            One band from normal_bands, shapes (num_qpoints,), (2, 3, num_qpoints) and (num_qpoints,)
        heights, sublattice, masses: np.ndarray
            z [angstrom], sublattice (0 or 1) and mass [g/mol] of each atom of the crystal
        center, sigma: float
            Center and width of the Gaussian [1/angstrom]
        start: float
            Position of the packet along z [angstrom]
        direction: int
            1 for a packet that travels up, -1 for down
        max_displacement: float
            Largest displacement of an atom [angstrom]
    :returns
        displacements, velocities: np.ndarray
            [angstrom] and [angstrom/ps], shape (num_atoms, 3)
    """

    period = 2 * np.pi / (wave_vector[1] - wave_vector[0])
    if period < np.ptp(heights):
        raise ValueError(f"the packet repeats itself after {period:.0f} angstrom. Use more wave vectors")

    sign = direction * np.sign(np.gradient(frequency, wave_vector))  # Of the wave vector along z
    waves = np.where(sign > 0, polarization, polarization.conj())
    waves = waves * np.exp(-(wave_vector - center) ** 2 / (2 * sigma ** 2))
    planes, where = np.unique(np.round(np.asarray(heights) - start, 4), return_inverse=True)
    phase = np.exp(1j * np.outer(sign * wave_vector, planes))
    displacements, velocities = (np.real(np.einsum('scq,qp->psc', part, phase))[where, sublattice]
                                 for part in (waves, -1j * frequency * 1e-12 * waves))
    weight = np.sqrt(np.asarray(masses, dtype=float))[:, None]
    displacements, velocities = displacements / weight, velocities / weight
    scale = max_displacement / np.abs(displacements).max()

    return scale * displacements, scale * velocities


def crystal_mode_energy(displacements: np.ndarray, velocities: np.ndarray, masses: np.ndarray, crystal: Crystal,
                        points: np.ndarray, folds: np.ndarray, thickness: float, padding: int = 4):

    """
    Energy of a crystal beside the interface in each of its phonon modes, for all directions of travel

    The amplitude of a mode comes from displacements and velocities together, as in interfacephonons.transmission.mode_energy, for
    every wave vector that fits the supercell. So it also finds the waves that an interface without the periods of the
    crystal scatters to other angles.

    :arg
        displacements, velocities: np.ndarray
            From the equilibrium positions [angstrom] and [angstrom/ps], sorted by layer, then cell, then site, shape
            (num_atoms, 3)
        masses: np.ndarray
            Masses of the sites of a cell [g/mol]
        crystal: Crystal
            Its cells hold one layer
        points: np.ndarray
            In-plane lattice points of the cells [angstrom], shape (num_layers, num_cells, 2)
        folds: np.ndarray
            In-plane wave vectors [1/angstrom], see Interface.folds, shape (num_cells, 2)
        thickness: float
            Thickness of a layer [angstrom]
        padding: int
            The wave vectors along z are this many times closer to each other than the height of the crystal asks for
    :returns
        omega: np.ndarray
            Angular frequency of each mode [rad/s], shape (num_modes,)
        speed: np.ndarray
            Group velocity along z [angstrom/ps]
        energy: np.ndarray
            Kinetic plus potential energy [eV]. The sum is the energy of all atoms
    """

    layers, cells = points.shape[:2]
    weight = np.sqrt(np.repeat(masses, 3))
    state = np.stack([np.reshape(x, (layers, cells, -1)) * weight for x in (displacements, velocities)])
    count = layers * padding
    k = np.zeros((count, 3))
    k[:, 2] = 2 * np.pi * np.arange(count) / (count * thickness)
    result = []
    for fold in folds:
        phase = np.exp(-1j * points @ fold)
        transform = np.fft.fft(np.einsum('lc,xlca->xla', phase, state), n=count, axis=1) / np.sqrt(count * cells)
        k[:, :2] = fold
        value, vector = np.linalg.eigh(crystal.matrix(k))
        omega = np.sqrt(np.clip(value, 0, None))
        slope = 1j * thickness * (crystal.matrix(k, 1) - crystal.matrix(k, -1))
        speed = np.einsum('kam,kab,kbm->km', vector.conj(), slope, vector, optimize=True).real
        speed = 1e-12 * np.divide(speed, 2 * omega, out=np.zeros_like(speed), where=omega > 0)
        amplitude = np.einsum('kam,xka->xkm', vector.conj(), transform)
        energy = np.abs(omega * 1e-12 * amplitude[0] + 1j * amplitude[1]) ** 2 / 2
        result.append(np.stack([omega, speed, energy * EV]).reshape(3, -1))

    return np.concatenate(result, axis=1)


def smooth_spectrum(omega: np.ndarray, mode_omega: np.ndarray, energy: np.ndarray, width: float):

    """
    Energy per angular frequency [eV s] at omega [rad/s], with a Gaussian of the standard deviation width [rad/s] for
    each mode. To compare a known transmission with the ratio of two spectra, smooth it with the same energies.
    """

    used = energy > 1e-9 * energy.max()
    distance = (np.asarray(omega)[:, None] - mode_omega[used]) / width

    return np.exp(-distance ** 2 / 2) @ energy[used] / (np.sqrt(2 * np.pi) * width)
