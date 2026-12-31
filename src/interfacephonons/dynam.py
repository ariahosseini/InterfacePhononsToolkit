"""
A collection of methods to generate phonon wave-packets

Units: the mass weighted hessian is the derivative of the force over mass [1/s^2], so its eigenvalues are -omega^2 and
every frequency is an angular frequency [rad/s]. Lengths (positions, lattice parameter) are in angstrom, and wave
vectors and the broadening factor sigma are in 1/angstrom. The amplitude has the unit of displacement times wave vector.
Times are in seconds and velocities in angstrom/ps, as LAMMPS expects them in "metal" units.

Sign convention: a wave is Re[e(q) exp(i (q.r - omega t))], with r the lattice point of the unit cell and e(q) the
eigenvector of the dynamical matrix D(q) = sum_l H(l, 0) exp(-i q.r_l). It travels towards +q.
"""

import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment


def _load_hessian(path):

    """
    Read a mass weighted hessian [1/s^2] and average its two triangles
    """

    hessian = np.loadtxt(path)

    return (hessian + hessian.T) / 2


def vibrational_density_state(path_to_mass_weighted_hessian: str, eps_o: float = 3e12, nq: int = 2e4):

    """
    Compute the vibrational density of state from hessian matrix

    :arg
        path_to_mass_weighted_hessian: str
               Point to the mass weighted hessian file
        eps_o: float
            The bandwidth [rad/s] — small eps leads to noisy vDoS and large eps leads to unrealistic vDoS
        nq: int
            Sampling grid size
    :returns
        hessian_matrix: np.ndarray
            Hessian matrix
        frq: np.ndarray
            Frequency [rad/sec]
        density_state: np.ndarray
            Vibrational density of state of the whole simulation box [modes/(rad/s)]. Its integral over all
            frequencies is the number of modes (3 x number of atoms), whatever the sampling grid
        omg: np.ndarray
            Frequency sampling of "density_state" [rad/s]
    """

    hessian_matrix = _load_hessian(path_to_mass_weighted_hessian)
    egn_value, egn_vector = np.linalg.eigh(hessian_matrix)  # Note that egn_value is negative
    egn_value = np.where(egn_value < 0, egn_value, 0.0)  # Get rid of unstable modes
    _frq = np.sqrt(-1 * egn_value)  # Frequency of Hessian matrix
    frq = np.sort(_frq)[np.newaxis]
    omg = np.linspace(np.min(frq), np.max(frq), int(nq))[np.newaxis]  # Sampling the frequency
    density_state = np.sum(1 / np.sqrt(np.pi) / eps_o * np.exp(-1 * np.power(omg.T - frq, 2) / eps_o / eps_o),
                           axis=1)[np.newaxis]  # Density of states, one unit-area Gaussian per mode

    return hessian_matrix, frq, density_state, omg


def atoms_position(path_to_atoms_positions: str, num_atoms: int, num_atoms_unit_cell: int,
                   reference_unit_cell: int, skip_lines: int = 16):

    """
    Returns the position of atoms, lattice points and positional vectors respect to a reference lattice
    point. Note that atoms are sort by their index.

    :arg
        path_to_atoms_positions: str
                Point to the data file
        num_atoms: int
                Number of atoms
        num_atoms_unit_cell: int
                Number of atoms per unitcell
        reference_unit_cell: int
                The index of the unit cell that is set as the origin, counted from 1
    :returns
        position_atoms: np.ndarray
                Atoms' position, [index, atom type, x, y, z]
        lattice_points: np.ndarray
                Lattice point
        lattice_points_vectors: np.ndarray
                Positional vector from origin to the unit cells,
    """

    if not 1 <= reference_unit_cell <= num_atoms // num_atoms_unit_cell:
        raise ValueError(f"unit cell {reference_unit_cell} is not in 1 to {num_atoms // num_atoms_unit_cell}")

    position = np.loadtxt(path_to_atoms_positions, skiprows=skip_lines, max_rows=num_atoms)

    position_atoms = position[np.argsort(position[:, 0])]
    lattice_points = position_atoms[::num_atoms_unit_cell, 2:5]
    lattice_points_vectors = lattice_points - lattice_points[reference_unit_cell - 1, :][np.newaxis]

    return position_atoms, lattice_points, lattice_points_vectors


def qpoints(num_qpoints: int, lattice_parameter: float, BZ_path: list) -> np.ndarray:

    """
    This function samples the BZ path

    :arg
        num_qpoints: int
            Sampling size
        lattice_parameter: float
            Lattice parameter
        BZ_path: list
            A list of (1, 3) of 1s or 0s — 1 is True and 0 is False
    :returns
        points: np.ndarray
            Wave-vectors along BZ_path
    """

    points = np.array(BZ_path)[np.newaxis].T * np.linspace(0, 2 * np.pi / lattice_parameter, num_qpoints)[np.newaxis]

    return points


def _structure(path_to_atoms_positions, num_atoms, num_atoms_unit_cell, reference_unit_cell, skip_lines):

    """
    Atoms sorted by id, the lattice points relative to the reference cell, and the basis [angstrom]
    """

    atoms, points, vectors = atoms_position(path_to_atoms_positions=path_to_atoms_positions, num_atoms=num_atoms,
                                            num_atoms_unit_cell=num_atoms_unit_cell,
                                            reference_unit_cell=reference_unit_cell, skip_lines=skip_lines)
    first = (reference_unit_cell - 1) * num_atoms_unit_cell
    basis = atoms[first:first + num_atoms_unit_cell, 2:5] - points[reference_unit_cell - 1]

    return atoms, vectors, basis


def _force_blocks(path_to_mass_weighted_hessian, num_cells, num_atoms_unit_cell, central_unit_cell):

    """
    Blocks H(l, 0) of the hessian [1/s^2] between every unit cell l and the central one, shape (num_cells, size, size)
    """

    size = 3 * num_atoms_unit_cell
    hessian = _load_hessian(path_to_mass_weighted_hessian)
    if hessian.shape != (size * num_cells,) * 2:
        raise ValueError(f"{num_cells} cells of {num_atoms_unit_cell} atoms do not fit a hessian of shape "
                         f"{hessian.shape}")

    return hessian[:, size * (central_unit_cell - 1):size * central_unit_cell].reshape(-1, size, size)


def _bloch_modes(blocks, vectors, points):

    """
    Eigenvalues omega^2 [1/s^2], ascending, shape (num_qpoints, modes), and eigenvectors, shape (num_qpoints, 3 *
    num_atoms_unit_cell, modes), of the dynamical matrix D(q) = sum_l H(l, 0) exp(-i q.r_l) at the wave vectors points
    """

    dynam = np.einsum('lq,lij->qij', np.exp(-1j * vectors @ points), blocks)

    return np.linalg.eigh(-(dynam + dynam.conj().transpose(0, 2, 1)) / 2)


def dynamical_matrix(path_to_mass_weighted_hessian: str, path_to_atoms_positions: str,
                     num_atoms: int, num_atoms_unit_cell: int, central_unit_cell: int,
                     lattice_parameter: float, BZ_path: list = None, skip_lines: int = 16,
                     num_qpoints: int = 1000):

    """
    A method to calculate vibrational eigenvectors and frequencies from dynamical matrix

    The modes are in ascending order of frequency at every wave vector, so a column changes from one band to another
    where bands cross. phonon_bands() returns the same modes with one band per index.

    :arg
        path_to_mass_weighted_hessian: str
               Point to the mass weighted hessian file
        path_to_atoms_positions: str
               Point to the data file in LAMMPS format
        num_atoms: int
               Number of atoms
        num_atoms_unit_cell: int
                Number of atoms per unitcell
        central_unit_cell: int
                The index of the unitcell that is considered as the origin (0, 0, 0), counted from 1.
                It has to be at the center, so the number of cells along each side should be an odd number
        lattice_parameter: float
                Lattice parameter [angstrom]
        BZ_path: list
                A 1 by 3 list of [1s or 0s], where 1 is true and 0 is false
        num_qpoints: int
            Sampling size
    :returns
        eig_vector: np.ndarray
            Eigenvectors in columns, shape (num_qpoints * 3 * num_atoms_unit_cell, 3 * num_atoms_unit_cell)
        frequency: np.ndarray
            Frequency [rad/sec], ascending, shape (num_qpoints, 3 * num_atoms_unit_cell)
        points: np.ndarray
            BZ path sampling [1/angstrom]
    """

    points = qpoints(num_qpoints=num_qpoints, lattice_parameter=lattice_parameter, BZ_path=BZ_path or [0, 0, 1])
    _, vectors, _ = _structure(path_to_atoms_positions, num_atoms, num_atoms_unit_cell, central_unit_cell, skip_lines)
    blocks = _force_blocks(path_to_mass_weighted_hessian, len(vectors), num_atoms_unit_cell, central_unit_cell)
    eig_value, eig_vector = _bloch_modes(blocks, vectors, points)

    return eig_vector.reshape(-1, 3 * num_atoms_unit_cell), np.sqrt(np.abs(eig_value)), points


def brillouin_zone_modes(path_to_mass_weighted_hessian: str, path_to_atoms_positions: str, num_atoms: int,
                         num_atoms_unit_cell: int, central_unit_cell: int, lattice_vectors: np.ndarray,
                         mesh: int = 24, normal: list = None, skip_lines: int = 16):

    """
    Frequencies and group velocities of all phonon modes on an even mesh over the whole Brillouin zone

    The group velocity is the derivative of omega by the wave vector, v = -e^H (dD/dq) e / (2 omega) (Hellmann-Feynman),
    with D and e of the module's sign convention. The hessian of a small box is enough as long as the forces do not
    reach further than half of the box.

    :arg
        path_to_mass_weighted_hessian, path_to_atoms_positions, num_atoms, num_atoms_unit_cell, central_unit_cell,
        skip_lines: see dynamical_matrix
        lattice_vectors: np.ndarray
            Primitive vectors of the unit cell in rows [angstrom], shape (3, 3)
        mesh: int
            Number of wave vectors along each reciprocal vector. The mesh is shifted by half a step, so it leaves out q = 0
        normal: list
            Direction along which branches that cross are told apart, for models that sort the modes by the sign of
            the velocity along it, such as the diffuse mismatch model. Default: [0, 0, 1]
    :returns
        frequency: np.ndarray
            Angular frequency [rad/s], shape (mesh^3, 3 * num_atoms_unit_cell)
        velocity: np.ndarray
            Group velocity [m/s], shape (mesh^3, 3 * num_atoms_unit_cell, 3)
        volume: float
            Volume of the unit cell [m^3]. Each mode counts for 1 / (mesh^3 * volume) modes per volume of the crystal
    """

    _, vectors, _ = _structure(path_to_atoms_positions, num_atoms, num_atoms_unit_cell, central_unit_cell, skip_lines)
    lattice_vectors = np.asarray(lattice_vectors, dtype=float)
    cells = vectors @ np.linalg.inv(lattice_vectors)
    if np.abs(cells - np.round(cells)).max() > 0.01:
        raise ValueError("the unit cells in the data file are not at the points of the lattice")

    fraction = (np.arange(mesh) + 0.5) / mesh
    points = np.stack(np.meshgrid(fraction, fraction, fraction, indexing='ij')).reshape(3, -1)
    points = 2 * np.pi * np.linalg.inv(lattice_vectors) @ points

    # Where branches touch, any mixture of them is an eigenvector. A tiny step along the normal picks the mixtures that
    # are branches along the normal, which is the choice that gives each one its own velocity
    normal = np.array([0, 0, 1] if normal is None else normal, dtype=float)
    step = 1e-6 * np.linalg.norm(points, axis=0).max()
    points = points + step * (normal / np.linalg.norm(normal))[:, np.newaxis]

    blocks = _force_blocks(path_to_mass_weighted_hessian, len(vectors), num_atoms_unit_cell, central_unit_cell)
    eig_value, eig_vector = _bloch_modes(blocks, vectors, points)
    frequency = np.sqrt(np.clip(eig_value, 0, None))

    phase = np.exp(-1j * vectors @ points)
    velocity = np.empty(frequency.shape + (3,))
    for axis in range(3):
        slope = np.einsum('lq,lij->qij', -1j * vectors[:, axis, np.newaxis] * phase, blocks)
        slope = -(slope + slope.conj().transpose(0, 2, 1)) / 2  # Derivative of omega^2, as a matrix [angstrom/s^2]
        velocity[..., axis] = np.einsum('qim,qij,qjm->qm', eig_vector.conj(), slope, eig_vector, optimize=True).real
    velocity = 1e-10 * np.divide(velocity, 2 * frequency[..., np.newaxis], out=np.zeros_like(velocity),
                                 where=frequency[..., np.newaxis] > 0)

    return frequency, velocity, 1e-30 * abs(np.linalg.det(lattice_vectors))


def _polarizations(direction):

    """
    Unit vectors of the two transverse polarizations and the longitudinal one, in rows, for waves along direction

    The first transverse one is the Cartesian axis closest to perpendicular to the direction, made perpendicular.
    For [0, 0, 1] the rows are x, y, z.
    """

    longitudinal = np.asarray(direction, dtype=float)
    longitudinal = longitudinal / np.linalg.norm(longitudinal)
    axis = np.eye(3)[np.argmin(np.abs(longitudinal))]
    transverse = axis - (axis @ longitudinal) * longitudinal
    transverse /= np.linalg.norm(transverse)

    return np.array([transverse, np.cross(longitudinal, transverse), longitudinal])


def _clusters(eig_value, tolerance):

    """
    Number the groups of modes, in ascending order, whose eigenvalues are closer to each other than tolerance
    """

    return np.concatenate([[0], np.cumsum(np.diff(eig_value) > tolerance)])


def _reference_basis(eig_vector, cluster, references):

    """
    Replace the arbitrary phase of each eigenvector, and the arbitrary mixture in each degenerate cluster, by a fixed one

    The first vector of a cluster is the projection on the cluster of the first reference that is well represented in
    it, the next one is orthogonal to it, and so on.
    """

    basis = np.empty_like(eig_vector)
    for number in range(cluster[-1] + 1):
        members = np.flatnonzero(cluster == number)
        rest = eig_vector[:, members]
        for member in members:
            overlap = rest.conj().T @ references.T  # (modes, references)
            weight = np.sum(np.abs(overlap) ** 2, axis=0)
            chosen = overlap[:, np.argmax(weight > weight.max() / 2)]
            chosen = chosen / np.linalg.norm(chosen)
            basis[:, member] = rest @ chosen
            rest = rest @ np.linalg.svd(chosen.conj()[np.newaxis])[2][1:].conj().T  # What is orthogonal to it

    return basis


def _step(before, eig_value, eig_vector, tolerance):

    """
    Carry the bands on to the next wave vector. "before" and the result hold eigenvalues, vectors and clusters by band

    Each band goes to the cluster that holds most of its vector and becomes its projection on that cluster. The second
    result is False if the wave vectors are too far apart to tell where the bands go: a band changes by much, or two
    bands swap their order without a wave vector at which they meet.
    """

    _, vectors, old = before
    cluster = _clusters(eig_value, tolerance)
    overlap = eig_vector.conj().T @ vectors  # (mode, band)
    weight = np.array([np.sum(np.abs(overlap[cluster == number]) ** 2, axis=0) for number in range(cluster[-1] + 1)])
    mode, band = linear_sum_assignment(weight[cluster], maximize=True)
    new = np.empty_like(cluster)
    new[band] = cluster[mode]

    order = np.sign(old[:, np.newaxis] - old) * np.sign(new[:, np.newaxis] - new)
    clear = weight[new, np.arange(len(new))].min() > 0.9 and order.min() >= 0

    values, moved = np.empty_like(eig_value), np.empty_like(vectors)
    for number in range(cluster[-1] + 1):
        bands, modes = np.flatnonzero(new == number), np.flatnonzero(cluster == number)
        left, _, right = np.linalg.svd(overlap[np.ix_(modes, bands)])
        rotation = left @ right  # The unitary matrix closest to the overlap: no turn beyond what the cluster does
        moved[:, bands] = eig_vector[:, modes] @ rotation
        values[bands] = np.abs(rotation.T) ** 2 @ eig_value[modes]

    return (values, moved, new), clear


def _follow_bands(solve, path, origin, references, tolerance):

    """
    Eigenvalues and eigenvectors along a path, with one index per band

    A dynamical matrix that depends analytically on one parameter has eigenvalues and eigenvectors that are analytic
    too, also where they are degenerate (F. Rellich, Math. Ann. 113, 600 (1937)). So bands either coincide on the whole
    path or meet at single points, where each one goes straight on. They are followed from the point of the path with
    the fewest degeneracies in both directions. A step that is not clear is halved until it is.

    :arg
        solve: callable
            Returns the eigenvalues, ascending, shape (points, modes), and eigenvectors, shape (points, components,
            modes), at an array of positions on the path
        path: np.ndarray
            Positions on the path, ascending
        origin: int
            Index of the position at which "references" apply
        references: np.ndarray
            Vectors in rows that fix the phases and the mixture of bands that coincide, see _reference_basis
        tolerance: float
            Eigenvalues closer than this count as degenerate
    :returns
        Eigenvalues, shape (points, bands), eigenvectors, shape (points, components, bands), and the number of the
        cluster, in ascending order, that each band belongs to, shape (points, bands)
    """

    eig_value, eig_vector = solve(path)
    gaps = np.diff(eig_value, axis=1)
    apart = gaps > tolerance
    score = np.where(apart, gaps, np.inf).min(axis=1, initial=np.inf)
    start = max(range(len(path)), key=lambda i: (apart[i].sum(), score[i]))
    cluster = _clusters(eig_value[start], tolerance)
    first = (eig_value[start], eig_vector[start], cluster)

    result = [None] * len(path)
    result[start] = first
    smallest = 1e-9 * (path[-1] - path[0])
    for direction in (1, -1):
        state, here = first, path[start]
        for i in range(start + direction, len(path) if direction == 1 else -1, direction):
            todo = [(path[i], eig_value[i], eig_vector[i])]
            while todo:
                there, value, vector = todo[-1]
                new, clear = _step(state, value, vector, tolerance)
                if not clear and abs(there - here) > smallest:
                    middle = (here + there) / 2
                    value, vector = solve(np.array([middle]))
                    todo.append((middle, value[0], vector[0]))
                    continue
                if not clear:
                    warnings.warn(f"the bands at {there:.6g} of the path come so close to the tolerance that it is "
                                  "not clear if they cross. Change the tolerance", RuntimeWarning, stacklevel=3)
                state, here = new, there
                todo.pop()
            result[i] = state

    eig_value, eig_vector, clusters = (np.array(part) for part in zip(*result))
    basis = _reference_basis(eig_vector[origin], cluster, references)
    rotation = eig_vector[origin].conj().T @ basis  # Among bands that coincide, so it is the same on the whole path

    return eig_value @ np.abs(rotation) ** 2, eig_vector @ rotation, clusters


def _named_bands(blocks, vectors, basis, end, num_qpoints, tolerance):

    """
    Frequencies and eigenvectors of phonon_bands() at num_qpoints wave vectors from 0 to "end" [1/angstrom]

    blocks are those of _force_blocks, vectors the lattice points of their cells and basis the atoms of one cell
    """

    end = end[:, np.newaxis]
    num_atoms_unit_cell = len(basis)

    def basis_phase(path):  # Of a plane wave at the atoms of the cell, shape (path, components, 1)
        return np.repeat(np.exp(1j * basis @ (end * path)), 3, axis=0).T[:, :, np.newaxis]

    def solve(path):  # Without the phase of the plane wave, the vectors change as little as possible with q
        eig_value, eig_vector = _bloch_modes(blocks, vectors, end * path)
        return eig_value, eig_vector * basis_phase(path).conj()

    # Motion of the whole cell, then of its atoms one by one, along the two transverse axes and the path
    axes = _polarizations(end[:, 0])
    whole = np.tile(axes, num_atoms_unit_cell) / np.sqrt(num_atoms_unit_cell)
    references = np.vstack([whole, np.kron(np.eye(num_atoms_unit_cell), axes)])

    # At least 100 steps, so that no pair of crossings is stepped over. The modes get their names at 2 % of the path
    wanted = np.linspace(0, 1, num_qpoints)
    path = np.union1d(wanted, np.linspace(0, 1, 101))
    largest = np.abs(solve(np.linspace(0, 1, 11))[0]).max()
    name = np.searchsorted(path, 0.02)
    eig_value, eig_vector, cluster = _follow_bands(solve, path, name, references, tolerance * largest)
    _, acoustic = linear_sum_assignment(np.abs(whole @ eig_vector[name]) ** 2, maximize=True)
    optical = [band for band in np.argsort(cluster[name], kind='stable') if band not in acoustic]
    bands = np.concatenate([acoustic, optical]).astype(int)

    kept = np.searchsorted(path, wanted)
    eig_vector = eig_vector[kept] * basis_phase(wanted)

    return np.sqrt(np.abs(eig_value[kept][:, bands].T)), eig_vector[:, :, bands].transpose(2, 1, 0)


def phonon_bands(path_to_mass_weighted_hessian: str, path_to_atoms_positions: str, num_atoms: int,
                 num_atoms_unit_cell: int, central_unit_cell: int, lattice_parameter: float, BZ_path: list = None,
                 skip_lines: int = 16, num_qpoints: int = 1000, tolerance: float = 1e-6):

    """
    Frequencies and eigenvectors along a path, with one index per phonon band, also where bands cross

    dynamical_matrix() sorts the modes by frequency, so its columns change from one band to another at a crossing. Here
    the eigenvectors decide which mode carries a band on. At a crossing each band keeps its eigenvector and goes
    straight on. At an avoided crossing, where the eigenvectors turn into each other and a gap stays open, each band
    stays on its side of the gap. The result does not depend on the sampling of the path. See _follow_bands.

    Eigenvectors are continuous in q, including their phase, which is what a sum over q such as a wavepacket needs.
    Bands that coincide on the whole path, such as the transverse ones along [001] of a cubic crystal, are given as
    motion along the two transverse axes.

    :arg
        path_to_mass_weighted_hessian, path_to_atoms_positions, num_atoms, num_atoms_unit_cell, central_unit_cell,
        lattice_parameter, BZ_path, skip_lines, num_qpoints: see dynamical_matrix
        tolerance: float
            Bands with a smaller difference in omega^2 than this fraction of the largest omega^2 count as degenerate.
            It has to be above the noise of the hessian, which opens small gaps at true crossings
    :returns
        frequency: np.ndarray
            Frequency [rad/sec], shape (3 * num_atoms_unit_cell, num_qpoints). Close to q = 0, index 0 and 1 are the
            transverse acoustic modes (polarized along x and y for a path along z), 2 is the longitudinal acoustic
            mode, and the optical modes follow in ascending order
        eig_vector: np.ndarray
            Unit eigenvectors, shape (3 * num_atoms_unit_cell, 3 * num_atoms_unit_cell, num_qpoints), as [band,
            component, wave vector]
        points: np.ndarray
            BZ path sampling [1/angstrom]
    """

    BZ_path = BZ_path or [0, 0, 1]
    points = qpoints(num_qpoints=num_qpoints, lattice_parameter=lattice_parameter, BZ_path=BZ_path)
    end = 2 * np.pi / lattice_parameter * np.asarray(BZ_path, dtype=float)
    _, vectors, basis = _structure(path_to_atoms_positions, num_atoms, num_atoms_unit_cell, central_unit_cell,
                                   skip_lines)
    blocks = _force_blocks(path_to_mass_weighted_hessian, len(vectors), num_atoms_unit_cell, central_unit_cell)

    return *_named_bands(blocks, vectors, basis, end, num_qpoints, tolerance), points


def acoustic_phonon(path_to_mass_weighted_hessian: str, path_to_atoms_positions: str, num_atoms: int,
                    num_atoms_unit_cell: int, central_unit_cell: int, lattice_parameter: float, BZ_path: list = None,
                    skip_lines: int = 16, num_qpoints: int = 1000):

    """
    This function returns transverse and longitudinal eigen modes from dynamical matrix

    These are the first three bands of phonon_bands(), followed through crossings with other bands. In a direction
    without purely transverse or longitudinal modes, the names tell which one the mode is closest to at small q.

    :arg
        path_to_mass_weighted_hessian: str
               Point to the mass weighted hessian file
        path_to_atoms_positions: str
               Point to the data file in LAMMPS format
        num_atoms: int
               Number of atoms
        num_atoms_unit_cell: int
                Number of atoms per unitcell
        central_unit_cell: int
                The index of the unitcell that is considered as the origin (0, 0, 0), counted from 1.
                It has to be at the center, so the number of cells along each side should be an odd number
        lattice_parameter: float
                Lattice parameter [angstrom]
        BZ_path: list
                A 1 by 3 list of [1s or 0s], where 1 is true and 0 is false
        num_qpoints: int
            Sampling size
    :returns
        frequency: np.ndarray
            Frequency [rad/sec], shape (3, num_qpoints). Index 0 and 1 are the transverse modes (polarized along x and
            y for a path along z) and 2 is the longitudinal mode
        eig_vector: np.ndarray
            Unit eigenvectors, shape (3, 3 * num_atoms_unit_cell, num_qpoints)
        points: np.ndarray
            BZ path sampling [1/angstrom]
    """

    frequency, eig_vector, points = phonon_bands(
        path_to_mass_weighted_hessian=path_to_mass_weighted_hessian, path_to_atoms_positions=path_to_atoms_positions,
        num_atoms=num_atoms, num_atoms_unit_cell=num_atoms_unit_cell, central_unit_cell=central_unit_cell,
        lattice_parameter=lattice_parameter, BZ_path=BZ_path, skip_lines=skip_lines, num_qpoints=num_qpoints)

    return frequency[:3], eig_vector[:3], points


def gaussian_distribution(amplitude: float, sigma: float, wave_number_idx: int, num_qpoints: int,
                          lattice_parameter: float, BZ_path: list = None):

    """
    This function finds the Gaussian distribution around given wave vector "wave_number_idx"
    with standard deviation of "sigma" and amplitude of "amplitude".

    This is the weight in Phys. Rev. B 102, 205405, Eq. 2, with a minus sign in the exponent. The minus sign is missing
    in the paper, where the weight would grow without bound away from the center.

    :arg
        amplitude: float
            Amplitude of the Gaussian distribution [angstrom * 1/angstrom]
        sigma: float
            Broadening factor [1/angstrom]
        wave_number_idx: int
            Gaussian mean value
        num_qpoints: int
            Sampling size
        lattice_parameter: float
            Lattice parameter
        BZ_path: list
            A 1 by 3 list of [1s or 0s], where 1 is true and 0 is false
    :returns
        gaussian: np.ndarray
            Gaussian distribution
        points_norm: np.ndarray
            Wave vectors
    """

    if BZ_path is None:
        BZ_path = [0, 0, 1]

    points = qpoints(num_qpoints=num_qpoints, lattice_parameter=lattice_parameter, BZ_path=BZ_path)
    points_norm = np.linalg.norm(points, axis=0)
    expected_value = points_norm[wave_number_idx]
    gaussian = amplitude * (1.0 / np.sqrt(2 * np.pi) / sigma) * np.exp(
        -1.0 * np.power(((points_norm - expected_value) / np.sqrt(2) / sigma), 2))

    return gaussian[np.newaxis], points_norm[np.newaxis]


def _superpose(wave_sum, vectors, points):

    """
    Re[sum_q wave_sum(q) exp(i q.r)] on the lattice points in vectors, shape (3, num_atoms)
    """

    total = np.zeros((len(vectors), len(wave_sum)))
    used = np.flatnonzero(np.abs(wave_sum).max(axis=0) > 0)
    for few in np.array_split(used, len(used) // 32 + 1):  # In pieces, to keep the memory small
        total += np.real(np.exp(1j * vectors @ points[:, few]) @ wave_sum[:, few].T)

    return total.reshape(-1, 3).T


def _build(path_to_mass_weighted_hessian, path_to_atoms_positions, num_atoms, num_atoms_unit_cell, central_unit_cell,
           amplitude, lattice_parameter, frq_mode, idx_ko, sigma, replication, time, BZ_path, origin_unit_cell,
           skip_lines, num_qpoints, box_length, single):

    """
    Displacements [angstrom] and velocities [angstrom/ps] of a single wave or of a wavepacket
    """

    if frq_mode not in range(3 * num_atoms_unit_cell):
        raise ValueError(f"frq_mode is 0 or 1 (transverse), 2 (longitudinal) or an optical band up to "
                         f"{3 * num_atoms_unit_cell - 1}, not {frq_mode}")
    num_cell = int(np.prod(replication))
    if num_cell * num_atoms_unit_cell != num_atoms[1]:
        raise ValueError(f"{num_cell} cells of {num_atoms_unit_cell} atoms do not hold {num_atoms[1]} atoms")

    BZ_path = BZ_path or [0, 0, 1]
    skip_lines = skip_lines or [9, 9]
    if box_length is not None:
        # The wave vectors 2 pi n / box_length up to 2 pi / lattice_parameter, written as a grid of qpoints()
        path_norm = np.linalg.norm(BZ_path)
        num_qpoints = int(box_length * path_norm / lattice_parameter) + 1
        lattice_parameter = box_length * path_norm / (num_qpoints - 1)

    frequency, eig_vector, points = phonon_bands(
        path_to_mass_weighted_hessian=path_to_mass_weighted_hessian,
        path_to_atoms_positions=path_to_atoms_positions[0], num_atoms=num_atoms[0],
        num_atoms_unit_cell=num_atoms_unit_cell, central_unit_cell=central_unit_cell,
        lattice_parameter=lattice_parameter, BZ_path=BZ_path, skip_lines=skip_lines[0], num_qpoints=num_qpoints)
    gaussian, _ = gaussian_distribution(amplitude=amplitude, sigma=sigma, wave_number_idx=idx_ko,
                                        num_qpoints=num_qpoints, lattice_parameter=lattice_parameter, BZ_path=BZ_path)
    atoms, vectors, _ = _structure(path_to_atoms_positions[1], num_atoms[1], num_atoms_unit_cell, origin_unit_cell,
                                   skip_lines[1])

    weight = gaussian[0]
    if single:
        weight = np.where(np.arange(num_qpoints) == idx_ko, weight, 0)
    omega = frequency[frq_mode]
    wave_sum = weight * eig_vector[frq_mode] * np.exp(-1j * omega * time)

    output = {'atom_position': atoms, 'frequency': frequency, 'gaussian_dist': gaussian, 'qpoints': points,
              'lattice_points': vectors, 'velocity': _superpose(-1j * omega * wave_sum, vectors, points) * 1e-12}

    return output, _superpose(wave_sum, vectors, points)


def single_wave(path_to_mass_weighted_hessian: str, path_to_atoms_positions: list, num_atoms: list,
                num_atoms_unit_cell: int, central_unit_cell: int, lattice_parameter: float, frq_mode: int,
                idx_ko: int, amplitude: float, sigma: float, replication: list, BZ_path: list = None,
                origin_unit_cell: int = 1, skip_lines: list = None, num_qpoints: int = 1000, time: float = 0,
                box_length: float = None) -> dict:

    """
    A method to generate a single phonon wave, the term q = q_o of the sum in wavepacket()

    The arguments and results are those of wavepacket(), with the displacements in output['wave'].
    """

    output, displacement = _build(path_to_mass_weighted_hessian, path_to_atoms_positions, num_atoms,
                                  num_atoms_unit_cell, central_unit_cell, amplitude, lattice_parameter, frq_mode,
                                  idx_ko, sigma, replication, time, BZ_path, origin_unit_cell, skip_lines, num_qpoints,
                                  box_length, single=True)

    return output | {'wave': displacement}


def wavepacket(path_to_mass_weighted_hessian: str, path_to_atoms_positions: list, num_atoms: list,
               num_atoms_unit_cell: int, central_unit_cell: int, amplitude: float, lattice_parameter: float,
               frq_mode: int, idx_ko: int, sigma: float, replication: list, time: float = 0, BZ_path: list = None,
               origin_unit_cell: int = 1, skip_lines: list = None, num_qpoints: int = 1000,
               box_length: float = None) -> dict:

    """
    A method to build a wavepacket, Phys. Rev. B 102, 205405, Eq. 2, and its time derivative

    u(l, j) = Re sum_q A_o / (sigma sqrt(2 pi)) exp(-(q - q_o)^2 / (2 sigma^2)) e_j(q) exp(i (q.r_l - omega(q) t))

    This differs from the printed equation in two signs. The exponent of the Gaussian is negative (see
    gaussian_distribution), and the packet travels towards +q, where the printed exp(-i (r_l q + omega t)) travels
    towards -q. The displacements are the eigenvector itself, as in the paper, without a division by the square root
    of the mass. So all atoms of the unit cell must have the same mass.

    :arg
        path_to_mass_weighted_hessian: str
               Point to the mass weighted hessian file
        path_to_atoms_positions: list
               Point to the data file for Hessian and wave packet, respectively
        num_atoms: list
               Number of atoms in Hessian and wave packet structures, respectively
        num_atoms_unit_cell: int
                Number of atoms per unitcell
        central_unit_cell: int
                The index of the unitcell that is considered as the origin (0, 0, 0), counted from 1.
                It has to be at the center, so the number of cells along each side should be an odd number
        amplitude: float
            Amplitude A_o of the Gaussian distribution [angstrom * 1/angstrom]. The displacements are proportional to
            it and to the number of wave vectors within sigma
        lattice_parameter: float
                Lattice parameter [angstrom]
        frq_mode: int
                Band, see phonon_bands. 0 or 1: transverse (polarized along x and y for a path along z), 2: longitudinal,
                3 and up: optical
        idx_ko: int
                Center q_o of the Gaussian, as an index of the wave vectors
        sigma: float
            Broadening factor [1/angstrom]
        replication: list
            Number of unit cells along each side of the wave packet structure
        time: float
            Time [s]
        BZ_path: list
            A 1 by 3 list of [1s or 0s], where 1 is true and 0 is false
        origin_unit_cell: int
            Index of the unit cell, counted from 1, at which the packet is centered at time 0
        skip_lines: list
            Skip headers in the data file for Hessian and wave packet, respectively
        num_qpoints: int
            Number of wave vectors between 0 and 2 pi / lattice_parameter. Not used if box_length is given
        box_length: float
            Period of the wave packet structure along BZ_path [angstrom]. If given, the sum runs over the wave vectors
            that are commensurate with the box, q = 2 pi n / box_length, and idx_ko is n at the center. Without it the
            wave does not match itself across the periodic boundary

    :returns
        output: dict
            output['atom_position'] — Atoms sorted by id, [index, atom type, x, y, z] [angstrom]
            output['frequency'] — Frequency of all bands [rad/sec], see phonon_bands
            output['gaussian_dist'] — Gaussian distribution
            output['qpoints'] — Wave vectors [1/angstrom]
            output['lattice_points'] — Lattice points relative to origin_unit_cell [angstrom]
            output['wavepacket'] — Displacements [angstrom], shape (3, num_atoms)
            output['velocity'] — Velocities [angstrom/ps], shape (3, num_atoms)
    """

    output, displacement = _build(path_to_mass_weighted_hessian, path_to_atoms_positions, num_atoms,
                                  num_atoms_unit_cell, central_unit_cell, amplitude, lattice_parameter, frq_mode,
                                  idx_ko, sigma, replication, time, BZ_path, origin_unit_cell, skip_lines, num_qpoints,
                                  box_length, single=False)

    return output | {'wavepacket': displacement}
