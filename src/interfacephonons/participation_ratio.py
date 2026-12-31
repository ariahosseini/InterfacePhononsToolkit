"""
Participation ratio of vibrational modes: how many atoms take part in a mode, and where they are

Units: the mass weighted hessian is the derivative of the force over mass [1/s^2], as in dynam.py, so its eigenvalues
are -omega^2. Frequencies are angular [rad/s]. Masses may have any unit, because only their ratios count. The
participation ratios and shares have no unit.

Two weights are in use for the motion of atom n in mode i, with the unit eigenvector e of the mass weighted hessian:
    |e_n|^2 / M_n   squared displacement, with "masses" given. Eq. 9 of arXiv:2405.04832 (atomic participation ratio)
    |e_n|^2         energy, with masses=None. Eq. 43 of arXiv:2101.01371 (participation ratio)
They agree if all atoms have the same mass.
"""

import numpy as np


def normal_modes(mass_weighted_hessian: np.ndarray):

    """
    Frequencies and eigenvectors of all vibrational modes of a simulation box

    :arg
        mass_weighted_hessian: np.ndarray
            Mass weighted hessian [1/s^2], shape (3 * num_atoms, 3 * num_atoms), with eigenvalues -omega^2. The matrix
            that the LAMMPS command "dynamical_matrix all eskm" writes in metal units has to be multiplied by -1e24
    :returns
        frequency: np.ndarray
            Angular frequency [rad/s], ascending, shape (3 * num_atoms,). Unstable modes have a negative value, minus
            the absolute value of their imaginary frequency
        eig_vector: np.ndarray
            Unit eigenvectors in columns, shape (3 * num_atoms, 3 * num_atoms)
    """

    hessian = np.asarray(mass_weighted_hessian, dtype=float)
    eig_value, eig_vector = np.linalg.eigh(-(hessian + hessian.T) / 2)

    return np.sign(eig_value) * np.sqrt(np.abs(eig_value)), eig_vector


def atomic_share(frequency: np.ndarray, eig_vector: np.ndarray, masses: np.ndarray = None, tolerance: float = 1e8):

    """
    Share of each atom in the motion of each mode, w_n / sum_m w_m with w_n = |e_n|^2 / M_n or |e_n|^2

    Any mixture of modes with the same frequency is a mode too, and each mixture has a different participation ratio.
    The weights |e_n|^2 are therefore averaged over the modes whose frequencies agree, which does not depend on the
    mixture that the eigenvalue solver happens to return.

    :arg
        frequency: np.ndarray
            Angular frequency [rad/s], ascending, shape (num_modes,)
        eig_vector: np.ndarray
            Eigenvectors in columns, shape (3 * num_atoms, num_modes), real or complex
        masses: np.ndarray
            Mass of each atom, shape (num_atoms,). None: share of the energy instead of the squared displacement
        tolerance: float
            Neighboring frequencies that differ by less than this are the same [rad/s]. 0 turns the averaging off
    :returns
        share: np.ndarray
            Shape (num_atoms, num_modes). The sum over the atoms is 1
    """

    frequency = np.asarray(frequency, dtype=float)
    eig_vector = np.asarray(eig_vector)
    if np.any(np.diff(frequency) < 0):
        raise ValueError("the frequencies have to be in ascending order")
    if eig_vector.shape[0] % 3 or eig_vector.shape[1:] != frequency.shape:
        raise ValueError(f"eigenvectors of shape {eig_vector.shape} do not fit {frequency.size} frequencies")

    weight = np.sum(np.abs(eig_vector.reshape(-1, 3, frequency.size)) ** 2, axis=1)
    start = np.flatnonzero(np.append(True, np.diff(frequency) >= tolerance))
    size = np.diff(np.append(start, frequency.size))
    weight = np.repeat(np.add.reduceat(weight, start, axis=1) / size, size, axis=1)
    if masses is not None:
        masses = np.asarray(masses, dtype=float)
        if masses.shape != (len(weight),):
            raise ValueError(f"{masses.size} masses for {len(weight)} atoms")
        weight = weight / masses[:, np.newaxis]

    return weight / weight.sum(axis=0)


def participation_ratio(share: np.ndarray):

    """
    Participation ratio of each mode, (sum_n w_n)^2 / (N sum_n w_n^2)

    It is 1 if all atoms take part equally and 1/N if only one atom moves. A standing wave sin(k.r) with one
    polarization has 2/3, if it is not averaged with its partner cos(k.r).

    :arg
        share: np.ndarray
            Share of each atom, shape (num_atoms, num_modes), see atomic_share
    :returns
        ratio: np.ndarray
            Participation ratio, shape (num_modes,)
    """

    return 1 / (len(share) * np.sum(share ** 2, axis=0))


def atomic_participation_ratio(share: np.ndarray):

    """
    Atomic participation ratio w_n / (N sum_m w_m^2)^(1/2), Eq. 9 of arXiv:2405.04832

    Its sum over all atoms is the square root of the participation ratio.

    :arg
        share: np.ndarray
            Share of each atom, shape (num_atoms, num_modes), see atomic_share
    :returns
        ratio: np.ndarray
            Atomic participation ratio, shape (num_atoms, num_modes)
    """

    return share * np.sqrt(participation_ratio(share))


def local_sum(values: np.ndarray, region: np.ndarray, num_regions: int = None):

    """
    Sum of a quantity of the atoms over each region, such as a layer parallel to an interface

    With atomic_participation_ratio it gives the local participation ratio. With atomic_share it gives the part of a
    mode that is inside each region. Both grow with the number of atoms in the region.

    :arg
        values: np.ndarray
            One row for each atom, shape (num_atoms, num_modes)
        region: np.ndarray
            Index of the region of each atom, integers from 0, shape (num_atoms,)
        num_regions: int
            Number of regions. Default: the largest index plus 1
    :returns
        total: np.ndarray
            Shape (num_regions, num_modes)
    """

    region = np.asarray(region)
    if region.shape != (len(values),):
        raise ValueError(f"{region.size} region indices for {len(values)} atoms")
    total = np.zeros((num_regions or region.max() + 1, values.shape[1]))
    np.add.at(total, region, values)

    return total
