"""
Phonon dispersion and wave displacements of the longitudinal and transverse acoustic modes along [001]

Units: positions and the lattice constant are in angstrom, wave vectors in 1/angstrom. The mass weighted hessian is in
1/s^2 (derivative of the force over mass). Frequencies returned here are ordinary frequencies in THz, not angular ones.
"""

import numpy as np
from scipy.linalg import eig

OMEGA_TO_THZ = 1 / (2 * np.pi * 1e12)  # rad/s -> THz
BROADENING = 0.005  # Broadening factor of the Gaussian [1/angstrom]


def _wave_vectors(n_kp, lc):

    """
    Wave vectors along [001] from 0 to pi/lc [1/angstrom], shape (3, n_kp)
    """

    return np.vstack([np.zeros((2, n_kp)), np.linspace(0, np.pi / lc, n_kp)])


def _dynamical_matrices(M, pos, kp, ctr_cell, num_atoms_unit_cell):

    """
    Dynamical matrix [1/s^2] at each of the wave vectors kp [1/angstrom], shape (n_kp, 3 * n_basis, 3 * n_basis)
    """

    if pos.shape[0] % num_atoms_unit_cell or M.shape != (3 * pos.shape[0], 3 * pos.shape[0]):
        raise ValueError(f"{pos.shape[0]} atoms in cells of {num_atoms_unit_cell} do not fit "
                         f"a hessian matrix of shape {M.shape}")

    H = (np.triu(M) + np.tril(M).T) / 2  # Average of the two triangles
    Hsn = H + np.triu(H, 1).T

    po = pos[np.argsort(pos[:, 0])]  # Sort atoms by id
    lp = po[::num_atoms_unit_cell, 2:5]  # Lattice points
    r = lp - lp[ctr_cell - 1]  # Relative positions to the central cell

    dynam_sz = 3 * num_atoms_unit_cell  # Size of the dynamical matrix
    blocks = Hsn[:, dynam_sz * (ctr_cell - 1):dynam_sz * ctr_cell].reshape(len(r), dynam_sz, dynam_sz)

    return np.einsum('ck,cij->kij', np.exp(-1j * r @ kp), blocks)


def _gaussian(kp_norm, idx_ko, amp):

    """
    Gaussian of amplitude amp centered at kp_norm[idx_ko] [1/angstrom]
    """

    return amp / (np.sqrt(2 * np.pi) * BROADENING) * \
        np.exp(-((kp_norm - kp_norm[idx_ko]) / (np.sqrt(2) * BROADENING)) ** 2)


def _displacements(gauss, egn_vec, kp, idx_ko, ref_idx, pos, num_atoms_unit_cell):

    """
    Displacements [angstrom] of the atoms in pos, sorted by id, for the wave at kp[:, idx_ko], shape (n_atoms, 3)

    The wave is phase-shifted so that component ref_idx of the eigenvector is real.
    """

    if pos.shape[0] % num_atoms_unit_cell:
        raise ValueError(f"{pos.shape[0]} atoms do not fill cells of {num_atoms_unit_cell}")

    po = pos[np.argsort(pos[:, 0])]
    lp = po[::num_atoms_unit_cell, 2:5] - po[0, 2:5]  # Lattice points of the structure that carries the wave
    phase = np.exp(-1j * lp @ kp[:, idx_ko])  # One phase per unit cell, shared by its atoms
    crct_trm = np.exp(-1j * np.angle(egn_vec[ref_idx, idx_ko]))
    polarization = egn_vec[:, idx_ko].reshape(num_atoms_unit_cell, 3)

    return np.real(gauss[idx_ko] * crct_trm * phase[:, np.newaxis, np.newaxis] * polarization).reshape(-1, 3)


def wavepacket_simulator_lg(n_kp, lc, n_cel, M, pos, idx_ko_matrix, amp_matrix, nshift,
                            num_atoms_unit_cell=8, pos_wave=None):
    """
    Function to calculate phonon frequency bands and wave displacements for the longitudinal mode.

    Parameters:
    n_kp           : int    : Number of K-points
    lc             : float  : Lattice constant [angstrom]
    n_cel          : int    : Number of cells along each side of the structure of the hessian
    M              : ndarray: Noisy mass weighted Hessian matrix [1/s^2]
    pos            : ndarray: Atoms of the structure of the hessian, rows of [id, type, x, y, z] [angstrom]
    idx_ko_matrix  : list   : Indices for wave vector centers, in steps of 5 K-points
    amp_matrix     : list   : Amplitudes for Gaussian wave packet
    nshift         : int    : K-point index from which the longitudinal acoustic mode is band 4 instead of band 2
                              (zone folding in the 8-atom cell). Use n_kp for the 2-atom cell
    num_atoms_unit_cell : int : Number of atoms per unit cell
    pos_wave       : ndarray: Atoms that carry the wave, same format as pos. Default is pos itself

    Returns:
    freq           : ndarray: Frequencies in THz, shape (n_kp, 3 * num_atoms_unit_cell)
    egn_vec_l      : ndarray: Eigenvectors for longitudinal mode, shape (3 * num_atoms_unit_cell, n_kp)
    displacements  : ndarray: Displacements [angstrom] of the atoms sorted by id, shape (len(idx_ko_matrix), n_atoms, 3)
    """

    kp = _wave_vectors(n_kp, lc)
    kp_norm = np.linalg.norm(kp, axis=0)
    ctr_cell = (n_cel ** 3 // 2) + 1  # Central unit cell
    dynam = _dynamical_matrices(M, pos, kp, ctr_cell, num_atoms_unit_cell)

    # calculate frequencies and eigenvectors
    dynam_sz = 3 * num_atoms_unit_cell
    freq = np.zeros((n_kp, dynam_sz))
    egn_vec = np.zeros((n_kp, dynam_sz, dynam_sz), dtype=complex)

    for i in range(n_kp):
        E, V = eig(dynam[i])
        E = -np.real(E)
        order = np.argsort(E)
        # The absolute value, as in dynam.dynamical_matrix: noise makes the acoustic E slightly negative at k = 0
        freq[i] = np.sqrt(np.abs(E[order])) * OMEGA_TO_THZ
        egn_vec[i] = V[:, order]

    # eigenvectors corresponding to the longitudinal mode
    k_index = np.arange(n_kp)
    egn_vec_l = egn_vec[k_index, :, np.where(k_index < nshift, 2, 4)]
    egn_vec_l = egn_vec_l.T * np.sign(np.real(egn_vec_l[:, 2]))

    pos_wave = pos if pos_wave is None else pos_wave
    displacements = np.array([
        _displacements(_gaussian(kp_norm, 5 * idx, amp), egn_vec_l, kp, 5 * idx, 2, pos_wave, num_atoms_unit_cell)
        for idx, amp in zip(idx_ko_matrix, amp_matrix)])

    return freq, egn_vec_l, displacements


def wavepacket_simulator_tr(n_kp, lc, n_cel, M, pos, idx_ko_matrix, amp_matrix, nshift,
                            num_atoms_unit_cell=8, pos_wave=None):
    """
    Function to calculate phonon frequency bands and wave displacements for the transverse mode along x.

    The two degenerate transverse eigenvectors are combined, with unit norm, so that the y components add to zero.

    Parameters:
    n_kp           : int    : Number of k-points
    lc             : float  : Lattice constant [angstrom]
    n_cel          : int    : Number of cells along each side of the structure of the hessian
    M              : ndarray: Noisy mass weighted Hessian matrix [1/s^2]
    pos            : ndarray: Atoms of the structure of the hessian, rows of [id, type, x, y, z] [angstrom]
    idx_ko_matrix  : list   : Index for k-space local centers, in steps of 5 K-points
    amp_matrix     : list   : Amplitude for each k-space center
    nshift         : int    : Shift for central unit cell index: the central cell is n_cel**3 // 2 + nshift, from 1
    num_atoms_unit_cell : int : Number of atoms per unit cell
    pos_wave       : ndarray: Atoms that carry the wave, same format as pos. Default is pos itself

    Returns:
    freq           : ndarray: Frequencies in THz, shape (n_kp, 3 * num_atoms_unit_cell)
    egn_vec_t      : ndarray: Eigenvectors for the transverse mode along x, shape (3 * num_atoms_unit_cell, n_kp)
    displacements  : ndarray: Displacements [angstrom] of the atoms sorted by id, shape (len(idx_ko_matrix), n_atoms, 3)
    """

    kp = _wave_vectors(n_kp, lc)
    kp_norm = np.linalg.norm(kp, axis=0)
    ctr_cell = n_cel ** 3 // 2 + nshift  # Central unit cell (modified by nshift)
    dynam = _dynamical_matrices(M, pos, kp, ctr_cell, num_atoms_unit_cell)

    # calculate frequencies and eigenvectors
    E, V = np.linalg.eigh(dynam)
    freq = np.sqrt(np.abs(E[:, ::-1])) * OMEGA_TO_THZ  # See the note on the absolute value in wavepacket_simulator_lg
    egn_vec_t1 = V[:, :, -1].T
    egn_vec_t2 = V[:, :, -2].T

    # combine the two transverse eigenvectors
    y1 = egn_vec_t1[1::3].sum(axis=0)
    y2 = egn_vec_t2[1::3].sum(axis=0)
    norm = np.hypot(np.abs(y1), np.abs(y2))
    no_y = norm < 1e-12  # Neither has a net y component
    norm[no_y] = 1
    egn_vec_t = egn_vec_t1 * np.where(no_y, 1, y2 / norm) - egn_vec_t2 * (y1 / norm)
    egn_vec_t = egn_vec_t * np.sign(np.real(egn_vec_t[0]))

    pos_wave = pos if pos_wave is None else pos_wave
    displacements = np.array([
        _displacements(_gaussian(kp_norm, 5 * idx, amp), egn_vec_t, kp, 5 * idx, 0, pos_wave, num_atoms_unit_cell)
        for idx, amp in zip(idx_ko_matrix, amp_matrix)])

    return freq, egn_vec_t, displacements
