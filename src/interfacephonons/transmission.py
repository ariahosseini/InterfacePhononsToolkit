"""
Transmission of phonons through an interface, from a wavepacket simulation and from the harmonic Green's function

The second one is the non-equilibrium Green's function method (NEGF) for harmonic crystals, also called the atomistic
Green's function method (AGF). The README derives its equations.

The structure is a stack of layers along z with the same number of atoms in each layer, sorted by layer. A layer is a
whole number of unit cells of the crystals, thick enough that only neighbouring layers interact. The waves travel along
z, so all atoms on the same lattice site of a layer move together: the box can be one unit cell wide.

Units: hessian in 1/s^2 with eigenvalues -omega^2 (see interfacephonons.dynam), angular frequency in rad/s, wave vectors in
1/angstrom, displacements in angstrom, velocities in angstrom/ps, masses in g/mol and energies in eV.
"""

import numpy as np

from interfacephonons.dynam import _named_bands

EV = 1.66053907e-27 * 1e4 / 1.602176634e-19  # g/mol (angstrom/ps)^2 [eV]


def _block(hessian, size, row, column):

    return -hessian[size * row:size * (row + 1), size * column:size * (column + 1)]


def layer_bands(hessian: np.ndarray, positions: np.ndarray, atoms_per_layer: int, layer: int, num_qpoints: int = 401,
                tolerance: float = 1e-6):

    """
    Phonon bands along z of the crystal around a layer, from the hessian of the whole structure

    The hessian of an interface holds those of the two crystals beside it, with their strain. The layer has to be far
    enough from the interface to look like the bulk.

    :arg
        hessian: np.ndarray
            Mass weighted hessian [1/s^2], shape (3 * num_atoms, 3 * num_atoms)
        positions: np.ndarray
            Unwrapped positions of the atoms [angstrom], shape (num_atoms, 3)
        atoms_per_layer: int
            Number of atoms in a layer
        layer: int
            Index of the layer, counted from 0
        num_qpoints: int
            Number of wave vectors from 0 to pi / (thickness of the layer)
        tolerance: float
            See interfacephonons.dynam.phonon_bands
    :returns
        frequency: np.ndarray
            Angular frequency [rad/s], shape (bands, num_qpoints), in the order of interfacephonons.dynam.phonon_bands: 0 and 1
            transverse along x and y, 2 longitudinal, then optical
        eig_vector: np.ndarray
            Unit eigenvectors, shape (bands, 3 * atoms_per_layer, num_qpoints)
        wave_vector: np.ndarray
            Wave vector along z [1/angstrom], shape (num_qpoints,)
    """

    size = 3 * atoms_per_layer
    hessian = (hessian[:, size * layer:size * (layer + 1)] + hessian[size * layer:size * (layer + 1)].T) / 2
    count = len(hessian) // size
    if not 0 < layer < count - 1:
        raise ValueError(f"layer {layer} has no neighbours on both sides")
    blocks = hessian.reshape(count, size, size)
    reach = np.abs(blocks).max(axis=(1, 2))
    beyond = np.abs(np.arange(count) - layer) > 1
    if np.any(reach[beyond] > 1e-4 * reach.max()):
        raise ValueError("layers that are not neighbours interact. Put more atoms in a layer")

    layers = np.asarray(positions, dtype=float).reshape(count, atoms_per_layer, 3)
    spacing = (layers[layer + 1, 0, 2] - layers[layer - 1, 0, 2]) / 2
    vectors = np.array([[0, 0, -spacing], [0, 0, 0], [0, 0, spacing]])
    basis = layers[layer] - layers[layer, 0]
    end = np.array([0, 0, np.pi / spacing])
    frequency, eig_vector = _named_bands(blocks[layer - 1:layer + 2], vectors, basis, end, num_qpoints, tolerance)

    return frequency, eig_vector, np.linspace(0, end[2], num_qpoints)


def layer_packet(frequency: np.ndarray, eig_vector: np.ndarray, wave_vector: np.ndarray, heights: np.ndarray,
                 masses: np.ndarray, center: float, sigma: float, start: float, direction: int = 1,
                 max_displacement: float = 2e-4):

    """
    Displacements and velocities of a packet of one band, with the Gaussian of Phys. Rev. B 102, 205405, Eq. 2

    A packet with a large sigma is short and holds a whole spectrum. Its amplitude has to stay small: in Si, a largest
    displacement of 0.02 angstrom is enough for anharmonic forces to move energy between frequencies.

    :arg
        frequency, eig_vector, wave_vector: np.ndarray
            One band from layer_bands, shapes (num_qpoints,), (3 * atoms_per_layer, num_qpoints) and (num_qpoints,).
            The packet repeats itself after 2 pi / (step of the wave vector), which has to be longer than the structure
        heights: np.ndarray
            z of the first atom of each layer [angstrom], shape (num_layers,)
        masses: np.ndarray
            Masses of the atoms of a layer [g/mol], shape (atoms_per_layer,)
        center, sigma: float
            Center and width of the Gaussian [1/angstrom]
        start: float
            Position of the packet along z [angstrom]
        direction: int
            1 for a packet that travels towards +z, -1 for -z
        max_displacement: float
            Largest displacement of an atom [angstrom]
    :returns
        displacements: np.ndarray
            [angstrom], shape (num_layers * atoms_per_layer, 3)
        velocities: np.ndarray
            [angstrom/ps], same shape
    """

    period = 2 * np.pi / (wave_vector[1] - wave_vector[0])
    if period < np.ptp(heights):
        raise ValueError(f"the packet repeats itself after {period:.0f} angstrom. Use more wave vectors")

    sign = direction * np.sign(np.gradient(frequency, wave_vector))  # Of the wave vector along z
    modes = np.where(sign > 0, eig_vector, eig_vector.conj()) / np.sqrt(np.repeat(masses, 3))[:, np.newaxis]
    waves = modes * np.exp(-(wave_vector - center) ** 2 / (2 * sigma ** 2))
    phase = np.exp(1j * np.outer(sign * wave_vector, np.asarray(heights) - start))
    displacements = np.real(waves @ phase).T
    velocities = np.real(-1j * frequency * waves @ phase).T * 1e-12
    scale = max_displacement / np.abs(displacements).max()

    return scale * displacements.reshape(-1, 3), scale * velocities.reshape(-1, 3)


def mode_energy(displacements: np.ndarray, velocities: np.ndarray, masses: np.ndarray, heights: np.ndarray,
                frequency: np.ndarray, eig_vector: np.ndarray, wave_vector: np.ndarray):

    """
    Energy in each phonon mode of the layers on one side of an interface

    A wave is A e(q) exp(i (q z - omega t)) in the mass weighted displacements w = sqrt(m) u. The amplitude of each
    mode comes from displacements and velocities together, A(q) = e(q)^H sum_l (w_l + i w'_l / omega) exp(-i q z_l) / 2,
    which separates waves that travel up and down. Their energy is 2 omega^2 |A(q)|^2 per layer in the sum.

    :arg
        displacements, velocities: np.ndarray
            From the equilibrium positions [angstrom] and [angstrom/ps], shape (num_layers * atoms_per_layer, 3)
        masses: np.ndarray
            Masses of the atoms of a layer [g/mol], shape (atoms_per_layer,)
        heights: np.ndarray
            z of the first atom of each layer [angstrom], evenly spaced, shape (num_layers,)
        frequency, eig_vector, wave_vector: np.ndarray
            All bands of this side, from layer_bands. The step of the wave vector has to be below 2 pi / (height of all
            layers together)
    :returns
        energy: np.ndarray
            Energy per wave vector [eV angstrom], shape (2, bands, num_qpoints), for the wave vectors +q and -q. The
            integral over q of all of it is the kinetic plus potential energy
    """

    spacing = np.mean(np.diff(heights))
    if (wave_vector[1] - wave_vector[0]) * spacing * len(heights) > 2 * np.pi * (1 + 1e-9):
        raise ValueError("the wave vectors are too far apart for so many layers")

    weight = np.sqrt(np.tile(np.repeat(masses, 3), (len(heights), 1)))
    waves = np.stack([np.reshape(x, weight.shape) * weight for x in (displacements, velocities)])
    phase = np.exp(-1j * np.outer(heights, wave_vector))
    energy = []
    for sign in (1, -1):
        transform = np.einsum('xlc,lq->xcq', waves, phase if sign == 1 else phase.conj())
        modes = eig_vector.conj() if sign == 1 else eig_vector
        amplitude = np.einsum('bcq,xcq->xbq', modes, transform)
        energy.append(np.abs(frequency * 1e-12 * amplitude[0] + 1j * amplitude[1]) ** 2 / 2)

    return np.array(energy) * EV * spacing / (2 * np.pi)


def energy_spectrum(energy: np.ndarray, frequency: np.ndarray, wave_vector: np.ndarray, omega: np.ndarray,
                    direction: int):

    """
    Energy per frequency of the waves that travel in one direction, by band

    :arg
        energy, frequency, wave_vector: np.ndarray
            See mode_energy
        omega: np.ndarray
            Angular frequencies [rad/s]
        direction: int
            1 for waves with a group velocity towards +z, -1 for -z
    :returns
        spectrum: np.ndarray
            Energy per angular frequency [eV s], shape (bands, len(omega))
    """

    spectrum = np.zeros((len(frequency), len(omega)))
    for band, (values, slope) in enumerate(zip(frequency, np.gradient(frequency, wave_vector, axis=1))):
        for sign in (1, -1):  # A band may go up and down, and each piece holds a frequency once
            pieces = np.flatnonzero(sign * slope > 1e-6 * np.abs(slope).max())
            for piece in np.split(pieces, np.flatnonzero(np.diff(pieces) > 1) + 1):
                if len(piece) < 2:
                    continue
                order = piece[::sign]
                part = energy[0 if sign == direction else 1, band]
                inside = (omega >= values[order[0]]) & (omega <= values[order[-1]])
                at = omega[inside]
                spectrum[band, inside] += (np.interp(at, values[order], part[order]) /
                                           np.interp(at, values[order], np.abs(slope[order])))

    return spectrum


def _surface(onsite, inwards, omega2):

    """
    Green's function of the last layer of a half-infinite crystal, by decimation (Lopez Sancho et al., J. Phys. F 15,
    851 (1985)). "inwards" couples a layer to the next one away from the surface.
    """

    unit = np.eye(len(onsite))
    bulk = surface = onsite.astype(complex)
    down, up = inwards.astype(complex), inwards.conj().T.astype(complex)
    for _ in range(100):
        green = np.linalg.inv(omega2 * unit - bulk)
        surface = surface + down @ green @ up
        bulk = bulk + down @ green @ up + up @ green @ down
        down, up = down @ green @ down, up @ green @ up
        if np.abs(down).max() < 1e-12 * np.abs(onsite).max():
            break

    return np.linalg.inv(omega2 * unit - surface)


def green_transmission(hessian: np.ndarray, atoms_per_layer: int, source: int, drain: int, frequency: np.ndarray,
                       eig_vector: np.ndarray, loss: float = 1e-6):

    """
    Exact harmonic transmission of single phonon modes, from the Green's function of the interface

    The crystal beyond the layer "source" is the one around that layer, continued without end, and the same for "drain".
    A wave of unit amplitude comes in, and the energy that flows out into the drain is divided by the energy that the
    wave brings, both as u^H Gamma u with Gamma = i (Sigma - Sigma^H) [1/s^2] and the self energy Sigma of each crystal.
    This is the transmission of a single mode into all modes of the other side. The method is known as NEGF or AGF, see
    Ong, J. Appl. Phys. 124, 151101 (2018), arXiv:1809.10894.

    :arg
        hessian: np.ndarray
            Mass weighted hessian of the structure [1/s^2]
        atoms_per_layer: int
            Number of atoms in a layer
        source, drain: int
            Layers, counted from 0, on either side of the interface and far enough from it to look like the bulk. The
            wave travels from source to drain, up or down
        frequency, eig_vector: np.ndarray
            One band of the source from layer_bands, at all its wave vectors, shapes (num_qpoints,) and
            (3 * atoms_per_layer, num_qpoints)
        loss: float
            Small imaginary part of the frequency, relative to the frequency
    :returns
        transmission: np.ndarray
            Shape (num_qpoints,). NaN where the wave does not travel and at both ends, where it may be a standing wave
    """

    size, step = 3 * atoms_per_layer, 1 if drain > source else -1
    if source == drain:
        raise ValueError("source and drain are the same layer")

    def coupling(row, column):
        return (_block(hessian, size, row, column) + _block(hessian, size, column, row).T) / 2

    chain = range(source, drain, step)
    onward = [(coupling(i + step, i), coupling(i + step, i + step)) for i in chain]
    # On-site block of each crystal, and its coupling to the next layer away from the interface
    source_lead = coupling(source, source), coupling(source + step, source)
    drain_lead = coupling(drain, drain), coupling(drain - step, drain)
    unit = np.eye(size)
    phase = np.linspace(0, np.pi, len(frequency))  # Wave vector times the thickness of a layer
    slope = np.gradient(frequency)
    transmission = np.full(len(frequency), np.nan)
    travels = np.abs(slope) > 1e-6 * np.abs(slope).max()
    travels[[0, -1]] = False
    for i in np.flatnonzero(travels):
        forward = np.sign(slope[i])  # Sign of the wave vector along the way from source to drain
        wave = eig_vector[:, i] if forward * step > 0 else eig_vector[:, i].conj()
        omega2 = (frequency[i] * (1 + 1j * loss)) ** 2
        sigma = [away @ _surface(onsite, away, omega2) @ away.T for onsite, away in (source_lead, drain_lead)]
        # Eliminate one layer after the other, from the source to the drain
        matrix = omega2 * unit - source_lead[0] - sigma[0]
        push = source_lead[1] @ wave * np.exp(-1j * forward * phase[i]) - sigma[0] @ wave
        for link, onsite in onward:
            carry = link @ np.linalg.inv(matrix)
            push = carry @ push
            matrix = omega2 * unit - onsite - carry @ link.T
        out = np.linalg.solve(matrix - sigma[1], push)
        gamma = [1j * (s - s.conj().T) for s in sigma]
        flux = [(u.conj() @ g @ u).real for u, g in zip((wave, out), gamma)]
        if flux[0] > 0:
            transmission[i] = flux[1] / flux[0]

    return transmission
