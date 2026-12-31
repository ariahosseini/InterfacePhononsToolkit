"""
Interfaces that are not flat: atomic mixing, rough steps, and the limits for what they can transmit

Two crystals A (below) and B (above) share one lattice, such as Si and Ge strained to a common cell. An interface is then
a choice of the element of each site. Two kinds of disorder:

Mixing. Each site is B with a probability c(z) that depends on its height only, without order in the plane. After
interdiffusion c is an error function, and a layer of random alloy has c = 1/2 between two flat faces.

Roughness. Every site is pure A below and pure B above a surface z = h(x, y), a Gaussian random field with the rms height
"rms" and the correlation length "correlation", <h(0) h(r)> = rms^2 exp(-r^2 / correlation^2).

Units: lengths in angstrom, transmission as a number of modes [unit-less] or per area in any unit.
"""

import numpy as np
from scipy.special import erf

from interfacephonons.interface_conductance import Crystal, Interface

WIDTH_10_90 = 2 * 1.2815515655446004  # Standard deviations between 10 % and 90 % of an error function [unit-less]


def interdiffusion_profile(height: np.ndarray, width: float) -> np.ndarray:

    """
    Concentration of the upper crystal after interdiffusion [unit-less], c = (1 + erf(z / (sqrt(2) s))) / 2

    :arg
        height: np.ndarray
            Height above the middle of the interface [angstrom]
        width: float
            Distance over which the concentration goes from 10 % to 90 % [angstrom], 2.563 s. 0 for a flat interface
    """

    height = np.asarray(height, dtype=float)
    if width < 0:
        raise ValueError("the width must not be negative")
    if width == 0:
        return np.where(height > 0, 1.0, 0.0)

    return (1 + erf(height * WIDTH_10_90 / (np.sqrt(2) * width))) / 2


def alloy_profile(height: np.ndarray, thickness: float) -> np.ndarray:

    """
    Concentration of the upper crystal [unit-less] with a layer of 1:1 alloy, "thickness" [angstrom] thick, in between
    """

    height = np.asarray(height, dtype=float)
    if thickness < 0:
        raise ValueError("the thickness must not be negative")

    return np.where(np.abs(height) < thickness / 2, 0.5, np.where(height > 0, 1.0, 0.0))


def mix(concentration: np.ndarray, plane: np.ndarray, rng) -> np.ndarray:

    """
    Choose the sites that belong to the upper crystal at random

    Each atomic plane gets its number of B atoms, concentration times sites, rounded up or down at random so that the
    mean is exact. The scatter between samples is then smaller than with independent sites.

    :arg
        concentration: np.ndarray
            Probability of B for each site [unit-less], the same within a plane, shape (num,)
        plane: np.ndarray
            Number of the atomic plane of each site, shape (num,)
        rng: int or np.random.Generator
    :returns
        upper: np.ndarray
            True for B, shape (num,)
    """

    rng = np.random.default_rng(rng)
    concentration, plane = np.asarray(concentration, dtype=float), np.asarray(plane)
    upper = np.zeros(len(plane), dtype=bool)
    for one in np.unique(plane):
        sites = np.flatnonzero(plane == one)
        number = int(concentration[sites].mean() * len(sites) + rng.random())
        upper[rng.permutation(sites)[:number]] = True

    return upper


def rough_height(points: np.ndarray, supercell: np.ndarray, rms: float, correlation: float, rng,
                 grid: int = 64) -> np.ndarray:

    """
    Height of a rough surface [angstrom] that repeats with the supercell

    The surface is a sum of plane waves with random phases and the Gaussian spectrum of the correlation function. It is
    shifted and scaled so that its mean over the cell is 0 and its rms height is exactly "rms".

    :arg
        points: np.ndarray
            In-plane positions [angstrom], shape (num, 2)
        supercell: np.ndarray
            In-plane vectors in rows [angstrom], shape (2, 2)
        rms: float
            Root mean square height [angstrom]
        correlation: float
            Correlation length [angstrom], well below the size of the cell
        rng: int or np.random.Generator
        grid: int
            Largest number of periods in the cell along each vector, plus one
    """

    rng = np.random.default_rng(rng)
    if rms < 0 or correlation <= 0:
        raise ValueError("the rms height must not be negative and the correlation length must be positive")
    n = np.arange(-grid + 1, grid)
    index = np.stack(np.meshgrid(n, n, indexing='ij'), -1).reshape(-1, 2)
    index = index[len(index) // 2 + 1:]  # Without 0 and without the negative of each vector
    waves = index @ (2 * np.pi * np.linalg.inv(supercell).T)
    size = np.exp(-(waves ** 2).sum(axis=1) * correlation ** 2 / 8)  # Root of the spectrum
    amplitude = size * (rng.normal(size=len(index)) + 1j * rng.normal(size=len(index)))
    kept = size > 1e-8
    if not kept.any():
        raise ValueError("the correlation length is too large for the cell")
    amplitude *= rms / np.sqrt(np.sum(np.abs(amplitude[kept]) ** 2) / 2)

    return np.real(np.exp(1j * np.asarray(points) @ waves[kept].T) @ amplitude[kept])


def diffuse_limit(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:

    """
    Transmission of an interface after which a phonon has forgotten where it came from, M1 M2 / (M1 + M2)

    This is the diffuse mismatch model for the full phonon bands: a phonon leaves in any open mode of either crystal
    with the same probability, so a share M2 / (M1 + M2) of the M1 modes that arrive passes. Mixing at a thin interface
    tends towards it. A thicker one can fall below, since it scatters more than once.

    :arg
        lower, upper: np.ndarray
            Number of modes of each perfect crystal that travel in one direction at each frequency, summed or averaged
            over all wave vectors in the plane
    """

    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    total = lower + upper

    return np.divide(lower * upper, total, out=np.zeros_like(total), where=total > 0)


def elastic_limit(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:

    """
    The most that any interface can transmit without changing the frequency of a phonon, min(M1, M2). See diffuse_limit
    """

    return np.minimum(lower, upper)


def mass_interface(crystal: Crystal, basis: np.ndarray, plane: np.ndarray, cells: int, layers: int, upper: np.ndarray,
                   masses, loss: float = 1e-6) -> Interface:

    """
    Interface between two crystals that differ only in the mass of their atoms, with any arrangement of the two masses

    The force constants and the lattice are those of one crystal everywhere. This is how Tian, Esfarjani and Chen, Phys.
    Rev. B 86, 235304 (2012), treat Si/Ge. It needs no relaxed structure. See joined_interface for the arguments.

    :arg
        crystal: Crystal
            Force constants for atoms of mass 1 [g/mol / s^2], see interfacephonons.interface_conductance.crystal_from_hessian
    """

    return _on_a_lattice((crystal, crystal), basis, plane, cells, layers, upper, masses, loss, at_rest=False)


def joined_interface(lower: Crystal, higher: Crystal, basis: np.ndarray, plane: np.ndarray, cells: int, layers: int,
                     upper: np.ndarray, masses, loss: float = 1e-6) -> Interface:

    """
    Interface between two crystals with their own force constants, with any arrangement of their atoms on one lattice

    Two atoms of the same crystal have the force constant of that crystal, and two atoms of different ones have the mean
    of both. The force of each atom on itself follows from the rule that no force acts when all atoms move together. It
    needs no relaxed structure. The mean is an approximation, and strain is left out.

    :arg
        lower, higher: Crystal
            Force constants for atoms of mass 1 [g/mol / s^2], see interfacephonons.interface_conductance.crystal_from_hessian, both
            with the vectors of the common lattice
        basis: np.ndarray
            Positions of the sites of a cell [angstrom], shape (sites, 3)
        plane: np.ndarray
            In-plane vectors of the cell in rows [angstrom], shape (2, 2)
        cells: int
            Cells of the supercell along each of them. The supercell is at least twice as wide as the forces reach
        layers: int
            Layers of the region, with at least one pure layer at each end
        upper: np.ndarray
            True for atoms of the higher crystal, sorted by layer, then cell, then site, shape (layers * cells^2 * sites,)
        masses: list
            Mass of an atom of the lower and of the higher crystal [g/mol]
        loss: float
            See Interface
    """

    return _on_a_lattice((lower, higher), basis, plane, cells, layers, upper, masses, loss, at_rest=True)


def _on_a_lattice(crystals, basis, plane, cells, layers, upper, masses, loss, at_rest):
    """The Interface of mass_interface and joined_interface"""
    upper, plane = np.asarray(upper, dtype=bool), np.asarray(plane, dtype=float)
    size, count = crystals[0].blocks.shape[1], cells ** 2
    sites, num = size // 3, layers * count * size // 3
    ends = upper.reshape(layers, -1)
    if ends[0].any() or not ends[-1].all():
        raise ValueError("the first layer has to be pure lower crystal and the last one pure upper crystal")
    lift = crystals[0].vectors[crystals[0].steps == 1][0]  # From a cell to one in the next layer
    corner = np.stack(np.meshgrid(range(cells), range(cells), indexing='ij'), -1).reshape(-1, 2)
    origin = np.pad(corner @ plane, ((0, 0), (0, 1))) + np.arange(layers)[:, None, None] * lift

    pairs = {}  # Blocks of both crystals for each cell (in-plane steps, layers up)
    for n, crystal in enumerate(crystals):
        moved = (crystal.vectors - crystal.steps[:, None] * lift) @ np.linalg.inv(np.pad(plane, (0, 1)) + np.diag([0, 0, 1]))
        if np.abs(moved - np.rint(moved)).max() > 1e-2 or np.abs(moved[:, 2]).max() > 1e-2:
            raise ValueError("the vectors of a crystal are not on the common lattice")
        for block, (a, b, _), step in zip(crystal.blocks, np.rint(moved).astype(int), crystal.steps):
            pairs.setdefault((a, b, int(step)), np.zeros((2, size, size)))[n] += block
    matrix = np.zeros((num, 3, num, 3))
    kind = upper.astype(int)
    for (a, b, step), (first, second) in pairs.items():
        blocks = np.array([first, (first + second) / 2, second]).reshape(3, sites, 3, sites, 3).transpose(0, 1, 3, 2, 4)
        target = (corner + (a, b)) % cells @ [cells, 1]
        below = np.arange(max(0, -step), min(layers, layers - step))[:, None]
        rows = sites * (below * count + np.arange(count)).ravel()[:, None, None] + np.arange(sites)[:, None]
        columns = sites * ((below + step) * count + target).ravel()[:, None, None] + np.arange(sites)
        rows, columns = np.broadcast_arrays(rows, columns)
        chosen = blocks[kind[rows] + kind[columns], np.arange(sites)[:, None], np.arange(sites)]
        np.add.at(matrix.transpose(0, 2, 1, 3), (rows, columns), chosen)
    mass = np.where(upper, masses[1], masses[0])
    weight = np.repeat(1 / np.sqrt(mass), 3)
    matrix = matrix.reshape(3 * num, 3 * num)
    matrix *= weight[:, None]
    matrix *= weight

    sides = [Crystal(one.blocks / m, one.vectors, one.steps) for one, m in zip(crystals, masses)]
    positions = (origin[:, :, None] + np.asarray(basis)).reshape(-1, 3)

    return Interface(*sides, matrix, positions, plane * cells, plane * cells, num, origin[0, :, :2], origin[-1, :, :2],
                     masses=mass if at_rest else None, loss=loss)
