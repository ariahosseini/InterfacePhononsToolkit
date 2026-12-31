"""Shared test structures: a simple cubic crystal whose phonons are known in closed form, and the example Si data."""

from pathlib import Path

import numpy as np
import pytest

DATAFILES = Path(__file__).parents[1] / 'examples' / 'Ex1-Phonon-Wavepacket' / 'Datafiles'
A = 3.0  # Spacing of the simple cubic crystal [angstrom]
W2_L, W2_T = 9e26, 4e26  # Spring constants over mass, along and across a bond [1/s^2]


def simple_cubic(n, basis=1):
    """
    Periodic simple cubic crystal with n x n x n cells of basis^3 atoms and nearest-neighbour springs.

    Along [001], omega = 2 sqrt(K/m) |sin(k A / 2)| for each branch.
    Returns the mass weighted hessian [1/s^2] and rows of [id, type, x, y, z] [angstrom], cell by cell.
    """
    side = n * basis
    cells = np.array([[x, y, z] for z in range(n) for y in range(n) for x in range(n)])
    offsets = np.array([[x, y, z] for z in range(basis) for y in range(basis) for x in range(basis)])
    sites = (basis * cells[:, None] + offsets).reshape(-1, 3)
    index = {tuple(s): i for i, s in enumerate(sites)}
    hessian = np.zeros((3 * len(sites), 3 * len(sites)))
    for i, site in enumerate(sites):
        for axis in range(3):
            spring = np.diag(np.where(np.arange(3) == axis, W2_L, W2_T))
            for step in (1, -1):
                other = site.copy()
                other[axis] = (other[axis] + step) % side
                j = index[tuple(other)]
                hessian[3 * i:3 * i + 3, 3 * j:3 * j + 3] += spring
                hessian[3 * i:3 * i + 3, 3 * i:3 * i + 3] -= spring
    ids = np.arange(1, len(sites) + 1)
    return hessian, np.column_stack([ids, np.ones_like(ids), A * sites])


def fcc(mass, spring, lattice_parameter):
    """
    Periodic fcc crystal, 3 x 3 x 3 primitive cells of one atom, with central springs between nearest neighbours

    mass in u, spring in N/m, lattice parameter in angstrom.
    Returns the mass weighted hessian [1/s^2], rows of [id, type, x, y, z] and the primitive vectors [angstrom].
    """
    cell = lattice_parameter / 2 * np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    cells = np.array([[x, y, z] for z in range(3) for y in range(3) for x in range(3)])
    hessian = np.zeros((81, 81))
    steps = [step for step in cells - 1 if np.isclose(np.linalg.norm(step @ cell), lattice_parameter / np.sqrt(2))]
    for i, site in enumerate(cells):
        for step in steps:
            bond = step @ cell / np.linalg.norm(step @ cell)
            block = spring / (mass * 1.66053907e-27) * np.outer(bond, bond)
            j = np.flatnonzero(np.all(cells == (site + step) % 3, axis=1))[0]
            hessian[3 * i:3 * i + 3, 3 * j:3 * j + 3] += block
            hessian[3 * i:3 * i + 3, 3 * i:3 * i + 3] -= block
    return hessian, np.column_stack([np.arange(1, 28), np.ones(27), cells @ cell]), cell


def omega(w2, k):
    """Exact angular frequency [rad/s] of a simple cubic branch at wave vector k [1/angstrom]"""
    return 2 * np.sqrt(w2) * np.abs(np.sin(k * A / 2))


@pytest.fixture
def cubic_files(tmp_path):
    """The one-atom crystal written to disk, in the format that interfacephonons.dynam reads (no header lines)"""
    hessian, pos = simple_cubic(3)
    np.savetxt(tmp_path / 'hessian.d', hessian)
    np.savetxt(tmp_path / 'positions', pos)
    return tmp_path / 'hessian.d', tmp_path / 'positions'
