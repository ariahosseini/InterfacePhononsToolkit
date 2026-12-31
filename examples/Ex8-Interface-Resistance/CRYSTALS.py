"""
Cells of diamond and zincblende crystals with [001], [110] or [111] along z, and interfaces made of them

usage: CRYSTALS.py <ge|sic> <001|110|111> [output]        writes the periodic Si/Ge or Si/SiC box, not yet relaxed

A layer is the thinnest piece of crystal that only interacts with the layers next to it. Lengths are in angstrom.
"""

import sys

import numpy as np

from interfacephonons.lammps_io import write_data

R2, R3, R6 = np.sqrt([2, 3, 6])

# In units of the lattice constant: in-plane lattice vectors, shift from one layer to the next, sites of a layer, their
# sublattice, and the number of layers after which the shift is a lattice vector
CELLS = {
    '001': dict(plane=[[1 / R2, 0], [0, 1 / R2]], shift=[-1 / R2 / 2, 1 / R2 / 2, 1 / 2],
                sites=[[0, 0, 0], [0, 1 / R2 / 2, 1 / 4]], sublattice=[0, 1], repeat=2),
    '110': dict(plane=[[1, 0], [0, 1 / R2]], shift=[0, 0, 1 / R2],
                sites=[[0, 0, 0], [3 / 4, 1 / R2 / 2, 0], [1 / 4, 0, 1 / R2 / 2], [1 / 2, 1 / R2 / 2, 1 / R2 / 2]],
                sublattice=[0, 1, 1, 0], repeat=1),
    '111': dict(plane=[[1 / R2, 0], [1 / R2 / 2, R6 / 4]], shift=[0, 1 / R6, 1 / R3],
                sites=[[0, 0, 0], [0, 1 / R6, 1 / R3 / 4]], sublattice=[0, 1], repeat=3)}

# Tersoff lattice constant of each crystal [angstrom], and LAMMPS atom types on the two sublattices. In SiC the first
# sublattice is C, so the lower interface has Si-C bonds and the upper one Si-Si bonds ([110] has both in each)
SYSTEMS = {
    'ge': dict(masses=[28.08, 72.61], elements='Si(D) Ge', crystals=[(5.432, (1, 1)), (5.6567, (2, 2))],
               cells=(1, 1), layers={'001': (60, 60), '110': (40, 40), '111': (60, 60)}),
    'sic': dict(masses=[28.08, 12.011], elements='Si(D) C', crystals=[(5.432, (1, 1)), (4.3203, (2, 1))],
                cells=(4, 5), layers={'001': (16, 20), '110': (12, 14), '111': (15, 18)})}


def crystal(direction, cells, layers, plane, spacing, kinds, start=0.0):

    """
    Positions [angstrom], types and lateral lattice points of the atoms, sorted by layer, then cell, then site

    plane holds the in-plane lattice vectors [angstrom] and spacing is the thickness of a layer
    """

    cell = CELLS[direction]
    scale = np.linalg.solve(np.array(cell['plane']), plane)  # Strain of the plane times the lattice constant
    corner = np.stack(np.meshgrid(range(cells), range(cells), indexing='ij'), -1).reshape(-1, 2) @ plane
    points = corner + (np.arange(layers) % cell['repeat'])[:, None, None] * (np.array(cell['shift'][:2]) @ scale)
    sites = np.array(cell['sites'])
    positions = np.empty((layers, cells ** 2, len(sites), 3))
    positions[..., :2] = points[:, :, None] + sites[:, :2] @ scale
    positions[..., 2] = start + spacing * (np.arange(layers)[:, None, None] + sites[:, 2] / cell['shift'][2])
    types = np.tile(np.array(kinds)[cell['sublattice']], layers * cells ** 2)

    return positions.reshape(-1, 3), types, points


def build(system, direction):

    """
    Positions, types and box vectors in rows [angstrom] of the unrelaxed box, and its number of silicon atoms
    """

    setup = SYSTEMS[system]
    cell = CELLS[direction]
    sizes = [setup['cells'][i] * setup['crystals'][i][0] for i in (0, 1)]
    box = np.array(cell['plane']) * np.mean(sizes)
    positions, types, height = [], [], 0.0
    for (a, kinds), cells, layers in zip(setup['crystals'], setup['cells'], setup['layers'][direction]):
        spacing = a * cell['shift'][2]
        xyz, kind, _ = crystal(direction, cells, layers, box / cells, spacing, kinds, height)
        positions.append(xyz)
        types.append(kind)
        height += layers * spacing

    return np.concatenate(positions), np.concatenate(types), box_vectors(box, [0, 0, height]), len(positions[0])


def box_vectors(plane, up):
    """Box vectors in rows, from the two in the plane and the third one"""
    return np.vstack([np.pad(plane, ((0, 0), (0, 1))), up])


def write(path, positions, types, box, masses, velocities=None):

    limits = np.column_stack([np.zeros(3), np.diag(box)])
    velocities = np.zeros_like(positions) if velocities is None else velocities
    write_data(path, limits, np.array([box[1, 0], box[2, 0], box[2, 1]]), types, positions, velocities, np.array(masses))


if __name__ == '__main__':
    name, axis = sys.argv[1:3]
    xyz, kind, vectors, _ = build(name, axis)
    write(sys.argv[3] if len(sys.argv) > 3 else f'data.{name}-{axis}', xyz, kind, vectors, SYSTEMS[name]['masses'])
