"""
Si/Ge as silicon with two masses, with an empirical potential and with forces from density functional theory

usage: MASSES.py data <name>                       writes data.silicon.<name> for in.silicon
       MASSES.py dft <folder> <name>               writes silicon.<name>.npz from the forces of phono3py in a folder
       MASSES.py green <name> <kind> <cells>       writes total.<name><cells>-001-<kind>-0.csv, see GREEN.py of Example 8

All atoms get the force constants of silicon and masses of 28.0855 and 72.63 g/mol, as in Tian, Esfarjani and Chen, Phys.
Rev. B 86, 235304 (2012). The names "sw" and "tersoff" are potentials, any other name the force constants of
"MASSES.py dft". run.sh uses the examples Si-LDA and Si-PBEsol of phono3py (64 atoms, forces from VASP), which it downloads
from PyPI. STRUCTURE.py explains the kinds.
"""

import sys
from pathlib import Path

import numpy as np
from CRYSTALS import CELLS, box_vectors, crystal, write
from GREEN import total
from STRUCTURE import MARGIN, numbers, reach, upper_sites

from util.interface_conductance import EV, Crystal, crystal_from_hessian
from util.mixed_interface import mass_interface

LATTICE = {'sw': 5.431, 'tersoff': 5.432}  # [angstrom]
MASSES = 28.0855, 72.63  # [g/mol]
BULK_CELLS, BULK_LAYERS, STEP = 4, 6, 0.2


def bulk(name):
    """Box of perfect silicon for in.silicon"""
    a = LATTICE[name]
    plane = a * np.array(CELLS['001']['plane'])
    xyz, _, _ = crystal('001', BULK_CELLS, BULK_LAYERS, plane, a / 2, (1, 1))
    return xyz, box_vectors(plane * BULK_CELLS, [0, 0, BULK_LAYERS * a / 2])


def from_dft(folder, name):

    """
    Force constants for a mass of 1 [g/mol / s^2] between the cells of a layer one lattice constant thick (four atoms),
    because these forces reach further than those of the potentials
    """

    import phono3py

    folder = Path(folder)
    found = phono3py.load(folder / 'phono3py_disp.yaml', forces_fc3_filename=folder / 'FORCES_FC3', produce_fc=False)
    found.produce_fc2(is_compact_fc=False)
    found.symmetrize_fc2()
    box, xyz = found.supercell.cell, found.supercell.scaled_positions
    fc2 = found.fc2
    if len(fc2) != len(xyz):
        raise ValueError("full force constants are needed")
    a = box[0, 0] / 2
    turn = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)  # Rows: x, y and z of CRYSTALS.py
    basis = np.array([[0, 0, 0], [1, 1, 1], [0, 2, 2], [1, 3, 3]]) * a / 4  # Of one layer, in the axes of the cube
    start = next(i for i, x in enumerate(xyz) if any(np.allclose((x + [1 / 8] * 3 - y + 0.5) % 1, 0.5) for y in xyz))
    around = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing='ij'), -1).reshape(-1, 3) @ box
    keys, blocks = {}, []
    for row, site in enumerate(basis):
        i = np.flatnonzero([np.allclose((x - xyz[start] - site / (2 * a) + 0.5) % 1, 0.5, atol=1e-4) for x in xyz])[0]
        for j in range(len(xyz)):
            images = (xyz[j] - xyz[i]) @ box + around
            length = np.linalg.norm(images, axis=1)
            images = images[length < length.min() + 1e-3]  # Atoms at the same distance share the force constant
            for away in images:
                target = site + away
                for column, other in enumerate(basis):
                    vector = target - other
                    steps = np.array([vector[0] - vector[1], vector[0] + vector[1], vector[2]]) / a
                    if np.allclose(steps, np.rint(steps), atol=1e-3):
                        break
                else:
                    raise ValueError("an atom is not on the lattice")
                key = tuple(np.rint(steps).astype(int))
                if key not in keys:
                    keys[key] = len(blocks)
                    blocks.append(np.zeros((12, 12)))
                part = turn @ fc2[i, j] @ turn.T / len(images)
                blocks[keys[key]][3 * row:3 * row + 3, 3 * column:3 * column + 3] += part
    steps = np.array(list(keys))
    vectors = steps * [a / np.sqrt(2), a / np.sqrt(2), a]
    # eV / angstrom^2 to g/mol / s^2
    np.savez_compressed(f'silicon.{name}.npz', blocks=np.array(blocks) / EV * 1e24, vectors=vectors, steps=steps[:, 2],
                        basis=basis @ turn.T, a=a)


def silicon(name, folder):
    """Crystal for a mass of 1 g/mol, positions of its sites and lattice constant"""
    if name in LATTICE:
        xyz, box = bulk(name)
        values = 1e24 * np.fromfile(folder / f'hessian.{name}').reshape(3 * len(xyz), -1) * MASSES[0]
        return crystal_from_hessian(values, xyz, box, 2, BULK_CELLS ** 2, 2), xyz[:2], LATTICE[name]
    data = np.load(folder / f'silicon.{name}.npz')
    return Crystal(data['blocks'], data['vectors'], data['steps']), data['basis'], float(data['a'])


def interface(name, kind, cells, folder=Path('.')):

    """The Interface for a kind of disorder"""

    bonds, basis, a = silicon(name, folder)
    plane = a * np.array(CELLS['001']['plane'])
    thin = len(basis) // 2  # Layers of CRYSTALS.py in a layer of these force constants
    half = int(np.ceil((MARGIN + np.ceil(reach(kind) / (a / 2))) / thin))
    lift = bonds.vectors[bonds.steps == 1][0]
    corner = np.stack(np.meshgrid(range(cells), range(cells), indexing='ij'), -1).reshape(-1, 2) @ plane
    origin = np.pad(corner, ((0, 0), (0, 1))) + np.arange(2 * half)[:, None, None] * lift
    positions = (origin[:, :, None] + basis).reshape(-1, 3)
    middle = half * thin * a / 2 - a / 8
    upper = upper_sites(kind, positions, middle, plane * cells, np.random.default_rng(numbers(kind)[1]))

    return mass_interface(bonds, basis, plane, cells, 2 * half, upper, MASSES)


if __name__ == '__main__':
    if sys.argv[1] == 'data':
        points, vectors = bulk(sys.argv[2])
        write(f'data.silicon.{sys.argv[2]}', points, np.ones(len(points), dtype=int), vectors, MASSES[:1])
    elif sys.argv[1] == 'dft':
        from_dft(*sys.argv[2:4])
    else:
        source, disorder, size = sys.argv[2], sys.argv[3], int(sys.argv[4])
        table = total(interface(source, disorder, size), 0, 24 // size, STEP)
        np.savetxt(f'total.{source}{size}-001-{disorder}-0.csv', table, delimiter=',', fmt='%.6f', comments='',
                   header='frequency_THz,transmission_1/nm2,modes_silicon_1/nm2,modes_other_1/nm2')
