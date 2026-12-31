"""
Si/Ge without a relaxed structure: with an empirical potential, and with forces from density functional theory (DFT)

usage: MASSES.py data <name>                       writes data.silicon.<name> for in.silicon
       MASSES.py dft <folder> <name>               writes silicon.<name>.npz from the forces of phono3py in a folder
       MASSES.py almabte <Si> <Ge>                 writes silicon.almabte.npz and germanium.almabte.npz from two folders
       MASSES.py green <name> <kind> <cells>       writes total.<name><cells>-001-<kind>-0.csv, see GREEN.py of Example 8

With the name "sige", each crystal has its own DFT force constants, from the almaBTE database, and Si-Ge pairs have the
mean of both (joined_interface). With all other names, all atoms have the force constants of silicon and only the masses
differ, 28.0855 and 72.63 g/mol, as in Tian, Esfarjani and Chen, Phys. Rev. B 86, 235304 (2012): "sw" and "tersoff" are
potentials, "almabte" is the silicon of that database, and any other name stands for the force constants of
"MASSES.py dft". run.sh uses the examples Si-LDA and Si-PBEsol of phono3py (64 atoms, forces from VASP), and downloads all
of them. STRUCTURE.py explains the kinds.
"""

import sys
from pathlib import Path

import numpy as np
from CRYSTALS import CELLS, box_vectors, crystal, write
from GREEN import total
from STRUCTURE import MARGIN, numbers, reach, upper_sites

from interfacephonons.interface_conductance import EV, Crystal, crystal_from_hessian
from interfacephonons.mixed_interface import joined_interface, mass_interface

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
    """Force constants from the displacements and forces of phono3py"""
    import phono3py

    folder = Path(folder)
    found = phono3py.load(folder / 'phono3py_disp.yaml', forces_fc3_filename=folder / 'FORCES_FC3', produce_fc=False)
    found.produce_fc2(is_compact_fc=False)
    found.symmetrize_fc2()
    box = found.supercell.cell
    save(f'silicon.{name}.npz', box, found.supercell.scaled_positions, found.fc2, box[0, 0] / 2)


def from_almabte(*folders):
    """Force constants of Si and Ge from the files POSCAR and FORCE_CONSTANTS of the database, 5 x 5 x 5 primitive cells"""
    for name, folder in zip(('silicon', 'germanium'), folders):
        lines = (Path(folder) / 'POSCAR').read_text().splitlines()
        cell = float(lines[1]) * np.array([line.split() for line in lines[2:5]], dtype=float)
        number, *values = (Path(folder) / 'FORCE_CONSTANTS').read_text().split()
        number, repeat = int(number), 5
        table = np.array(values, dtype=float).reshape(number, number, 11)  # Two atoms, then 3 x 3 numbers
        steps = np.stack(np.meshgrid(*[range(repeat)] * 3, indexing='ij'), -1)[..., ::-1].reshape(-1, 3)  # First one fastest
        xyz = np.concatenate([steps, steps + 1 / 4]) / repeat
        a = np.sqrt(2) * np.linalg.norm(cell[0])
        save(f'{name}.almabte.npz', repeat * cell, xyz, table[:, :, 2:].reshape(number, number, 3, 3), a, 2)


def save(file, box, xyz, fc2, a, thick=1):

    """
    Force constants for a mass of 1 [g/mol / s^2] between the cells of a layer that is "thick" lattice constants thick, with
    four atoms for each, because these forces reach further than those of the potentials: about one lattice constant in a box
    of 64 atoms, and two in one of 5 x 5 x 5 primitive cells

    No pair is left out, since that changes the transverse waves a lot. Images of an atom at the same distance share its
    force constant. How they share it is a matter of choice, so one that lies beyond the next layer gives its part to the
    others.
    """

    if len(fc2) != len(xyz):
        raise ValueError("full force constants are needed")
    turn = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)  # Rows: x, y and z of CRYSTALS.py
    basis = np.array([[0, 0, 0], [1, 1, 1], [0, 2, 2], [1, 3, 3]]) * a / 4  # In the axes of the cube
    basis = np.concatenate([basis + [0, 0, n * a] for n in range(thick)])
    size = 3 * len(basis)
    inside = basis @ np.linalg.inv(box)
    start = next(i for i, x in enumerate(xyz) if any(np.allclose((x + inside[1] - y + 0.5) % 1, 0.5, atol=1e-4) for y in xyz))
    around = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing='ij'), -1).reshape(-1, 3) @ box
    keys, blocks = {}, []
    for row, site in enumerate(basis):
        i = np.flatnonzero([np.allclose((x - xyz[start] - inside[row] + 0.5) % 1, 0.5, atol=1e-4) for x in xyz])[0]
        for j in range(len(xyz)):
            images = (xyz[j] - xyz[i]) @ box + around
            length = np.linalg.norm(images, axis=1)
            images = images[length < length.min() + 1e-3]
            places = [place(site + away, basis, [a, a, thick * a]) for away in images]
            places = [(steps, column) for steps, column in places if abs(steps[2]) < 2]
            for key, column in places:
                if key not in keys:
                    keys[key] = len(blocks)
                    blocks.append(np.zeros((size, size)))
                part = turn @ fc2[i, j] @ turn.T / len(places)
                blocks[keys[key]][3 * row:3 * row + 3, 3 * column:3 * column + 3] += part
            if not places:
                raise ValueError("the forces reach further than the next layer")
    steps = np.array(list(keys))
    vectors = steps * [a / np.sqrt(2), a / np.sqrt(2), thick * a]
    # eV / angstrom^2 to g/mol / s^2
    np.savez_compressed(file, blocks=np.array(blocks) / EV * 1e24, vectors=vectors, steps=steps[:, 2], basis=basis @ turn.T,
                        a=a)


def place(target, basis, size):
    """Steps to the cell of an atom at "target" [angstrom], in the axes of the cube, and its site"""
    for column, other in enumerate(basis):
        x, y, z = target - other
        steps = np.array([x - y, x + y, z]) / size
        if np.allclose(steps, np.rint(steps), atol=1e-3):
            return tuple(np.rint(steps).astype(int)), column
    raise ValueError("an atom is not on the lattice")


def both(folder):
    """Silicon and germanium of almaBTE for a mass of 1 g/mol, both drawn on their mean lattice constant, and as silicon()"""
    data = [np.load(folder / f'{name}.almabte.npz') for name in ('silicon', 'germanium')]
    a = np.mean([one['a'] for one in data])
    crystals = [Crystal(one['blocks'], one['vectors'] * a / one['a'], one['steps']) for one in data]
    return crystals, data[0]['basis'] * a / data[0]['a'], float(a)


def silicon(name, folder):
    """Crystal for a mass of 1 g/mol, positions of its sites and lattice constant"""
    if name in LATTICE:
        xyz, box = bulk(name)
        values = 1e24 * np.fromfile(folder / f'hessian.{name}').reshape(3 * len(xyz), -1) * MASSES[0]
        return crystal_from_hessian(values, xyz, box, 2, BULK_CELLS ** 2, 2), xyz[:2], LATTICE[name]
    if name == 'almabte':  # On the same lattice as "sige", so that only the forces differ
        crystals, basis, a = both(folder)
        return crystals[0], basis, a
    data = np.load(folder / f'silicon.{name}.npz')
    return Crystal(data['blocks'], data['vectors'], data['steps']), data['basis'], float(data['a'])


def interface(name, kind, cells, folder=Path('.')):

    """The Interface for a kind of disorder"""

    if name == 'sige':
        crystals, basis, a = both(folder)
    else:
        one, basis, a = silicon(name, folder)
        crystals = one,
    plane = a * np.array(CELLS['001']['plane'])
    thin = len(basis) // 2  # Layers of CRYSTALS.py in a layer of these force constants
    half = int(np.ceil((MARGIN + np.ceil(reach(kind) / (a / 2))) / thin))
    lift = crystals[0].vectors[crystals[0].steps == 1][0]
    corner = np.stack(np.meshgrid(range(cells), range(cells), indexing='ij'), -1).reshape(-1, 2) @ plane
    origin = np.pad(corner, ((0, 0), (0, 1))) + np.arange(2 * half)[:, None, None] * lift
    positions = (origin[:, :, None] + basis).reshape(-1, 3)
    middle = half * thin * a / 2 - a / 8
    upper = upper_sites(kind, positions, middle, plane * cells, np.random.default_rng(numbers(kind)[1]))

    build = joined_interface if len(crystals) == 2 else mass_interface

    return build(*crystals, basis, plane, cells, 2 * half, upper, MASSES)


if __name__ == '__main__':
    if sys.argv[1] == 'data':
        points, vectors = bulk(sys.argv[2])
        write(f'data.silicon.{sys.argv[2]}', points, np.ones(len(points), dtype=int), vectors, MASSES[:1])
    elif sys.argv[1] == 'dft':
        from_dft(*sys.argv[2:4])
    elif sys.argv[1] == 'almabte':
        from_almabte(*sys.argv[2:4])
    else:
        source, disorder, size = sys.argv[2], sys.argv[3], int(sys.argv[4])
        table = total(interface(source, disorder, size), 0, 24 // size, STEP)
        np.savetxt(f'total.{source}{size}-001-{disorder}-0.csv', table, delimiter=',', fmt='%.6f', comments='',
                   header='frequency_THz,transmission_1/nm2,modes_silicon_1/nm2,modes_other_1/nm2')
