"""
Cut the interface and the two crystals beside it out of a relaxed box, for the Green's function

usage: INTERFACE.py <case> <0|1>        in the folder with dump.<case>, such as ge-001-cold or sic-111-1

Writes data.<case>-<0|1>-region, -lower and -upper, and the number of atoms that go to in.hessian of each. Interface 0
is the one in the middle of the box, with silicon below. Interface 1 is the one at the ends of the box, with silicon
above. Lengths are in angstrom and force constants in 1/s^2.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from CRYSTALS import CELLS, SYSTEMS, box_vectors, crystal, write

from interfacephonons.interface_conductance import Interface, crystal_from_hessian, normal_bands
from interfacephonons.lammps_io import box_from_bounds, read_dump

# Layers of each crystal in the region. The misfit of Si/SiC still moves atoms 15 angstrom from the interface
DEPTH = {('ge', '001'): (6, 6), ('ge', '110'): (6, 6), ('ge', '111'): (6, 6),
         ('sic', '001'): (7, 8), ('sic', '110'): (5, 6), ('sic', '111'): (6, 8)}
COPIES = {'ge': 3, 'sic': 1}  # Of the box along both in-plane vectors, to tell the images of an atom apart
BULK_CELLS, BULK_LAYERS = 4, {'001': 6, '110': 4, '111': 6}


@dataclass
class Side:
    """The crystal on one side: its index in SYSTEMS, atom ids by layer, lattice points and thickness of a layer"""
    index: int
    atoms: np.ndarray
    points: np.ndarray
    thickness: float


def read_box(case, folder=Path('.')):
    """System, direction, positions, types, box vectors in rows and both crystals"""
    system, direction = case.split('-')[:2]
    setup, cell = SYSTEMS[system], CELLS[direction]
    frame = next(read_dump(Path(folder) / f'dump.{case}'))
    positions, types = frame['atoms'][:, 2:5], frame['atoms'][:, 1].astype(int)
    limits, tilt = box_from_bounds(frame['bounds'])
    box = np.diag(np.diff(limits)[:, 0])
    box[1, 0], box[2, 0], box[2, 1] = tilt
    plane = box[:2, :2]

    sizes = [cells ** 2 * len(cell['sites']) for cells in setup['cells']]
    layers = np.array(setup['layers'][direction])
    extra = len(positions) - sizes @ layers  # Bulk layers that LENGTHEN.py has put in
    if extra:
        layers = np.loadtxt(Path(folder) / f'layers.{case}', dtype=int)
    first, sides = 0, []
    for index, (cells, count, size) in enumerate(zip(setup['cells'], layers, sizes)):
        atoms = first + np.arange(count * size).reshape(count, size)
        middle = count // 2
        step = positions[atoms[middle + cell['repeat']], 2] - positions[atoms[middle], 2]
        _, _, points = crystal(direction, cells, count, plane / cells, 1, (1, 1))
        # In the middle of the crystal the atoms are on its lattice, up to a shift
        shift = np.mean(positions[atoms[middle]].reshape(cells ** 2, -1, 3)[:, 0, :2] - points[middle], axis=0)
        sides.append(Side(index, atoms, points + shift, step.mean() / cell['repeat']))
        first += count * size

    return system, direction, positions, types, box, sides


def pieces(case, which, folder=Path('.')):
    """Atoms of the region from bottom to top, their positions, and the sides below and above"""
    system, direction, positions, _, box, (silicon, other) = read_box(case, folder)
    deep, high = DEPTH[system, direction]
    if which == 0:
        atoms = np.concatenate([silicon.atoms[-deep:].ravel(), other.atoms[:high].ravel()])
        return atoms, positions, (silicon, other)
    positions = positions.copy()
    silicon = Side(silicon.index, silicon.atoms, silicon.points + box[2, :2], silicon.thickness)
    positions[silicon.atoms.ravel()] += box[2]
    atoms = np.concatenate([other.atoms[-high:].ravel(), silicon.atoms[:deep].ravel()])

    return atoms, positions, (other, silicon)


def cut(case, which, folder=Path('.')):

    system, direction, _, types, box, _ = read_box(case, folder)
    plane = box[:2, :2]
    setup = SYSTEMS[system]
    atoms, positions, sides = pieces(case, which, folder)
    copies = COPIES[system]
    corner = np.stack(np.meshgrid(range(copies), range(copies), indexing='ij'), -1).reshape(-1, 2) @ plane
    corner = np.pad(corner, ((0, 0), (0, 1)))
    rest = np.setdiff1d(np.arange(len(positions)), atoms)
    order = np.concatenate([np.tile(atoms, len(corner)), np.tile(rest, len(corner))])
    shift = np.concatenate([np.repeat(corner, len(atoms), axis=0), np.repeat(corner, len(rest), axis=0)])
    write(folder / f'data.{case}-{which}-region', positions[order] + shift, types[order],
          box_vectors(plane * copies, box[2]), setup['masses'])
    print(f'{case}-{which}-region', len(atoms) * len(corner), 0)

    for name, side in zip(('lower', 'upper'), sides):
        small = plane / setup['cells'][side.index]
        layers = BULK_LAYERS[direction]
        xyz, kinds, _ = crystal(direction, BULK_CELLS, layers, small, side.thickness, setup['crystals'][side.index][1])
        write(folder / f'data.{case}-{which}-{name}', xyz, kinds,
              box_vectors(small * BULK_CELLS, [0, 0, layers * side.thickness]), setup['masses'])
        print(f'{case}-{which}-{name}', len(xyz), 1)


def _force_constants(name, folder):
    values = 1e24 * np.fromfile(folder / f'hessian.{name}')
    return values.reshape(int(np.sqrt(len(values))), -1)


def load(case, which, folder=Path('.'), num_qpoints=401):

    """
    The Interface, and for each side the bands at normal incidence: frequency, polarization, wave vector, and the
    heights of the sites in a cell
    """

    folder = Path(folder)
    system, direction, _, types, box, _ = read_box(case, folder)
    plane = box[:2, :2]
    cell, setup = CELLS[direction], SYSTEMS[system]
    sites = len(cell['sites'])
    crystals, bands = [], []
    atoms, positions, sides = pieces(case, which, folder)
    for name, side in zip(('lower', 'upper'), sides):
        frame = next(read_dump(folder / f'dump.{case}-{which}-{name}'))
        xyz = frame['atoms'][:, 2:5]
        height = np.diff(frame['bounds'][2, :2])[0]
        small = box_vectors(plane / setup['cells'][side.index] * BULK_CELLS, [0, 0, height])
        thickness = height / BULK_LAYERS[direction]
        values = _force_constants(f'{case}-{which}-{name}', folder)
        crystals.append(crystal_from_hessian(values, xyz, small, sites, BULK_CELLS ** 2, 2))
        origin = 2 * BULK_CELLS ** 2 * sites
        planes = 2 if direction == '110' else 1  # The lattice has more planes than there are layers
        sublattice = np.tile(cell['sublattice'], len(xyz) // sites)
        bands.append((*normal_bands(values, xyz, small, sublattice, origin, thickness / planes, num_qpoints),
                      xyz[origin:origin + sites, 2] - xyz[origin, 2]))

    copies = COPIES[system]
    corner = np.stack(np.meshgrid(range(copies), range(copies), indexing='ij'), -1).reshape(-1, 2) @ plane
    everywhere = np.concatenate([positions[atoms] + [*shift, 0] for shift in corner])
    lower, upper = sides
    deep, high = DEPTH[system, direction][::1 if which == 0 else -1]
    interface = Interface(*crystals, _force_constants(f'{case}-{which}-region', folder), everywhere, plane * copies,
                          plane, len(atoms), lower.points[-deep], upper.points[high - 1],
                          masses=np.array(setup['masses'])[types[atoms] - 1])

    return interface, bands


def contact_wave(band, bands, direction, cells):
    """
    Angular frequencies [rad/s], waves in the contact layer and their phase from layer to layer, for a wave that travels
    up, at all wave vectors of a band. The complex conjugate and -phase describe the wave that travels down.
    """
    frequency, polarization, wave_vector, heights = bands
    sublattice = CELLS[direction]['sublattice']
    waves = polarization[band][sublattice] * np.exp(1j * np.multiply.outer(heights, wave_vector))[:, None]
    planes = 2 if direction == '110' else 1
    thickness = planes * np.pi / wave_vector[-1]

    return frequency[band], np.tile(waves.reshape(-1, len(wave_vector)), (cells ** 2, 1)), wave_vector * thickness


if __name__ == '__main__':
    cut(sys.argv[1], int(sys.argv[2]), Path('.'))
