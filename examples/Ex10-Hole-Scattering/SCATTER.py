"""
Send wavepackets that are localized in all three directions at cylindrical holes in 3C-SiC

usage: SCATTER.py crystal                writes data.crystal for the force constants
       SCATTER.py holes <structure>      writes data.<structure>, a slab of two cells along y, for in.relax
       SCATTER.py packet <case>          writes data.<case> for in.packet and prints its variables
       SCATTER.py analyse <case> <folder>    reads maps, frames and log of in.packet and writes tables to <folder>

A case is <structure>-<polarization>[-gap], such as large2-L: STRUCTURES and POLARIZATIONS hold the choices. "gap" starts
the packet between the holes. x, y and z are the cubic axes. The holes run along y and the packet travels along z.
Lengths are in angstrom, wave vectors in 1/angstrom, times in ps and energies in eV.
"""

import sys
from pathlib import Path

import numpy as np

from interfacephonons.hole_scattering import absorbing_layers, cut_holes, energy_budget
from interfacephonons.interface_conductance import crystal_from_hessian
from interfacephonons.lammps_io import read_dump, write_data
from interfacephonons.wavepacket_3d import wavepacket_3d

LATTICE = 4.32105957   # Of SiC with this potential, at zero pressure
MASSES = np.array([28.08, 12.011])
FCC = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]) / 2   # In the order of wavepacket_3d
BASIS = np.array([[0, 0, 0], [1, 1, 1]]) / 4
SIZE = np.array([48, 18, 76])   # Cubic cells of the box
LAYER, SPEED = 10, 101          # Cells of the absorbing layer on each side, and speed of the longitudinal waves
MIDDLE, START, HOLES = 24, 19, (31, 53)  # Cells: x of the packet and the holes, z of the packet and of the holes
RADII = {'none': 0, 'small': 8.0, 'large': 16.0}
STRUCTURES = {'none': ('none', 0), 'small': ('small', 1), 'large': ('large', 1), 'small2': ('small', 2),
              'large2': ('large', 2)}  # Radius and number of holes
POLARIZATIONS = {'L': 2, 'T': 1}  # Band. T moves along y, the axis of the holes
CENTER = np.array([0, 0, 0.6])  # q_o
SIGMA = 0.08                    # Along and across, so the energy starts 8.8 angstrom wide
AMPLITUDE = 1e-3                # Largest displacement
TIME = 4.0
STEP, EVERY, SHOT = 0.002, 10, 125   # Time step, steps of a map and of a frame
MAPS = 5                        # Every fifth map is kept, one for each 0.1 ps
PICTURES = {'L': (0, 0.5, 1.0, 1.5, 2.0), 'T': (0, 0.75, 1.25, 2.0, 2.75)}  # Times of the 3D pictures, multiples of SHOT
SHOWN = 4e-5                    # Atoms that move less are not in the 3D pictures
SHIFT = LATTICE / 8             # Of all atoms along each axis, so that none is on the edge of a column of the maps


def sites(cells):
    """Atoms of a box of perfect crystal, sorted by cubic cell (z is the slowest), lattice point and site, and types"""
    corner = np.stack(np.meshgrid(*[range(n) for n in cells[::-1]], indexing='ij'), -1).reshape(-1, 3)[:, ::-1]
    positions = (corner[:, None, None] + FCC[:, None] + BASIS).reshape(-1, 3) * LATTICE

    return positions, np.tile([1, 2], len(positions) // 2)


def centers(structure):
    """x and z of the holes"""
    return np.array([[MIDDLE, z] for z in HOLES[:STRUCTURES[structure][1]]]).reshape(-1, 2) * LATTICE


def slab(structure):
    """Atoms of a slab with holes: positions in the perfect crystal, types and which atoms of the slab stay"""
    cells = np.array([SIZE[0], 2, SIZE[2]])
    positions, types = sites(cells)
    kept = cut_holes(positions, cells * LATTICE, centers(structure), RADII[STRUCTURES[structure][0]])

    return positions, types, kept, cells * LATTICE


def crystal():
    """Force constants of the crystal, from the hessian of 4 x 4 x 4 cubic cells"""
    cells = 4
    positions, _ = sites([cells] * 3)
    hessian = np.fromfile('hessian.crystal').reshape([3 * len(positions)] * 2) * 1e24

    return crystal_from_hessian(hessian, positions, cells * LATTICE * np.eye(3), 2, 4 * cells ** 2, 2)


def limits(box):
    return np.column_stack([np.zeros(3), box])


def relaxed(structure):
    """Displacement of each atom of the slab from the perfect crystal, 0 for the atoms that are cut out"""
    ideal, _, kept, box = slab(structure)
    shift = np.zeros_like(ideal)
    shift[kept] = next(read_dump(f'dump.{structure}'))['atoms'][:, 2:5] - ideal[kept]

    return shift - box * np.round(shift / box)


def write_holes(structure):

    """
    The slab for in.relax. Two holes start from the relaxed single one and a copy of it, so that all have the same surface
    """

    positions, types, kept, box = slab(structure)
    if STRUCTURES[structure][1] == 2:
        single = relaxed(STRUCTURES[structure][0])
        # The slab is sorted by cell with z as the slowest, so a roll moves everything along z
        positions = positions + single + np.roll(single, (HOLES[1] - HOLES[0]) * 16 * SIZE[0], axis=0)
        near = np.zeros(len(positions), dtype=bool)
    else:
        near = np.hypot(*(positions[:, [0, 2]] - centers(structure)).T) < RADII[STRUCTURES[structure][0]] + 4
    # Types 3 and 4 are the silicon and carbon atoms at the surface, which in.relax displaces at random
    write_data(f'data.{structure}', limits(box), np.zeros(3), (types + 2 * near)[kept], positions[kept],
               np.zeros((kept.sum(), 3)), np.tile(MASSES, 2))


def at_rest(structure):

    """
    The box with relaxed holes: which atoms of the perfect box stay, and their positions
    """

    positions, _ = sites(SIZE)
    if STRUCTURES[structure][1] == 0:
        return np.ones(len(positions), dtype=bool), positions
    kept, shift = slab(structure)[2], relaxed(structure)
    # Atom of the slab for each atom of the box: the same place, with y modulo two cells
    n = np.stack(np.meshgrid(*[range(n) for n in SIZE[::-1]], indexing='ij'), -1).reshape(-1, 3)[:, ::-1]
    cell = n[:, 0] + SIZE[0] * (n[:, 1] % 2 + 2 * n[:, 2])
    index = (8 * cell[:, None] + np.arange(8)).ravel()

    return kept[index], (positions + shift[index])[kept[index]]


def split(case):
    """Structure, polarization and whether the packet starts in the gap"""
    structure, polarization, *rest = case.split('-')
    return structure, polarization, rest == ['gap']


def packet(case):
    _, polarization, gap = split(case)
    start = np.array([MIDDLE, SIZE[1] / 2, np.mean(HOLES) if gap else START]) * LATTICE

    return wavepacket_3d(crystal(), BASIS * LATTICE, MASSES, LATTICE * np.eye(3), SIZE, CENTER, (SIGMA, SIGMA),
                         POLARIZATIONS[polarization], start, max_displacement=AMPLITUDE)


def write_packet(case):

    structure, polarization, _ = split(case)
    kept, positions = at_rest(structure)
    wave = packet(case)
    box = SIZE * LATTICE
    ideal = wave['positions']
    assert np.allclose(ideal, sites(SIZE)[0])
    rate = absorbing_layers(ideal, box, LAYER * LATTICE, SPEED)
    path = f'data.{case}'
    write_data(path, limits(box), np.zeros(3), np.tile([1, 2], len(ideal) // 2)[kept], positions + SHIFT,
               wave['velocities'][kept], MASSES)
    with open(path, 'a') as file:
        file.write('\nStart\n\n')
        table = np.column_stack([rate, wave['displacements']])[kept]
        file.writelines(f'{i} {g:.8g} {x:.10e} {y:.10e} {z:.10e}\n' for i, (g, x, y, z) in enumerate(table, 1))
    steps = round(TIME / STEP)
    print(f'-var dt {STEP} -var every {EVERY} -var cell {LATTICE} -var shot {SHOT} -var steps {steps}')


def read_maps(path):

    """
    Steps, and maps of the kinetic energy [eV] and dissipated power [eV/ps] from fix ave/chunk, with the axes time, x, z
    """

    steps, maps = [], []
    with open(path) as file:
        for line in file:
            if line.startswith('#'):
                continue
            step, count, _ = line.split()
            rows = np.array([file.readline().split()[-2:] for _ in range(int(count))], dtype=float)
            steps.append(int(step))
            maps.append(rows.reshape(SIZE[0], SIZE[2], 2))
    maps = np.array(maps)

    return np.array(steps), maps[..., 0], maps[..., 1]


def read_log(path):
    """Columns of the last run in a LAMMPS log: step, time [ps], kinetic energy and energy above rest [eV]"""
    rows, inside = [], False
    for line in Path(path).read_text().splitlines():
        if line.split()[:2] == ['Step', 'Time']:
            rows, inside = [], True
        elif line.startswith('Loop time'):
            inside = False
        elif inside:
            rows.append(line.split())

    return np.array(rows, dtype=float).T


def analyse(case):

    """
    Shares of the energy of the packet over time and maps, all as shares of the energy at the start

    Returns a table with the columns time, reflected, transmitted, sideways, inside, between, column and closure, and the
    maps of the kinetic energy (time, x, z) and of the absorbed energy (x, z). "between" is the energy between the axes of
    the two places for holes, outside the absorbing layers. "column" is the part of it that is within the radius of the
    large hole from the line between them, and outside the holes. "closure" is all energy that the maps account for, over
    the energy that LAMMPS had at the start.
    """

    structure, _, _ = split(case)
    steps, kinetic, power = read_maps(f'maps.{case}')
    log = read_log(f'log.{case}')
    start = log[3, 0]
    kinetic, power = kinetic / start, power / start
    middle = (np.arange(max(SIZE)) + 0.5) * LATTICE - SHIFT
    x, z = middle[:SIZE[0]], middle[:SIZE[2]]
    absorbed = np.cumsum(power, axis=0) * EVERY * STEP
    # The maps are means over the steps before, so the absorbed energy belongs to the end of them
    axes = centers(structure)[:, 1] if STRUCTURES[structure][1] else np.array([HOLES[0] * LATTICE])
    slabs = (z > HOLES[0] * LATTICE) & (z < HOLES[1] * LATTICE)
    inner = (x > LAYER * LATTICE) & (x < (SIZE[0] - LAYER) * LATTICE)
    line = np.abs(x - MIDDLE * LATTICE) < RADII['large']
    rows = []
    for i, step in enumerate(steps):
        budget = energy_budget(absorbed[i], kinetic[i], z, axes)
        total = budget.pop('total')
        rows.append([step * STEP, *budget.values(), 2 * kinetic[i][np.ix_(inner, slabs)].sum(),
                     2 * kinetic[i][np.ix_(line, slabs)].sum(), total])

    return np.array(rows), kinetic, absorbed[-1]


def waves(case):

    """
    Atoms that move at the times in PICTURES, for 3D pictures: number of the picture, position in 0.01 angstrom and
    displacement in 1e-7 angstrom, along z for the longitudinal packet and along y for the transverse one. Only the half
    of the crystal behind the plane through the center of the packet
    """

    structure, polarization, _ = split(case)
    _, positions = at_rest(structure)
    behind = positions[:, 1] >= SIZE[1] / 2 * LATTICE
    result = []
    for frame in read_dump(f'frames.{case}'):
        time = round(frame['step'] * STEP, 6)
        if time not in PICTURES[polarization]:
            continue
        moved = frame['atoms'][:, {'L': 3, 'T': 2}[polarization]]
        shown = behind & (np.abs(moved) > SHOWN)
        number = np.full((shown.sum(), 1), PICTURES[polarization].index(time))
        result.append(np.hstack([number, np.round(100 * positions[shown]), np.round(1e7 * moved[shown, None])]))
    result = np.vstack(result).astype(np.int16)

    return dict(picture=result[:, 0].astype(np.int8), position=result[:, 1:4], displacement=result[:, 4])


def tables(case, folder):

    """
    Write <case>-time.csv, <case>-maps.npz and <case>-wave.npz. The first two are described in analyse; the maps are the
    mean kinetic energy at every MAPS-th step of the table, and the absorbed energy, in units of 1e-7. For the third, see
    waves
    """

    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    rows, kinetic, absorbed = analyse(case)
    header = 'time_ps,reflected,transmitted,sideways,inside,between,column,closure'
    np.savetxt(folder / f'{case}-time.csv', rows, fmt='%.6g', delimiter=',', header=header, comments='')
    code = [np.round(1e7 * a).astype(np.int32) for a in (kinetic[MAPS - 1::MAPS], absorbed)]
    np.savez_compressed(folder / f'{case}-maps.npz', time=rows[MAPS - 1::MAPS, 0], kinetic=code[0], absorbed=code[1])
    np.savez_compressed(folder / f'{case}-wave.npz', **waves(case))
    print(case, dict(zip(header.split(','), np.round(rows[-1], 4))))


if __name__ == '__main__':
    if sys.argv[1] == 'crystal':
        xyz, kinds = sites([4] * 3)
        write_data('data.crystal', limits(4 * LATTICE * np.ones(3)), np.zeros(3), kinds, xyz, np.zeros_like(xyz), MASSES)
    elif sys.argv[1] == 'holes':
        write_holes(sys.argv[2])
    elif sys.argv[1] == 'packet':
        write_packet(sys.argv[2])
    elif sys.argv[1] == 'analyse':
        tables(sys.argv[2], sys.argv[3])
