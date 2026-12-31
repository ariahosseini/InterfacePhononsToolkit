"""
Send packets that are localized in all three directions through silicon and at a Si/Ge interface

usage: PACKET.py <name>             in the folder with the files that Example 8 makes for ge-001-cold
       PACKET.py <name> <folder>    reads final.<name> and frames.<name> of in.packet and writes tables to <folder>

The first form writes data.<name> for in.packet and prints the time to run [ps]. CASES holds the packets. Lengths are in
angstrom, wave vectors in 1/angstrom, times in ps and velocities in angstrom/ps. At the interface, x is [110] and z is
[001] of both crystals. In silicon alone, x, y and z are the cubic axes.
"""

import gzip
import sys
from pathlib import Path

import numpy as np
from CRYSTALS import CELLS
from INTERFACE import BULK_CELLS, BULK_LAYERS, load, read_box
from scipy.spatial import cKDTree

from interfacephonons.lammps_io import read_dump, write_data
from interfacephonons.wavepacket_3d import crystal_from_files, packet_moments, packet_transmission, wavepacket_3d

CASES = {  # Interface, center q_o, band (0 and 1 transverse, 2 longitudinal), time (a multiple of 4 steps)
    'bulk-L': (False, (0.15, 0.10, 0.35), 2, 1.0),
    'bulk-T111': (False, (0.22, 0.22, 0.22), 0, 1.6),
    'ge-L0': (True, (0, 0, 0.40), 2, 2.8),
    'ge-L35': (True, (0.25, 0, 0.35), 2, 4.0),
    'ge-T0': (True, (0, 0, 0.40), 0, 3.4),
    'ge-T35': (True, (0.25, 0, 0.35), 0, 4.0)}
SIGMA = 0.05       # Of the packets along and across q_o [1/angstrom], so the energy starts 14 angstrom wide
AMPLITUDE = 5e-4   # Largest displacement [angstrom]
MASS, HEAVY = 28.08, 72.61
STEP = 0.002       # Of in.packet [ps]
EV = 1.0364269e-4  # g/mol angstrom^2/ps^2
SILICON = 5.432
BULK, INTERFACE = (28, 28, 34), 32  # Cubic cells of silicon alone, and copies of the box of Example 8 along x and y
BOX = 'ge-001-cold'
SHOWN = 0.08        # Atoms that move less than this share of AMPLITUDE are not in the 3D pictures
KINDS = {'transverse': slice(0, 2), 'longitudinal': slice(2, 3), 'optical': slice(3, None)}  # By frequency
FILES = Path(__file__).resolve().parents[1] / 'Ex1-Phonon-Wavepacket' / 'Datafiles'


def in_silicon(name):
    """The packet in silicon alone: arguments of wavepacket_3d"""
    _, center, band, _ = CASES[name]
    crystal, basis = crystal_from_files(FILES / 'Si-hessian-mass-weighted-hessian.d', FILES / 'data.Si-unwrapped', 54, 2,
                                        14, 9)
    return dict(crystal=crystal, basis=basis, masses=[MASS] * 2, cell=SILICON * np.eye(3), replication=BULK,
                wave_vector=center, sigma=(SIGMA, SIGMA), band=band, start=SILICON * np.array(BULK) / 2,
                max_displacement=AMPLITUDE)


def at_interface(name):

    """
    The packet in the middle of the silicon of the relaxed Si/Ge box: arguments of wavepacket_3d, the Interface, positions
    and types of the box, its box vectors and the height of the interface
    """

    _, center, band, _ = CASES[name]
    interface, _ = load(BOX, 0)
    _, direction, positions, types, box, sides = read_box(BOX)
    # The crystal as in interfacephonons.interface_conductance: one cell of a layer, two layers make a cell with straight edges
    frame = next(read_dump(f'dump.{BOX}-0-lower'))
    sites, origin = len(CELLS[direction]['sites']), 2 * BULK_CELLS ** 2 * len(CELLS[direction]['sites'])
    basis = frame['atoms'][origin:origin + sites, 2:5] - frame['atoms'][origin, 2:5]
    thickness = np.diff(frame['bounds'][2, :2])[0] / BULK_LAYERS[direction]
    layers = len(sides[0].atoms)
    cell = np.diag([box[0, 0], box[1, 1], 2 * thickness])
    middle = layers // 2 // 2 * 2
    # The lattice point of the first atom of the layer in the middle
    lattice = np.append(sides[0].points[middle, 0], positions[sides[0].atoms[middle, 0], 2]) - [0, 0, middle * thickness]
    edge = (positions[sides[0].atoms[-1], 2].max() + positions[sides[1].atoms[0], 2].min()) / 2
    start = np.array([INTERFACE * box[0, 0] / 2, INTERFACE * box[1, 1] / 2, middle * thickness])

    return (dict(crystal=interface.crystals[0], basis=basis, masses=[MASS] * 2, cell=cell,
                 replication=(INTERFACE, INTERFACE, layers // 2), wave_vector=center, sigma=(SIGMA, SIGMA), band=band,
                 start=start, max_displacement=AMPLITUDE),
            interface, thickness, positions, types, box, lattice, edge)


def prepare(name):

    if not CASES[name][0]:
        setup = in_silicon(name)
        packet = wavepacket_3d(**setup)
        size = SILICON * np.array(BULK)
        limits = np.column_stack([np.zeros(3), size])
        write_data(f'data.{name}', limits, np.zeros(3), np.ones(len(packet['positions']), dtype=int),
                   packet['positions'] + packet['displacements'], packet['velocities'], np.array([MASS, HEAVY]))
        return

    setup, _, _, positions, types, box, lattice, _ = at_interface(name)
    packet = wavepacket_3d(**setup)
    corner = np.stack(np.meshgrid(range(INTERFACE), range(INTERFACE), indexing='ij'), -1).reshape(-1, 2) * np.diag(box)[:2]
    everywhere = (positions[:, None] + np.pad(corner, ((0, 0), (0, 1)))).reshape(-1, 3)
    kinds = np.repeat(types, len(corner))
    silicon = np.flatnonzero(kinds == 1)
    # Which atom of the perfect crystal each one is. Far from the interface, where the packet is, they are equal
    size = np.diag(box) * [INTERFACE, INTERFACE, 1]
    perfect = packet['positions'] + lattice
    distance, partner = cKDTree(perfect % size, boxsize=size).query(everywhere[silicon] % size)
    assert len(np.unique(partner)) == len(silicon) == len(perfect) and distance.max() < 0.3
    moved, velocities = everywhere.copy(), np.zeros_like(everywhere)
    moved[silicon] += packet['displacements'][partner]
    velocities[silicon] = packet['velocities'][partner]
    limits = np.column_stack([np.zeros(3), size])
    write_data(f'data.{name}', limits, np.zeros(3), kinds, moved, velocities, np.array([MASS, HEAVY]))


def modes(crystal, points):
    """Angular frequencies [rad/ps], eigenvectors and group velocities of all modes. For the shapes, see packet_waves"""
    matrix = crystal.matrix(points)
    value, vector = np.linalg.eigh((matrix + matrix.conj().transpose(0, 2, 1)) / 2)
    omega = np.sqrt(np.clip(value, 0, None)) * 1e-12
    phases = np.exp(1j * points @ crystal.vectors.T)
    velocity = np.empty(omega.shape + (3,))
    for axis in range(3):
        slope = 1e-24j * np.tensordot(phases * crystal.vectors[:, axis], crystal.blocks, 1)
        velocity[..., axis] = np.einsum('qan,qab,qbn->qn', vector.conj(), slope, vector, optimize=True).real

    return omega, vector, velocity / np.maximum(2 * omega, 1e-9)[..., None]


def beams(crystal, wave_vector, omega, thickness):

    """
    Refraction: modes with the angular frequency omega [rad/ps] and the in-plane part of wave_vector that travel up, as
    rows of height of the wave vector [1/angstrom], number of the band by frequency, and group velocity
    """

    height = np.linspace(-np.pi, np.pi, 4001) / thickness
    points = np.column_stack([np.tile(wave_vector[:2], (len(height), 1)), height])
    frequency, _, velocity = modes(crystal, points)
    here, band = np.nonzero(np.diff(np.sign(frequency - omega), axis=0))
    kept = velocity[here, band, 2] > 0

    return np.column_stack([height[here], band, velocity[here, band]])[kept]


def mode_energy(crystal, side, displacement, velocity, mass, box):

    """
    Energy [eV] and group velocity of all modes in one crystal of the box, from the displacements [angstrom] and
    velocities of its atoms, sorted by layer, copy along x, copy along y, site and component

    A wave exp(i(q.r - omega t)) has the velocity -i omega u, so omega u + i v leaves out the waves that travel the other
    way
    """

    layers = len(side.atoms)
    lateral = 2 * np.pi * np.fft.fftfreq(INTERFACE, 1 / INTERFACE) / (INTERFACE * box[0, 0])
    k = np.stack(np.meshgrid(lateral, lateral, indexing='ij'), -1).reshape(-1, 2)
    kz = 2 * np.pi * np.arange(layers) / (layers * side.thickness)
    points = np.column_stack([np.repeat(k, layers, axis=0), np.tile(kz, len(k))])
    omega, vector, speed = modes(crystal, points)

    def spectrum(field):
        field = np.fft.fft2(field.reshape(layers, INTERFACE, INTERFACE, -1), axes=(1, 2)).reshape(layers, len(k), -1)
        field = field * np.exp(-1j * side.points[:, 0] @ k.T)[:, :, None]
        field = np.fft.fft(field, axis=0).transpose(1, 0, 2).reshape(len(points), -1)  # Layer l is at l * thickness
        return np.einsum('qan,qa->qn', vector.conj(), field)

    amplitude = omega * spectrum(displacement) + 1j * spectrum(velocity)

    return EV * mass * np.abs(amplitude) ** 2 / (2 * len(points)), speed


def moments(name, folder=Path('.')):

    """
    A packet in silicon alone: one row for each frame with the time, the way of the center of the kinetic energy and its
    standard deviation along x, y and z [angstrom] in LAMMPS, the same for the exact harmonic motion, and the distance
    between both motions in units of their size
    """

    setup, rows = in_silicon(name), []
    size = SILICON * np.array(BULK)
    near = setup['start']
    for frame in read_dump(folder / f'frames.{name}'):
        time = frame['step'] * STEP
        exact = wavepacket_3d(**setup, time=time)
        displacement = frame['atoms'][:, 2:5] - exact['positions']
        velocity = frame['atoms'][:, 5:8]
        row = [time]
        for v in (velocity, exact['velocities']):
            center, covariance = packet_moments(exact['positions'], np.sum(v ** 2, axis=1), np.diag(size), near)
            row += [*(center - setup['start']), *np.sqrt(np.diag(covariance))]
        near = center
        away = displacement - displacement.mean(axis=0) - exact['displacements']
        rows.append([*row, np.linalg.norm(away) / np.linalg.norm(exact['displacements'])])

    return np.array(rows)
def collision(name, folder=Path('.')):

    """
    A packet at the interface: the row of collisions.csv, the rows of beams.csv and maps of the kinetic energy

    The maps hold the share of each square of two layers along z and one cell along x, summed over y, with the axes
    frame, z and x
    """

    setup, interface, thickness, positions, types, box, _, edge = at_interface(name)
    packet = wavepacket_3d(**setup)
    expected, _ = packet_transmission(interface, packet['waves'], setup['basis'], thickness)
    share, speed = packet['waves'].energy(), packet['waves'].group_velocity()[0]
    omega = 1e-12 * np.sum(share * packet['waves'].frequency)
    sides = read_box(BOX)[-1]
    corner = np.stack(np.meshgrid(range(INTERFACE), range(INTERFACE), indexing='ij'), -1).reshape(-1, 2) * np.diag(box)[:2]
    rest = positions[:, None] + np.pad(corner, ((0, 0), (0, 1)))
    masses = np.array([MASS, HEAVY])[types - 1]
    # Every square of the maps is two layers thick and one cell wide, so all hold the same number of atoms
    order = np.concatenate([side.atoms.ravel() for side in sides])
    layer = np.empty(len(order), dtype=int)
    layer[order] = np.repeat(np.arange(len(order) // len(sides[0].atoms[0])), len(sides[0].atoms[0]))
    column = np.floor(rest[..., 0] / box[0, 0] + 0.25).astype(int) % INTERFACE
    square = (layer[:, None] // 2 * INTERFACE + column).ravel()

    maps, energies = [], []
    for frame in read_dump(folder / f'frames.{name}'):
        displacement = frame['atoms'][:, 2:5].reshape(rest.shape) - rest
        velocity = frame['atoms'][:, 5:8].reshape(rest.shape)
        kinetic = masses[:, None] * np.sum(velocity ** 2, axis=2)
        maps.append(np.bincount(square, kinetic.ravel()).reshape(-1, INTERFACE) / kinetic.sum())
        # Sorted by layer, copy along x, copy along y and site
        energies.append([mode_energy(crystal, side, *(field[side.atoms].transpose(0, 2, 1, 3)
                                                      for field in (displacement, velocity)), mass, box)
                         for crystal, side, mass in zip(interface.crystals, sides, (MASS, HEAVY))])
    before, after = energies[0][0][0].sum(), energies[-1]
    passed = kinetic[types == 2].sum() / kinetic.sum()
    print(name, 'modes:', [round(float(energy.sum() / before), 4) for energy, _ in after])

    rows = []
    for number, (energy, velocity) in enumerate(after):
        for kind, bands in KINDS.items():
            part, way = energy[:, bands] / before, velocity[:, bands]
            part = part * (np.sign(way[..., 2]) == (1 if number else -1))
            if part.sum() > 1e-3:
                mean = np.einsum('qn,qna->a', part, way) / part.sum()
                rows.append([name, ('reflected', 'transmitted')[number], kind, part.sum(), *mean])
    row = [name, omega / (2 * np.pi), *setup['wave_vector'], *speed, passed, expected, sum(r[3] for r in rows)]

    return row, rows, np.array(maps), edge


def wave(name, folder=Path('.')):

    """
    Displacements for 3D pictures of a packet at the interface, in small integers

    "position" holds z, x and y in units of 0.01 angstrom, "displacement" the part along the polarization of the packet
    in units of 2e-8 angstrom, and "frame" the number of the frame. The half of the box with y above the center of the
    packet is kept, so that the pictures show a cut through it. "polarization" is a unit vector along x, y and z.
    """

    setup, _, _, positions, _, box, _, _ = at_interface(name)
    motion = wavepacket_3d(**setup)['displacements']
    polarization = np.linalg.eigh(motion.T @ motion)[1][:, -1]
    polarization *= np.sign(polarization[np.argmax(np.abs(polarization))])
    corner = np.stack(np.meshgrid(range(INTERFACE), range(INTERFACE), indexing='ij'), -1).reshape(-1, 2) * np.diag(box)[:2]
    rest = (positions[:, None] + np.pad(corner, ((0, 0), (0, 1)))).reshape(-1, 3)
    size = np.diag(box) * [INTERFACE, INTERFACE, 1]
    parts = []
    for number, frame in enumerate(read_dump(folder / f'frames.{name}')):
        along = (frame['atoms'][:, 2:5] - rest) @ polarization
        kept = (np.abs(along) > SHOWN * AMPLITUDE) & (rest[:, 1] % size[1] >= setup['start'][1])
        parts.append((np.full(kept.sum(), number), (rest[kept] % size)[:, [2, 0, 1]], along[kept]))
    frame, position, along = (np.concatenate(part) for part in zip(*parts))

    return dict(frame=frame.astype(np.uint8), position=np.round(100 * position).astype(np.uint16),
                displacement=np.round(along / 2e-8).astype(np.int16), polarization=polarization)


def drift(name, folder=Path('.')):
    """Largest change of the total energy during a run in LAMMPS, in units of the energy of the packet"""
    rows = [line.split() for line in (folder / f'log.{name}').read_text().splitlines()]
    first = max(i for i, row in enumerate(rows) if row[:2] == ['Step', 'KinEng'])
    values = []
    for row in rows[first + 1:]:
        if not row[0].isdigit():
            break
        values.append([float(x) for x in row[1:4]])
    kinetic, _, change = np.transpose(values)

    return np.abs(change).max() / (2 * kinetic[1:].mean())  # Half of the energy of a packet is kinetic


def analyse(name, tables, folder=Path('.')):

    """
    Write the tables of one run to a folder

    <name>.csv — in silicon alone: time, way of the center and standard deviation of the kinetic energy along x, y and z,
        in LAMMPS and for the exact harmonic motion, and the distance between both motions in units of their size
    <name>-packet.csv — at the interface: mean frequency [THz], center of the packet, its group velocity, the share of the
        kinetic energy that has passed, the same from the Green's function, and the sum over all outgoing modes
    <name>-beams.csv — energy and mean group velocity of the outgoing modes, and the velocity that refraction gives for
        the center of the packet, which is empty if there is no such mode
    <name>-wave.npz — displacements for 3D pictures, see wave
    <name>-map.csv.gz — frame, number of the square along z and x, and its share of the kinetic energy. A square is two
        layers thick and one cell of the interface wide
    """

    axes = [f'{a}_angstrom_per_ps' for a in ('vx', 'vy', 'vz')]
    if not CASES[name][0]:
        columns = [f'{kind}_{what}_{a}' for kind in ('lammps', 'exact') for what in ('way', 'width') for a in 'xyz']
        rows = moments(name, folder)
        np.savetxt(tables / f'{name}.csv', rows, '%.6g', ',', header=','.join(['time_ps', *columns, 'distance']),
                   comments='')
        print(name, 'distance', rows[-1, -1], 'drift', drift(name, folder))
        return
    row, rows, maps, edge = collision(name, folder)
    setup, interface, thickness, _, _, box = at_interface(name)[:6]
    header = ['name', 'frequency_THz', 'qx', 'qy', 'qz', *axes, 'kinetic_share', 'green', 'modes', 'energy_drift', 'edge',
              'time_ps', 'width', 'layer_silicon', 'layer_germanium']
    values = [f'{x:.6g}' for x in (*row[1:], drift(name, folder), edge, CASES[name][-1],
                                      INTERFACE * box[0, 0], *(side.thickness for side in read_box(BOX)[-1]))]
    (tables / f'{name}-packet.csv').write_text(','.join(header) + '\n' + ','.join([name, *values]) + '\n')
    lines = [','.join(['name', 'side', 'kind', 'energy', *axes, *(f'refracted_{a}' for a in axes)])]
    for _, side, kind, energy, *velocity in rows:
        crystal = interface.crystals[side == 'transmitted']
        height = (thickness, read_box(BOX)[-1][1].thickness)[side == 'transmitted']
        found = beams(crystal, setup['wave_vector'], 2 * np.pi * row[1], height)
        found = [b[2:] for b in found if b[1] in range(6)[KINDS[kind]]]
        # Two transverse waves can come out. The one closest to the measured velocity is listed
        up = np.array(velocity) * [1, 1, 1 if side == 'transmitted' else -1]
        best = min(found, key=lambda v: np.linalg.norm(v - up), default=[np.nan] * 3)
        best = np.array(best) * [1, 1, 1 if side == 'transmitted' else -1]
        lines.append(','.join([name, side, kind, *(f'{x:.6g}' for x in (energy, *velocity, *best))]))
    (tables / f'{name}-beams.csv').write_text('\n'.join(lines) + '\n')
    np.savez_compressed(tables / f'{name}-wave.npz', **wave(name, folder))
    print(','.join(header), ','.join([name, *values]), *lines, sep='\n')
    frame, z, x = np.nonzero(maps > 1e-6)
    with gzip.open(tables / f'{name}-map.csv.gz', 'wt') as file:
        np.savetxt(file, np.column_stack([frame, z, x, maps[frame, z, x]]), '%d,%d,%d,%.3g', header='frame,z,x,share',
                   comments='')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        prepare(sys.argv[1])
        print(CASES[sys.argv[1]][-1])
    else:
        Path(sys.argv[2]).mkdir(exist_ok=True)
        analyse(sys.argv[1], Path(sys.argv[2]))
