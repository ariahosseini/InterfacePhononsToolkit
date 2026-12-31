"""
Packets between rows of pores in silicon, one behind the other, and the heat current autocorrelation of the same crystal

usage, in the folder with the files that run.sh of Example 14 makes for the row <case> (small or narrow):

    STACK.py packets [processes]            writes packets.<case>.<rows>.<gap>.<seed>.csv for all entries of STACKS
    STACK.py correlation [processes] [case] writes correlation.<case>.<name>.csv for all entries of CRYSTALS
    STACK.py maps                           writes map.<case>.<rows>.npz: energy by layer and time of the packet L1.8
    STACK.py write                          writes data.stack for in.packet of Example 14
    STACK.py compare                        reads final.stack and compares every atom with the harmonic motion

A gap is the number of layers of perfect crystal between the relaxed regions of two rows, which are 24 layers thick (small)
or 26 (narrow). A layer is 2.716 angstrom thick. Seed 0 means equal gaps, other seeds vary them at random by up to a third
of 24 layers. Lengths in angstrom, times in ps.
"""

import multiprocessing
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')  # Before numpy: the processes share the cores

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / 'Ex14-Pore-Row'))
from CONDUCTIVITY import lifetimes  # noqa: E402
from STRUCTURE import LATTICE, MASS  # noqa: E402
from TABLE import load  # noqa: E402

from interfacephonons.hole_scattering import absorbing_layers  # noqa: E402
from interfacephonons.lammps_io import read_dump, write_data  # noqa: E402
from interfacephonons.pore_row import RowTable  # noqa: E402
from interfacephonons.pore_stack import (  # noqa: E402
    PoreStack,
    current_correlation,
    evolve,
    follow_rays,
    ray_correlation,
    thermal_correlation,
)

SIGMA = 0.05  # Of the packets [1/angstrom]: their energy starts with a standard deviation of 14 angstrom
PACKETS = {'L3.1': (0.20, (0, 0, 1)), 'L1.8': (0.35, (0, 0, 1)), 'L1.1': (0.55, (0, 0, 1)),
           'T1.4': (0.45, (1, 0, 0))}  # Named by the wavelength [nm]: wave vector along z and direction of motion
OUTER, ABSORBER, SPEED = 140, 100, 85.0  # Layers outside the stack, how many of them absorb, and the fastest wave
STACKS = [(case, rows, 24, 0, time) for case in ('small', 'narrow') for rows, time in ((2, 40), (4, 40), (8, 40))]
STACKS += [(case, 2, gap, 0, 40) for case in ('small', 'narrow') for gap in (72, 120)]
STACKS += [(case, 8, 24, seed, 40) for case in ('small', 'narrow') for seed in (1, 2, 3, 4)]

# Crystals without end: gaps of one period, wave vectors in the positive part of the zone, random states for each. A coarse
# mesh along z would let waves come back after they cross a few periods. Six points stand for 12 periods of 13 nm, and one
# point for two periods of the uneven crystal, with 8 rows each
UNEVEN = (0, 8, 40, 20, 28, 34, 14, 30, 18)
CRYSTALS = {'even': ((24, 0), (2, 8, 6), 4), 'uneven': (UNEVEN, (2, 8, 1), 3)}
TIME = np.linspace(0, 10, 501)
AVERAGE = 11  # Moving average over 0.2 ps, which removes the beats of kinetic and potential energy
TO_SI = 1.380649e-23 * 1e30 * 1e4 * 1e-12  # k_B/angstrom^3 angstrom^2/ps^2 [W/(m K ps)]


def gaps(rows, gap, seed):
    if seed == 0:
        return [gap] * (rows - 1)
    return list(gap + 2 * np.random.default_rng(seed).integers(-(gap // 6), gap // 6 + 1, rows - 1))


def packets(job):

    """
    Four packets that start in the middle gap. For each: energy in this gap, energy between the first and the last row, and
    current in the stack over the current at the start, for waves and for particles
    """

    case, rows, gap, seed, time = job
    stack = PoreStack(load(case), [OUTER, *gaps(rows, gap, seed), OUTER])
    low, high = stack.rows[rows // 2 - 1:rows // 2 + 1]
    start, reach = (low + high) / 2, (high - low) / 2
    first, last = stack.rows[0], stack.rows[-1]
    z = stack.positions[:, 2]
    waves = [stack.packet((0, 0, q), axis, SIGMA, start) for q, axis in PACKETS.values()]
    damping = absorbing_layers(stack.positions, np.array([1e9, 1e9, stack.height]), ABSORBER * stack.crystal.thickness,
                               SPEED, axes=(2,))
    runs = evolve(stack, *(np.transpose([wave[n] for wave in waves]) for n in (0, 1)), time, every=50, damping=damping,
                  inside=(z > first - reach) & (z < last + reach))
    height = (np.arange(runs[0].energy.shape[1]) + 0.5) * stack.crystal.thickness
    table, names = [runs[0].time], ['time_ps']
    for (name, (q, axis)), run in zip(PACKETS.items(), runs):
        rays = follow_rays(stack, (0, 0, q), axis, SIGMA, start, run.time, num=1000, frequencies=16, rng=1)
        inside = (rays.place > first - reach) & (rays.place < last + reach)
        table += [run.energy[:, (height > low) & (height < high)].sum(axis=1),
                  run.energy[:, (height > first) & (height < last)].sum(axis=1), run.current / run.current[0],
                  np.mean((rays.place > low) & (rays.place < high), axis=1),
                  np.mean((rays.place > first) & (rays.place < last), axis=1),
                  np.mean(rays.speed * inside, axis=1) / rays.speed[0].mean()]
        names += [f'{name}_{kind}_{what}' for kind in ('wave', 'ray') for what in ('gap', 'stack', 'current')]
    np.savetxt(f'packets.{case}.{rows}.{gap}.{seed}.csv', np.transpose(table), delimiter=',', fmt='%.4g',
               header=','.join(names), comments='')
    return f'{case}: {rows} rows, gap {gap}, seed {seed}'


def energy_map(job):
    """Energy by layer over that at the start, every 0.2 ps, for 13 nm between the rows"""
    case, rows = job
    stack = PoreStack(load(case), [OUTER, *gaps(rows, 24, 0), OUTER])
    q, axis = PACKETS['L1.8']
    u, v, *_ = stack.packet((0, 0, q), axis, SIGMA, stack.rows[rows // 2 - 1:rows // 2 + 1].mean())
    damping = absorbing_layers(stack.positions, np.array([1e9, 1e9, stack.height]), ABSORBER * stack.crystal.thickness,
                               SPEED, axes=(2,))
    run = evolve(stack, u, v, 20.0, every=100, damping=damping)
    np.savez_compressed(f'map.{case}.{rows}.npz', time=run.time, energy=run.energy.astype(np.float16), rows=stack.rows,
                        thickness=stack.crystal.thickness)


def mesh(stack, numbers):
    """Middle points in the positive part of the zone. The mirror planes of the row make the other parts equal"""
    edges = [*np.diag(stack.interface.supercell), stack.height]
    axes = [(np.arange(n) + 0.5) * np.pi / edge / n for n, edge in zip(numbers, edges)]
    return np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)


def crystal(case, name):
    return PoreStack(load(case), CRYSTALS[name][0], periodic=True)


def part(job):
    """One wave vector: the correlation of the harmonic crystal, and for one row in a period with the lifetimes at 300 K"""
    case, name, n = job
    stack = crystal(case, name)
    k = mesh(stack, CRYSTALS[name][1])[n:n + 1]
    unit = TO_SI / (len(stack.positions) * LATTICE ** 3 / 8)  # Volume of the solid
    acf, error = thermal_correlation(stack, k, [1.0], TIME, samples=CRYSTALS[name][2], rng=n)
    damped = np.full(len(TIME), np.nan)
    if name == 'even':  # All normal modes, which are too many for eight rows
        damped = current_correlation(stack, k, [1.0], TIME, decay=lambda omega: 1 / lifetimes(omega))[:, 0]
    return np.array([acf, error, damped]) * unit


def smooth(values):
    """Moving average, with half windows at the ends"""
    window = np.ones(AVERAGE)
    return np.convolve(values, window, 'same') / np.convolve(np.ones(len(values)), window, 'same')


def correlation(case, name, pool):

    parts = np.array(pool.map(part, [(case, name, n) for n in range(np.prod(CRYSTALS[name][1]))], chunksize=1))
    acf, error = parts[:, 0].mean(axis=0), np.sqrt((parts[:, 1] ** 2).sum(axis=0)) / len(parts)
    stack, table = crystal(case, name), RowTable.load(f'table.{case}.npz')
    rays = [np.array(ray_correlation(table, stack.rows, stack.height, TIME, 400000, decay, rng=1)) * TO_SI
            for decay in (None, lambda omega: 1 / lifetimes(omega))]
    columns = [TIME, smooth(acf), error, *rays[0], smooth(parts[:, 2].mean(axis=0)), *rays[1]]
    np.savetxt(f'correlation.{case}.{name}.csv', np.transpose(columns), delimiter=',', fmt='%.5g', comments='',
               header='time_ps,wave,wave_se,ray,ray_se,wave_300K,ray_300K,ray_300K_se')


def lammps(task):

    """A longitudinal packet between the middle ones of four rows, 5 ps, in LAMMPS and with harmonic forces"""

    stack = PoreStack(load('small'), [200, 24, 24, 24, 200])
    q, axis = PACKETS['L1.8']
    u, v, *_ = stack.packet((0, 0, q), axis, SIGMA, stack.rows[1:3].mean())
    size = 5e-4 / np.abs(u).max()  # Largest displacement 5e-4 angstrom
    if task == 'write':
        limits = np.column_stack([np.zeros(3), [*np.diag(stack.interface.supercell), stack.height]])
        write_data('data.stack', limits, np.zeros(3), np.ones(len(stack.positions), dtype=int), stack.positions,
                   size * v.reshape(-1, 3), np.array([MASS]))
        with open('data.stack', 'a') as file:
            file.write('\nStart\n\n')
            np.savetxt(file, np.column_stack([np.arange(1, len(u) // 3 + 1), size * u.reshape(-1, 3)]),
                       fmt='%d %.12e %.12e %.12e')
        return
    run = evolve(stack, u, v, 5.0)
    *_, frame = read_dump('final.stack')
    found = frame['atoms'][:, 4:].ravel() / size
    edges = np.concatenate([[-np.inf], stack.rows, [np.inf]])
    gap = np.repeat(np.searchsorted(edges, stack.positions[:, 2]), 3)
    kinetic = [np.bincount(gap, values ** 2 / 2)[1:] for values in (found, run.v)]
    print('kinetic energy by gap, LAMMPS and harmonic:', *np.round(kinetic, 4), sep='\n')
    print(f'velocities differ by {np.linalg.norm(found - run.v) / np.linalg.norm(run.v):.4f} of their size')


if __name__ == '__main__':
    command = sys.argv[1]
    if command in ('write', 'compare'):
        lammps(command)
    else:
        with multiprocessing.get_context('spawn').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as workers:
            if command == 'packets':
                for text in workers.imap_unordered(packets, STACKS[::-1]):
                    print(text, flush=True)
            elif command == 'maps':
                workers.map(energy_map, [('narrow', 2), ('narrow', 8)])
            else:
                for which in sys.argv[3:] or ('small', 'narrow'):
                    for one in CRYSTALS:
                        correlation(which, one, workers)
                        print(which, one, flush=True)
