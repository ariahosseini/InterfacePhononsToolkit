"""
Conductivity of silicon with germanium particles or wires in it

usage: NANOCOMPOSITE.py [--phonons 40000] [--processes 4]        needs neither LAMMPS nor phono3py

Prints a table and writes nanocomposite.csv in the current folder: shape, order (cubic, or random places of 8 particles in a
box), diameter [nm], volume fraction of germanium, interface area per volume [1/nm], model as in SUPERLATTICE.py, and the
conductivity with its error [W/(m K)]. Heat flows across the wires. The transmission is that of the flat [001] interface.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SUPERLATTICE
from SPECTRA import spectra

from interfacephonons.composite_ray_tracing import Inclusions, composite_transport

DIAMETERS = 5, 10, 20, 50, 100, 200, 500, 1000, 2000  # [nm]
FRACTIONS = 0.05, 0.1, 0.2, 0.3, 0.4


def jobs(phonons, diameters=DIAMETERS, fractions=FRACTIONS):
    """Shape, order, diameter, fraction, model, number of phonons"""
    sizes = [(shape, 'cubic', size, 0.2, model) for size in diameters for shape in ('sphere', 'cylinder')
             for model in ('angles', 'diffuse')]
    shares = [('sphere', 'cubic', 10, share, 'angles') for share in fractions if share != 0.2]
    places = [('sphere', f'random{seed}', size, 0.2, 'angles') for size in (10, 100) for seed in (1, 2, 3)]
    return [(*job, phonons) for job in sizes + shares + places]


def one(job):
    shape, order, size, fraction, model, phonons = job
    radius, axes = size * 5e-10, 3 if shape == 'sphere' else 2
    volume = (4 / 3 if axes == 3 else 1) * np.pi * radius ** axes / fraction
    if order == 'cubic':
        geometry = Inclusions.cubic(volume ** (1 / axes), radius, shape)
    else:
        geometry = Inclusions.random([(8 * volume) ** (1 / 3)] * 3, 8, radius, shape, rng=int(order[6:]))
    run = composite_transport(geometry, SUPERLATTICE.known[model], phonons, rng=int(size))
    return shape, order, size, fraction, f'{geometry.interface_density * 1e-9:.4g}', model, run.kappa, run.kappa_se


def main(phonons=40000, processes=4, temperature=300.0, output='.', **sizes):

    print(f'{temperature:g} K, bulk silicon {spectra(temperature)[0].kappa.sum():.1f} W/(m K)')
    with Pool(processes, SUPERLATTICE.start, ('', temperature)) as pool:
        rows = pool.map(one, jobs(phonons, **sizes), 1)
    names = 'shape', 'order', 'diameter_nm', 'fraction', 'area_1/nm', 'model', 'kappa', 'kappa_se'
    SUPERLATTICE.write(Path(output) / 'nanocomposite.csv', names, [(*row[:6], *(f'{x:.4g}' for x in row[6:])) for row in rows])
    print(''.join(f'{name:>13}' for name in names))
    for row in rows:
        print(''.join(f'{value:>13}' for value in row[:6]) + ''.join(f'{value:13.2f}' for value in row[6:]))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phonons', type=int, default=40000)
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--temperature', type=float, default=300)
    main(**vars(parser.parse_args()))
