"""
Conductivity of Si/Ge superlattices with equal layers, for phonons that meet the interface with its S matrix

usage: SUPERLATTICE.py [--waves waves.npz] [--phonons 100000] [--periods 10 100] [--processes 4]

Prints a table and writes superlattice.csv, profile.csv (temperature through one period) and correlation.csv (heat current
auto-correlation) in the current folder. The models are

waves     every phonon with its wave vector, and the S matrix (interfacephonons.wave_crossing)
angles    isotropic crystals, and transmission against frequency, band and angle, in 5 rows for each cell
mean      the same with the mean of the 5 rows
diffuse   isotropic crystals and the diffuse mismatch model
series    layers with the conductivity of the crystals, and the resistance of the interface twice in each period

Without the file with the waves, which TABLE.py writes, the first one is left out.
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from SPECTRA import DATA, spectra

from interfacephonons.composite_ray_tracing import Layers, composite_acf, composite_transport
from interfacephonons.interface_crossing import Crossing
from interfacephonons.wave_crossing import WaveCrossing, WaveTable

PERIODS = 5, 10, 20, 50, 100, 200, 500, 1000, 2000  # [nm]
PLACES = np.linspace(-0.5, 0.5, 51)
TIME = np.arange(0, 60.05, 0.1)  # [ps]


def contacts(waves, temperature):
    silicon, germanium = spectra(temperature)
    rows = np.loadtxt(DATA / 'angles.ge-001.csv.gz', delimiter=',', skiprows=1)
    fifths = rows.reshape(-1, 5, 7)
    mean = fifths.mean(axis=1)
    mean[:, 4] *= 5
    result = {'waves': WaveCrossing(WaveTable.load(waves), silicon, germanium, temperature)} if Path(waves).is_file() else {}
    return result | {'angles': Crossing.from_table(silicon, germanium, rows),
                     'mean': Crossing.from_table(silicon, germanium, mean),
                     'diffuse': Crossing.diffuse(silicon, germanium)}


def start(*args):
    global known
    known = contacts(*args)


def transport(job):
    model, period, phonons = job
    run = composite_transport(Layers(period * 5e-10, period * 5e-10), known[model], phonons, rng=int(period))
    warmth = [run.temperature(PLACES[:, None], np.full(len(PLACES), side)) * 1e9 for side in (0, 1)]
    return (model, period, run.kappa, run.kappa_se, run.kappa_along, run.kappa_along_se), warmth


def correlation(job):
    model, period, phonons, seed = job
    return composite_acf(Layers(period * 5e-10, period * 5e-10), known[model], 1e-12 * TIME, phonons, rng=seed)


def write(path, names, rows):
    with open(path, 'w', newline='') as file:
        csv.writer(file, lineterminator='\n').writerows([names, *rows])


def main(waves='waves.npz', phonons=100000, periods=PERIODS, processes=4, temperature=300.0, output='.'):

    """Rows of superlattice.csv: model, period [nm], and kappa across and along with their errors [W/(m K)]"""

    output, own = Path(output), contacts(waves, temperature)
    first = next(iter(own))
    bulk = [crystal.kappa.sum() for crystal in spectra(temperature)]
    print(f'{temperature:g} K, bulk silicon {bulk[0]:.1f}, germanium {bulk[1]:.1f} W/(m K)')
    for name, contact in own.items():
        print(f'{name:8} h = {contact.conductance / 1e6:.1f} MW/(m^2 K), R = {contact.resistance * 1e9:.2f} m^2 K/GW')
    with Pool(processes, start, (waves, temperature)) as pool:
        jobs = [(model, period, phonons) for period in periods for model in own]
        found = pool.map(transport, jobs, 1)
        chosen = [period for period in (10, 100) if period in periods]
        cases = [(model, period) for model in (first, 'diffuse') for period in chosen]
        parts = pool.map(correlation, [(*case, phonons // 40, seed) for case in cases for seed in range(10)], 1)
    rows = [row for row, _ in found]
    for period in periods:
        resistance = 0.5 / bulk[0] + 0.5 / bulk[1] + 2 * own[first].resistance / (period * 1e-9)
        rows.append(('series', period, 1 / resistance, 0, sum(bulk) / 2, 0))
    write(output / 'superlattice.csv', ('model', 'period_nm', 'kappa', 'kappa_se', 'along', 'along_se'),
          [(*row[:2], *(f'{value:.4g}' for value in row[2:])) for row in rows])
    write(output / 'profile.csv', ('period_nm', 'crystal', 'place', 'temperature_nm'),
          [(period, name, f'{x:.3f}', f'{g:.5g}') for (model, period, *_), warmth in found
           if model == first and period in chosen
           for name, values in zip(('Si', 'Ge'), warmth) for x, g in zip(PLACES, values)])
    lines = []
    for number, case in enumerate(cases):
        values = np.array([acf[:, 0] for acf, _ in parts[10 * number:10 * (number + 1)]]) * 1e-12
        lines += [(*case, f'{t:.1f}', f'{a:.5g}', f'{e:.2g}')
                  for t, a, e in zip(TIME, values.mean(axis=0), values.std(axis=0, ddof=1) / 10 ** 0.5)]
    write(output / 'correlation.csv', ('model', 'period_nm', 'time_ps', 'acf_W/m/K/ps', 'acf_se'), lines)

    print('\nAcross and along the layers [W/(m K)]\nperiod [nm]' + ''.join(f'{name:>24}' for name in (*own, 'series')))
    for period in periods:
        cells = [f'{k:.2f} +- {e:.2f} {a:6.1f}' for name in (*own, 'series') for model, at, k, e, a, _ in rows
                 if (model, at) == (name, period)]
        print(f'{period:11g}' + ''.join(f'{cell:>24}' for cell in cells), flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--waves', default='waves.npz')
    parser.add_argument('--phonons', type=int, default=100000)
    parser.add_argument('--periods', type=float, nargs='+', default=PERIODS)
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--temperature', type=float, default=300)
    main(**vars(parser.parse_args()))
