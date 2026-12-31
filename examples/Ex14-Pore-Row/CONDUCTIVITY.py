"""
Conductivity across rows of pores in silicon at 300 K: rows that scatter waves against rows that scatter rays

usage: CONDUCTIVITY.py <case> [phonons]        in the folder with table.<case>.npz

Writes conductivity.<case>.csv: spacing of the rows [nm], then kappa over that of the crystal and its standard error, for the
table of the Green's function ("wave"), for rough cylinders and the same phonons ("rough"), and for the palisade models of
phonon_ensemble.py with mirror and rough cylinders and as many modes, but with the same speed in all directions
("mirror_isotropic", "rough_isotropic"). Writes spectrum.<case>.csv: against the frequency [THz], the share of a gas in
equilibrium that passes a row, and the conductivity [W/(m K)] in each range at a spacing of SPECTRUM.
Writes correlation.<case>.csv: the heat current autocorrelation over its value at time 0 at a spacing of SPECTRUM.
"""

import sys
from pathlib import Path

import numpy as np
from STRUCTURE import blocked

from interfacephonons.phonon_spectrum import PhononSpectrum, multigray_conductivity, suppression_table
from interfacephonons.pore_row import RayRow, RowTable, WaveRow, random_signs, row_acf, row_conductivity

DATA = Path(__file__).parent / 'Datafiles'
SPACINGS = np.array([10, 20, 50, 100, 200, 500, 1000, 2000.0])  # [nm]
SPECTRUM = 20.0  # [nm]
TEMPERATURE = 300.0  # [K]


def lifetimes(omega):
    """Lifetime of silicon [ps] at the angular frequencies [rad/ps], from first principles, and 1/omega^2 below the table"""
    nu, tau = np.loadtxt(DATA / 'silicon-lifetimes.csv', delimiter=',', skiprows=1, unpack=True)
    here = omega / (2 * np.pi)
    return np.exp(np.interp(np.log(here), np.log(nu), np.log(tau))) * np.minimum(1, here / nu[0]) ** -2


def shares(row, edges, rng, number=200000):
    """Share of the energy that passes a row, by frequency range [THz], for a gas in equilibrium"""
    table = row.table
    flux = table.density * np.abs(table.velocity[:, 0])
    nu = table.omega / (2 * np.pi)
    if isinstance(row, WaveRow):
        weight, passes = flux, table.transmission()
    else:  # Few phonons have a low frequency: draw as many from each range
        group = np.searchsorted(edges, nu)
        weight = flux / np.bincount(group, flux)[group]
        mode = rng.choice(len(flux), number, p=weight / weight.sum())
        after, _ = row.meet(mode, random_signs(number, rng), rng)
        weight, nu = np.ones(number), nu[mode]
        passes = table.velocity[mode, 0] * table.velocity[after, 0] > 0
    group = np.searchsorted(edges, nu)
    return (np.bincount(group, weight * passes) / np.bincount(group, weight))[1:]


def main(case, phonons=40000, folder=Path('.')):

    table = RowTable.load(Path(folder) / f'table.{case}.npz')
    tau, alpha = lifetimes(table.omega), blocked(case)
    rows = {'wave': WaveRow(table), 'rough': RayRow(table, alpha)}
    rng = np.random.default_rng(1)
    result = [SPACINGS]
    for row in rows.values():
        runs = [row_conductivity(row, tau, spacing, TEMPERATURE, phonons, rng=rng) for spacing in SPACINGS]
        result += [[run.kappa / run.bulk for run in runs], [run.kappa_se / run.bulk for run in runs]]
    speed = np.linalg.norm(table.velocity, axis=1)
    spectrum = PhononSpectrum(table.heat_capacity(TEMPERATURE), 1e3 * speed, 1e-12 * tau)
    for mode in ('SpecCyli', 'DiffCyli'):
        one = suppression_table(mode, alpha, np.logspace(-2.5, 3.5, 25), phonons // 4, rng=rng)
        kappa = np.array([multigray_conductivity(spectrum, one, spacing * 1e-9)[:2] for spacing in SPACINGS])
        result += list(kappa.T / spectrum.kappa.sum())
    names = ['wave', 'rough', 'mirror_isotropic', 'rough_isotropic']
    header = 'spacing_nm,' + ','.join(f'{name},{name}_se' for name in names)
    np.savetxt(Path(folder) / f'conductivity.{case}.csv', np.transpose(result), delimiter=',', fmt='%.5g', header=header,
               comments='')

    edges = np.concatenate([np.arange(0, 3, 0.25), np.arange(3, 16.6, 0.5)])
    middle = (edges[1:] + edges[:-1]) / 2
    columns = [middle, *(shares(row, edges, rng) for row in rows.values())]
    size = min(len(column) for column in columns)
    np.savetxt(Path(folder) / f'spectrum.{case}.csv', np.transpose([column[:size] for column in columns]), delimiter=',',
               fmt='%.5g', header='frequency_THz,wave,rough', comments='')

    time = np.linspace(0, 20, 401)
    curves = [time]
    for row in rows.values():
        acf, acf_se = row_acf(row, tau, SPECTRUM, time, TEMPERATURE, phonons, rng=rng)
        curves += [acf[:, 0] / acf[0, 0], acf_se[:, 0] / acf[0, 0]]
    np.savetxt(Path(folder) / f'correlation.{case}.csv', np.transpose(curves), delimiter=',', fmt='%.5g',
               header='time_ps,wave,wave_se,rough,rough_se', comments='')
    print(case, f'alpha {alpha:.3f}', *np.round(np.transpose(result), 4), sep='\n')


if __name__ == '__main__':
    main(sys.argv[1], *(int(value) for value in sys.argv[2:]))
