"""
Thermal conductance and resistance of the interfaces from the tables of GREEN.py, with the Landauer formula

usage: RESISTANCE.py [folder]        with files total.<case>-<0|1>.csv. Writes resistance.csv there

Columns: system, direction, sample ("cold" is relaxed but not annealed), interface (0 silicon below, 1 silicon above),
temperature [K], conductance [MW/m^2/K] of the interface (Landauer, between the temperatures of the phonons that come
in), of perfect silicon and of the perfect other crystal, resistance 1/h [m^2 K/GW], the resistance of the interface
alone, between the equilibrium temperatures beside it [m^2 K/GW], and the Landauer conductance with classical
statistics [MW/m^2/K].
"""

import sys
from pathlib import Path

import numpy as np

from interfacephonons.interface_conductance import interface_resistance, landauer_conductance

TEMPERATURES = np.concatenate([np.arange(20, 100, 10), np.arange(100, 1001, 50)]).astype(float)


def conductances(table, temperature, classical=False):
    """Conductance [W/m^2/K] of the interface, perfect silicon and the other perfect crystal from a table of GREEN.py"""
    omega = 2e12 * np.pi * table[:, 0]
    return np.array([landauer_conductance(omega, column, 100.0, temperature, classical) for column in table[:, 1:4].T])


def main(folder=Path('.')):

    lines = ['system,direction,sample,interface,temperature_K,h_MW/m2/K,h_silicon,h_other,R_m2K/GW,R_interface_m2K/GW,'
             'h_classical']
    for path in sorted(Path(folder).glob('total.*.csv')):
        system, direction, sample, which = path.name.split('.')[1].split('-')
        table = np.loadtxt(path, delimiter=',', skiprows=1)
        values = conductances(table, TEMPERATURES)
        alone = interface_resistance(*values)
        classical = conductances(table, TEMPERATURES, True)[0]
        for n, kelvin in enumerate(TEMPERATURES):
            row = [*(values[:, n] / 1e6), 1e9 / values[0, n], 1e9 * alone[n], classical[n] / 1e6]
            lines.append(f'{system},{direction},{sample},{which},{kelvin:.0f},' + ','.join(f'{x:.4f}' for x in row))
            if kelvin == 300:
                print(f'{path.name[6:-4]}: h {row[0]:.0f} MW/m^2/K, 1/h {row[3]:.2f}, interface alone {row[4]:.2f} '
                      f'm^2 K/GW, classical h {row[5]:.0f}')
    (Path(folder) / 'resistance.csv').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
