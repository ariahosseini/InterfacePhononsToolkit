"""
Conductance and resistance of all interfaces from the tables of MIXED.py and MASSES.py

usage: TABLE.py [folder] [output]        by default from the folder it runs in to ../Datafiles

Writes total.csv.gz, the tables of all cases with the columns system, kind, seed and interface in front, and
resistance.csv with the columns system, kind (see STRUCTURE.py), number of interfaces, temperature [K], conductance h
[MW/m^2/K] (Landauer) and resistance R of the interface alone [m^2 K/GW], each with its standard error over the
interfaces (0 for a single one), and both numbers for the diffuse and the elastic limit of interfacephonons.mixed_interface.
"""

import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from RESISTANCE import conductances

from interfacephonons.interface_conductance import interface_resistance
from interfacephonons.mixed_interface import diffuse_limit, elastic_limit

TEMPERATURES = np.array([50., 100., 200., 300., 500.])


def both(table):
    """h [MW/m^2/K] and R [m^2 K/GW], shape (2, temperatures)"""
    h = conductances(table, TEMPERATURES)
    return np.array([h[0] / 1e6, 1e9 * interface_resistance(*h)])


def main(folder=Path('.'), output=Path('../Datafiles')):

    folder, output = Path(folder), Path(output)
    output.mkdir(exist_ok=True)
    groups, lines = defaultdict(list), []
    for path in sorted(folder.glob('total.*[0-9]-001-*.csv')):
        system, _, kind = path.name.split('.')[1][:-2].split('-')
        kind, seed = re.fullmatch(r'(flat|.*?)(?:s(\d+))?', kind).groups()
        header, *rows = path.read_text().splitlines()
        lines = lines or [f'system,kind,seed,interface,{header}']
        lines += [f'{system},{kind},{seed or 0},{path.stem[-1]},{row}' for row in rows]
        groups[system, kind].append(np.loadtxt(rows, delimiter=','))
    with gzip.GzipFile(output / 'total.csv.gz', 'wb', mtime=0) as file:
        file.write(('\n'.join(lines) + '\n').encode())

    lines = ['system,kind,interfaces,temperature_K,h_MW/m2/K,h_error,R_m2K/GW,R_error,h_diffuse,R_diffuse,h_elastic,'
             'R_elastic']
    for (system, kind), tables in groups.items():
        values = np.array([both(table) for table in tables])
        error = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0 * values[0]
        limits = []
        for limit in (diffuse_limit, elastic_limit):
            table = tables[0].copy()
            table[:, 1] = limit(table[:, 2], table[:, 3])
            limits.append(both(table))
        for n, kelvin in enumerate(TEMPERATURES):
            numbers = [x for part in (np.stack([values.mean(axis=0), error], 1), limits) for row in part for x in row[:, n]]
            h, dh, r, dr, *rest = numbers
            lines.append(f'{system},{kind},{len(values)},{kelvin:.0f},' + ','.join(f'{x:.4f}' for x in (h, dh, r, dr, *rest)))
            if kelvin == 300:
                print(f'{system} {kind:8s} {len(values)} h {h:.1f} +- {dh:.1f}, R {r:.3f} +- {dr:.3f}, diffuse {rest[0]:.0f} '
                      f'{rest[1]:.2f}, elastic {rest[2]:.0f} {rest[3]:.2f}')
    (output / 'resistance.csv').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
