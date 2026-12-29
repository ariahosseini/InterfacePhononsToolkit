"""
Put the tables of all cases together for PLOT.py

usage: COLLECT.py [folder] [output]        by default from the folder it runs in to ../Datafiles

Writes modes.csv.gz and total.csv.gz (see GREEN.py), packets.csv.gz (see SPECTRA.py) and resistance.csv (see
RESISTANCE.py), with the columns system, direction, sample and interface or, for packets, side and band in front.
"""

import gzip
import sys
from pathlib import Path

import RESISTANCE


def main(folder=Path('.'), output=Path('../Datafiles')):

    folder, output = Path(folder), Path(output)
    output.mkdir(exist_ok=True)
    RESISTANCE.main(folder)
    (output / 'resistance.csv').write_text((folder / 'resistance.csv').read_text())
    for name, last in (('modes', 'interface'), ('total', 'interface'), ('packets', 'side,band')):
        lines = []
        for path in sorted(folder.glob(f'{name}.*.csv')):
            header, *rows = path.read_text().splitlines()
            lines = lines or [f'system,direction,sample,{last},{header}']
            lines += [','.join(path.name.split('.')[1].split('-')) + ',' + row for row in rows]
        with gzip.GzipFile(output / f'{name}.csv.gz', 'wb', mtime=0) as file:
            file.write(('\n'.join(lines) + '\n').encode())


if __name__ == '__main__':
    main(*sys.argv[1:])
