"""
Transmission and energy balance of the packets of PACKETS.py from the last frame of the run

usage: SPECTRA.py <case> [side] [band]        in the folder with final.<case>-<side>-<band>

Writes packets.<case>-<side>-<band>.csv with the columns frequency [THz], transmission and reflection from the packet,
and the transmission from the Green's function, smoothed like the spectra of the packet. Prints the energies.
"""

import sys
from pathlib import Path

import numpy as np
from INTERFACE import contact_wave
from PACKETS import DISTANCE, duration, initial, prepare

from interfacephonons.interface_conductance import crystal_mode_energy, smooth_spectrum
from interfacephonons.lammps_io import read_dump

THZ = 2e12 * np.pi
PATIENCE = {'ge': 3, 'sic': 2}  # Waves need the time to travel this many times the way to the interface


def displacements_from(positions, reference, box):
    """Differences between two sets of positions, without the box vectors that LAMMPS adds"""
    difference = positions - reference
    return difference - np.round(difference @ np.linalg.inv(box)) @ box


def main(case, side, band, folder=Path('.'), step=0.25, width=0.1, weakest=1e-2):

    """step and width are the distance of the frequencies and the standard deviation of the smoothing [THz]. Frequencies
    with less than "weakest" of the largest incoming energy are left out, and incoming waves that are too slow to come
    and go within the run"""

    system, direction = case.split('-')[:2]
    positions, _, box, interface, crystals, middle = prepare(case, folder)
    way = 1 if side == 0 else -1
    frame = next(read_dump(folder / f'final.{case}-{side}-{band}'))['atoms']
    moved = [displacements_from(frame[:, 2:5], positions, box), frame[:, 5:8]]
    rest = folder / f'rest.{case}-{side}-{band}'
    if rest.exists():  # The same structure at the same time without a packet
        frame = next(read_dump(rest))['atoms']
        moved[0] -= displacements_from(frame[:, 2:5], positions, box)
        moved[1] -= frame[:, 5:8]
    start = initial(system, crystals, side, band, positions, middle)

    def modes(which, state):
        crystal = crystals[which]
        here, points = crystal['atoms'], crystal['side'].points
        masses = crystal['masses'][:len(crystal['masses']) // points.shape[1]]  # Of one cell
        return crystal_mode_energy(state[0][here], state[1][here], masses, interface.crystals[which], points,
                                   interface.folds[which], crystal['side'].thickness)

    source = modes(side, start)
    before = source[2].sum()
    same, other = modes(side, moved), modes(1 - side, moved)
    travels = way * other[1] > 0, way * same[1] < 0

    frequency, waves, phase = contact_wave(band, crystals[side]['bands'], direction,
                                           int(np.sqrt(crystals[side]['side'].points.shape[1])))
    if way < 0:
        waves, phase = waves.conj(), -phase
    speed = np.gradient(frequency, crystals[side]['bands'][2]) * 1e-12
    top = np.argmax(frequency)
    omega = THZ * np.arange(step, frequency[top] / THZ, step)
    time = duration(system, crystals, side, band)
    incoming = smooth_spectrum(omega, source[0], source[2], width * THZ)
    good = (incoming > weakest * incoming.max()) & (
        np.interp(omega, frequency[:top], speed[:top]) * time > PATIENCE[system] * DISTANCE[system])
    omega, incoming = omega[good], incoming[good]
    passed = smooth_spectrum(omega, other[0][travels[0]], other[2][travels[0]], width * THZ) / incoming
    back = smooth_spectrum(omega, same[0][travels[1]], same[2][travels[1]], width * THZ) / incoming

    fine = np.arange(omega[0] / THZ - 4 * width, min(omega[-1] / THZ + 4 * width, frequency[top] / THZ), width / 4)
    pick = np.unique([np.argmin(np.abs(frequency[:top] - THZ * f)) for f in fine])
    exact = interface.mode_transmission(frequency[pick], waves[:, pick], phase[pick], way)
    weight = smooth_spectrum(frequency[pick], source[0], source[2], width / 4 * THZ) * np.gradient(frequency[pick])
    kernel = np.exp(-((omega[:, None] - frequency[pick]) / (width * THZ)) ** 2 / 2) * weight
    green = kernel @ exact / kernel.sum(axis=1)

    table = np.column_stack([omega / THZ, passed, back, green])
    np.savetxt(folder / f'packets.{case}-{side}-{band}.csv', table, delimiter=',', fmt='%.5f', comments='',
               header='frequency_THz,transmission,reflection,transmission_green')
    change = np.array([line.split()[2] for line in (folder / f'log.{case}-{side}-{band}').read_text().split(
        'v_change')[-1].split('Loop')[0].splitlines()[1:] if line], dtype=float)
    error = passed - green
    print(f'{case}-{side}-{band}: {table[0, 0]:.2f}-{table[-1, 0]:.2f} THz, packet - Green rms '
          f'{np.sqrt(np.mean(error ** 2)):.4f} max {np.abs(error).max():.4f}; T+R-1 rms '
          f'{np.sqrt(np.mean((passed + back - 1) ** 2)):.4f} max {np.abs(passed + back - 1).max():.4f}; energy '
          f'{before:.3e} eV, passed {other[2].sum() / before:.4f}, all modes after/before '
          f'{(other[2].sum() + same[2].sum()) / before:.5f}, largest change in LAMMPS '
          f'{np.abs(change).max() / before:.1e}')

    return table


if __name__ == '__main__':
    name = sys.argv[1]
    for i in ([int(sys.argv[2])] if len(sys.argv) > 2 else (0, 1)):
        for j in ([int(sys.argv[3])] if len(sys.argv) > 3 else (0, 1, 2)):
            main(name, i, j)
