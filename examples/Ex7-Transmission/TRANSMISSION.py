"""
Transmission of the Si/Ge interface from the packets and from the Green's function, written to two tables

usage: TRANSMISSION.py        in the folder with relaxed.long, hessian.bin and the final.* files of in.packet

Columns of transmission.csv: side of the source, band (0 transverse, 2 longitudinal), frequency [THz], wave vector
[1/nm], transmission and reflection from the packet, transmission from the Green's function. green.csv holds the Green's
function on a finer grid, without the packet.
"""

import numpy as np
from PACKETS import CASES, DISTANCE, initial, read_structure, sides

from interfacephonons.lammps_io import read_dump
from interfacephonons.transmission import energy_spectrum, green_transmission, mode_energy

THZ = 2e12 * np.pi


def displacements_from(positions, reference, limits, tilt):
    """Differences between two sets of positions, without the box vectors that LAMMPS adds"""
    (x, y, z), (xy, xz, yz) = np.diff(limits).ravel(), tilt
    box = np.array([[x, 0, 0], [xy, y, 0], [xz, yz, z]])
    difference = positions - reference
    return difference - np.round(difference @ np.linalg.inv(box)) @ box


def main(folder, step=0.25, weakest=1e-3):

    """step is the distance of the frequencies [THz]. Frequencies with less than "weakest" of the largest incoming
    energy per frequency are left out, and waves that are too slow to come and go within the run"""

    limits, tilt, _ = read_structure(folder)
    hessian, positions, crystals = sides(folder)
    rows, curves = [], []
    for (side, band), time in CASES.items():
        source, drain = crystals[side], crystals['ge' if side == 'si' else 'si']
        direction = 1 if side == 'si' else -1
        frequency, vectors, q = source['bands']

        frame = next(read_dump(folder / f'final.{side}-{band}'))['atoms']
        moved = displacements_from(frame[:, 2:5], positions, limits, tilt), frame[:, 5:8]
        start = initial(side, band, positions, crystals)

        def spectrum(crystal, state, omega, travels):
            here = crystal['atoms']
            energy = mode_energy(state[0][here], state[1][here], crystal['masses'], crystal['heights'],
                                 *crystal['bands'])
            total = np.sum(energy[..., 1:] + energy[..., :-1]) / 2 * crystal['bands'][2][1]
            return energy_spectrum(energy, crystal['bands'][0], crystal['bands'][2], omega, travels), total

        omega = THZ * np.arange(step, frequency[band].max() / THZ, step)
        incoming, before = spectrum(source, start, omega, direction)
        reflected, left = spectrum(source, moved, omega, -direction)
        passed, right = spectrum(drain, moved, omega, direction)
        few = slice(None, None, 2)  # The Green's function is slow, and these are enough
        exact = green_transmission(hessian, 2, source['layer'], drain['layer'], frequency[band][few],
                                   vectors[band][:, few])
        known = np.isfinite(exact)
        speed = np.interp(omega, frequency[band], np.gradient(frequency[band], q)) * 1e-12  # [angstrom/ps]
        strong = (incoming.sum(axis=0) > weakest * incoming.sum(axis=0).max()) & (speed * time > 3 * DISTANCE)
        table = np.column_stack([omega / THZ, 10 * np.interp(omega, frequency[band], q),
                                 passed.sum(axis=0) / incoming.sum(axis=0).clip(1e-300),
                                 reflected.sum(axis=0) / incoming.sum(axis=0).clip(1e-300),
                                 np.interp(omega, frequency[band][few][known], exact[known])])[strong]
        rows += [f'{side},{band},' + ','.join(f'{x:.5f}' for x in row) for row in table]
        curves += [f'{side},{band},{f / THZ:.5f},{10 * k:.5f},{t:.5f}'
                   for f, k, t in zip(frequency[band][few][known], q[few][known], exact[known])]
        difference = table[:, 2] - table[:, 4]
        print(f'{side} band {band}: {table[0, 0]:.2f} to {table[-1, 0]:.2f} THz, packet - Green\'s function: rms '
              f'{np.sqrt(np.mean(difference ** 2)):.4f}, largest {np.abs(difference).max():.4f}; energy after / before '
              f'{(left + right) / before:.5f}, passed {right / before:.4f}; largest '
              f'|transmission + reflection - 1| {np.abs(table[:, 2] + table[:, 3] - 1).max():.4f}')

    header = 'side,band,frequency_THz,wave_vector_1/nm,'
    (folder / 'transmission.csv').write_text(
        '\n'.join([header + 'transmission,reflection,transmission_green'] + rows) + '\n')
    (folder / 'green.csv').write_text('\n'.join([header + 'transmission'] + curves) + '\n')


if __name__ == '__main__':
    from pathlib import Path
    main(Path('.'))
