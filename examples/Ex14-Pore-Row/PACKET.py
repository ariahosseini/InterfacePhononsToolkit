"""
Send a wavepacket at the row of pores with LAMMPS and compare where its energy goes with the S matrix of the Green's function

usage: PACKET.py write <packet>        writes data.<packet>, needs the files of STRUCTURE.py and in.hessian
       PACKET.py analyse <packet>      reads final.<packet>, prints the shares and writes packet.<packet>.csv

The packet is a plane wave along x and y and a Gaussian along z. The box is one period of the row wide, so a wave with
2 pi n / pitch along x fits: with n > 0 it arrives at an angle. The energy of the atoms after the collision is projected on
the phonons of the crystal, by side, order n of the outgoing wave along x and band. The Green's function gives the same
shares: its S matrix for each frequency, averaged over the frequencies of the packet. Lengths in angstrom, times in ps.
"""

import sys
from pathlib import Path

import numpy as np
from STRUCTURE import CASES, LAYER, MASS, STEP, crystal, relaxed
from TABLE import load

from interfacephonons.interface_conductance import EV, crystal_mode_energy
from interfacephonons.lammps_io import read_dump, write_data

LAYERS = 500  # Of crystal on each side of the relaxed row
START, SIGMA = 250.0, 0.03  # Distance of the packet from the row [angstrom], and its width [1/angstrom]
SIZE = 5e-4  # Largest displacement [angstrom]

# Row, order n along x, periods of the box along y, order along y, wave vector along z [1/angstrom], polarization
PACKETS = {'L': ('small', 0, 1, 0, 0.55, (0, 0, 1)), 'Tx': ('small', 0, 1, 0, 0.45, (1, 0, 0)),
           'Ty': ('small', 0, 1, 0, 0.80, (0, 1, 0)), 'L-row': ('small', 1, 1, 0, 0.30, (0.5, 0, 0.9)),
           'T-row': ('small', 2, 1, 0, 0.45, (0, 1, 0)), 'T-pore': ('small', 0, 6, 1, 0.45, (1, 0, 0)),
           'L-narrow': ('narrow', 0, 1, 0, 0.35, (0, 0, 1))}


class Packet:

    """The box of a packet: atoms by layer, their lattice points and the incoming wave. "name" may be an entry like those above"""

    def __init__(self, name, folder='.', layers=LAYERS, start=START, sigma=SIGMA):
        case, order, self.periods, along, self.center, self.axis = PACKETS[name] if isinstance(name, str) else name
        self.layers, self.start, self.sigma = layers, start, sigma
        self.interface = load(case, folder)
        self.crystal = self.interface.crystals[0]
        middle, box = relaxed(case, folder)
        self.cells = CASES[case][0]
        size = 2 * self.cells
        # Beyond the relaxed box the crystal is perfect. Copies of its outer layers would repeat their small distortion in
        # every layer, and 500 layers of that scatter a packet by a few percent
        ideal, _ = crystal(self.cells, 1, layers)
        below = ideal - [0, 0, layers * LAYER] + np.mean(middle[:size] - ideal[:size], axis=0)
        above = ideal + [0, 0, 2 * LAYER] + np.mean(middle[-size:] - ideal[size:2 * size], axis=0)
        self.positions = np.concatenate([below, middle, above])
        self.box = np.array([box[0], box[1], box[2] + 2 * layers * LAYER])
        self.wide = len(self.positions)
        self.plane = 2 * np.pi * np.array([order / box[0], along / (self.periods * box[1])])

    def tiled(self, values, shift=0.0):
        return np.concatenate([values + n * np.array([0, shift, 0]) for n in range(self.periods)])

    def incoming(self):
        """Wave vectors along z, frequencies, unit eigenvectors and amplitudes of the waves of the packet"""
        k = np.zeros((401, 3))
        k[:, :2], k[:, 2] = self.plane, self.center + np.linspace(-4, 4, 401) * self.sigma
        value, vector = np.linalg.eigh(self.crystal.matrix(k))
        wanted = np.tile(self.axis, 2) / np.linalg.norm(np.tile(self.axis, 2))
        chosen, omega = np.empty((401, 6), dtype=complex), np.empty(401)
        order = [*range(200, 401), *range(199, -1, -1)]
        for n in order:
            near = wanted if n == 200 else chosen[n - 1] if n > 200 else chosen[n + 1]
            overlap = vector[n].conj().T @ near
            best = np.argmax(np.abs(overlap[:3] if n == 200 else overlap))
            same = np.abs(value[n] - value[n, best]) < 1e-6 * value[n, best]
            one = vector[n][:, same] @ overlap[same]
            chosen[n], omega[n] = one / np.linalg.norm(one), np.sqrt(value[n, best])
        return k, omega, chosen, np.exp(-(k[:, 2] - self.center) ** 2 / (2 * self.sigma ** 2))


def motion(packet, amplitude=SIZE):

    """Displacements [angstrom] and velocities [angstrom/ps] at the start, for all periods along y one after the other"""

    k, omega, vector, weight = packet.incoming()
    size = 2 * packet.cells
    layers = packet.layers + 4  # The packet lies in the crystal before the row
    points = packet.positions[:layers * size:2] - [0, 0, packet.positions[packet.layers * size, 2] - packet.start]
    places = np.concatenate([points + [0, n * STEP, 0] for n in range(packet.periods)])
    moved = np.zeros((2, len(places), 6))
    for one, w, e, a in zip(k, omega, vector, weight):
        wave = np.exp(1j * places @ one)[:, None] * (a * e)
        moved += np.real([wave, -1j * w * 1e-12 * wave])
    moved = amplitude / np.abs(moved[0]).max() * moved.reshape(2, packet.periods, -1, 3)
    full = np.zeros((2, packet.periods, packet.wide, 3))
    full[:, :, :moved.shape[2]] = moved
    return full.reshape(2, -1, 3)


def write(name, folder='.'):

    packet = Packet(name, folder)
    displacements, velocities = motion(packet)
    positions = packet.tiled(packet.positions, packet.box[1])
    limits = np.column_stack([np.zeros(3), packet.box * [1, packet.periods, 1]])
    limits[2] -= LAYERS * LAYER
    write_data(Path(folder) / f'data.{name}', limits, np.zeros(3), np.ones(len(positions), dtype=int), positions, velocities,
               np.array([MASS]))
    with open(Path(folder) / f'data.{name}', 'a') as file:
        file.write('\nStart\n\n')
        np.savetxt(file, np.column_stack([np.arange(1, len(positions) + 1), displacements]), fmt='%d %.12e %.12e %.12e')
    k, omega, *_ = packet.incoming()
    speed = 1e-12 * np.gradient(omega, k[:, 2])[200]
    print(f'{name}: {len(positions)} atoms, {omega[200] / 2e12 / np.pi:.2f} THz, {speed:.1f} angstrom/ps')


def expected(packet):

    """Shares from the S matrix, by side, order along x (modulo the lattice) and band"""

    k, omega, vector, amplitude = packet.incoming()
    plane = packet.plane
    zone = np.pi / packet.box[0]
    reduced = np.array([(plane[0] + zone) % (2 * zone) - zone, plane[1]])
    shares, weights = {}, 0.0
    for n in range(0, 401, 4):
        result = packet.interface.scattering(reduced, omega[n])
        energy = (omega[n] * amplitude[n]) ** 2
        gap = np.exp(1j * packet.crystal.vectors @ (result.wave_vector_in - k[n]).T)
        same = (np.abs(gap - 1).max(axis=0) < 1e-3) & (result.side_in == 0)
        # The S matrix knows the wave as a sum of those with the same wave vector. The eigenvectors are per cell and the
        # S matrix is for unit energy current, which is the same for all of them
        incoming = np.array([v.conj() @ vector[n] if s else 0 for v, s in zip(result.vectors_in, same)])
        out = np.abs(result.amplitude @ incoming) ** 2 * energy
        for side, wave, one, value in zip(result.side_out, result.wave_vector_out, result.velocity_out, out):
            values = np.linalg.eigvalsh(packet.crystal.matrix(wave))
            band = np.flatnonzero(np.abs(values - omega[n] ** 2) < 1e-4 * omega[n] ** 2)[0]  # The first of equal ones
            order = int(np.round(wave[0] * packet.box[0] / (2 * np.pi))) % packet.cells
            key = int(side), order, int(band)
            shares[key] = shares.get(key, 0.0) + value
        weights += energy
    return {key: value / weights for key, value in shares.items()}


def measured(packet, name, folder='.'):

    """The same shares from the atoms, and the part of the energy that is still close to the row"""

    *_, frame = read_dump(Path(folder) / f'final.{name}')
    state = frame['atoms'][:, 1:].reshape(packet.periods, packet.wide, 6)
    size = 2 * packet.cells
    shares = {}
    for side in (0, 1):
        first = 0 if side == 0 else packet.wide - packet.layers * size
        layers = np.arange(packet.layers)
        atoms = first + (layers[:, None] * size + np.arange(size)).ravel()
        part = state[:, atoms].reshape(packet.periods, len(layers), size, 6).transpose(1, 0, 2, 3)
        points = packet.positions[atoms].reshape(len(layers), size, 3)[:, ::2, :2]
        points = np.stack([points + [0, n * STEP] for n in range(packet.periods)], axis=1).reshape(len(layers), -1, 2)
        for order in range(packet.cells):
            for along in range(packet.periods):
                fold = 2 * np.pi * np.array([order / packet.box[0], along / (packet.periods * packet.box[1])])
                omega, speed, energy = crystal_mode_energy(
                    part[..., :3].reshape(-1, 3), part[..., 3:].reshape(-1, 3), np.full(2, MASS), packet.crystal, points,
                    fold[None], LAYER)
                for band, value in enumerate(energy.reshape(-1, 6).sum(axis=0)):
                    key = side, order, 0 if band == 1 and not fold.any() else band  # Both transverse bands are equal there
                    shares[key] = shares.get(key, 0.0) + value
    total = sum(shares.values())
    edge = packet.layers * size
    near = 2 * EV * MASS / 2 * np.sum(state[:, edge:-edge, 3:] ** 2)  # Twice the kinetic energy
    return {key: value / total for key, value in shares.items()}, near / (near + total)


def analyse(name, folder='.'):

    packet = Packet(name, folder)
    green, (lammps, near) = expected(packet), measured(packet, name, folder)
    rows = [(*key, lammps.get(key, 0.0), green.get(key, 0.0)) for key in sorted(set(green) | set(lammps))]
    rows = np.array([row for row in rows if max(row[3:]) > 5e-4])
    np.savetxt(Path(folder) / f'packet.{name}.csv', rows, delimiter=',', fmt=('%d', '%d', '%d', '%.5f', '%.5f'),
               header='side,order,band,lammps,green', comments='')
    through = [sum(value for key, value in one.items() if key[0] == 1) for one in (lammps, green)]
    print(f'{name}: passes {through[0]:.4f} (LAMMPS) {through[1]:.4f} (Green), {len(rows)} outgoing waves, largest '
          f'difference {np.abs(rows[:, 3] - rows[:, 4]).max():.4f}, still at the row {near:.4f}')
    return rows


if __name__ == '__main__':
    {'write': write, 'analyse': analyse}[sys.argv[1]](sys.argv[2])
