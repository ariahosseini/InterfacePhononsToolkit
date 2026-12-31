"""
A wavepacket at a row of pores in silicon at 300 K, against the same packet at 0 K

usage, in the folder with the files that run.sh of Example 14 makes for the row "small" and for "none":

    WARM.py write <packet>      writes data.<packet> for in.warm: row, or crystal without pores
    WARM.py lifetimes <file>    reads the lifetimes from the hdf5 file of phono3py and writes lifetimes.csv
    WARM.py analyse <packet>    reads the output of in.warm at 300 K (seeds 1, 2, ...) and at 0 K (seed 0, only for the row),
                                writes waves.<packet>.csv, decay.<packet>.csv, map.<packet>.npz and atoms.<packet>.npz

The odd part of the motion is first averaged along the pores: the packet has the same phase there. It is then projected on the
phonons of the crystal on each side, as in Example 14. The model to compare with takes the S matrix of the row at 0 K and lets
every phonon decay with its lifetime. Lengths in angstrom, times in ps, energies as share of the energy that the packet adds.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent.parent / 'Ex14-Pore-Row'))
import PACKET  # noqa: E402
from STRUCTURE import LATTICE, LAYER, MASS  # noqa: E402

from interfacephonons.interface_conductance import EV  # noqa: E402
from interfacephonons.lammps_io import read_dump, write_data  # noqa: E402
from interfacephonons.warm_packets import (  # noqa: E402
    classical_lifetime,
    coherent_energy,
    even_part,
    fit_lifetime,
    odd_part,
    snapshot_mean,
    surviving_share,
)

PERIODS = 8  # Of the box along the pores: 31 angstrom, so that phonons find partners to collide with
LAYERS, START, SIGMA = 80, 90.0, 0.03  # Of crystal on each side, distance from the row and width, see PACKET.py of Example 14
SIZE = 0.01  # Largest displacement [angstrom]
WAVE = 0, 1, 0, 0.95, (0, 0, 1)  # See PACKETS of Example 14: longitudinal, at a right angle, 0.95 1/angstrom
CASES = {'row': 'small', 'crystal': 'none'}
TEMPERATURE, HOT = 300, 30000  # [K], the second one for the lifetimes of classical phonons
TIME = 5.0  # At which the outgoing waves are compared: all have left the row, and none has met it again
LEFT = 4.5  # From then on 1 % of the energy or less is still at the row [ps]
SHOWN = 0.0, 2.0, 3.0, 5.0  # Times of the pictures in 3D [ps]
FRAME, SLICE = 0.5, 0.1  # Times between the frames and between the profiles of in.warm


def packet_of(name, folder='.'):
    return PACKET.Packet((CASES[name], *WAVE), folder, LAYERS, START, SIGMA)


def write(name, folder='.', size=SIZE, periods=PERIODS):

    packet = packet_of(name, folder)
    displacements, velocities = (np.tile(values, (periods, 1)) for values in PACKET.motion(packet, size))
    packet.periods = periods
    positions = packet.tiled(packet.positions, packet.box[1])
    limits = np.column_stack([np.zeros(3), packet.box * [1, periods, 1]])
    limits[2] -= LAYERS * LAYER
    write_data(Path(folder) / f'data.{name}', limits, np.zeros(3), np.ones(len(positions), dtype=int), positions,
               np.zeros_like(positions), np.array([MASS]))
    layer = np.tile(layers(packet), periods)
    with open(Path(folder) / f'data.{name}', 'a') as file:
        file.write('\nPacket\n\n')
        np.savetxt(file, np.column_stack([np.arange(1, len(positions) + 1), displacements, velocities, layer]),
                   fmt='%d' + 6 * ' %.12e' + ' %d')
    print(f'{name}: {len(positions)} atoms, box {np.ptp(limits, axis=1).round(1)} angstrom')


def layers(packet):
    """Number of the layer of each atom of one period, from 1"""
    height = (packet.positions[:, 2] + LAYERS * LAYER - LATTICE / 8) / LAYER
    return np.clip(np.round(height).astype(int), 0, int(round(packet.box[2] / LAYER)) - 1) + 1


def lifetimes(path, folder='.'):

    """Lifetimes of classical silicon at 300 K on the wave vectors of phono3py [1/angstrom, cubic axes]"""

    import h5py
    with h5py.File(path) as file:
        hot = int(np.argmin(np.abs(file['temperature'][:] - HOT)))
        assert file['temperature'][hot] == HOT
        point, frequency, gamma = file['qpoint'][:], file['frequency'][:], file['gamma'][hot]
    reciprocal = 2 * np.pi / LATTICE * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    with np.errstate(divide='ignore'):
        lifetime = classical_lifetime(1 / (4 * np.pi * gamma), HOT, TEMPERATURE)
    table = np.column_stack([point @ reciprocal, frequency, np.where(gamma > 0, lifetime, 0)])
    np.savetxt(Path(folder) / 'lifetimes.csv', table, delimiter=',', fmt=3 * ['%.5f'] + 6 * ['%.3f'] + 6 * ['%.2f'], comments='',
               header='kx,ky,kz,' + ','.join(f'f{n}' for n in range(6)) + ',' + ','.join(f'tau{n}' for n in range(6)))


class Lifetimes:

    """Lifetime of any phonon from the mean rate of the 4 nearest points of the table in the same band"""

    def __init__(self, path):
        table = np.genfromtxt(path, delimiter=',', skip_header=1)
        signs = np.stack(np.meshgrid(*3 * [[1, -1]], indexing='ij'), -1).reshape(-1, 3)
        turns = [np.eye(3)[list(order)] * sign for order in
                 ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)) for sign in signs]
        points = np.concatenate([table[:, :3] @ turn for turn in turns])
        steps = np.stack(np.meshgrid(*3 * [range(-2, 3)], indexing='ij'), -1).reshape(-1, 3)
        steps = 2 * np.pi / LATTICE * steps @ np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
        self.tree = cKDTree(np.concatenate([points + step for step in steps]))
        self.rows, self.lifetime = len(table), table[:, 9:]

    def __call__(self, wave_vector, band):
        """wave_vector: along [110], [1-10] and [001], the axes of the box [1/angstrom]"""
        x, y, z = wave_vector
        distance, index = self.tree.query([(x + y) / np.sqrt(2), (x - y) / np.sqrt(2), z], k=4)
        weight = 1 / np.maximum(distance, 1e-6)
        return np.sum(weight) / np.sum(weight / self.lifetime[index % self.rows, band])


class Modes:

    """
    The outgoing waves: amplitudes of the phonons on both sides of the row, with the same phase along the pores

    amplitudes(state) is linear in the displacements [angstrom] and velocities [angstrom/ps] of one period, shape (wide, 6), so
    the mean over the snapshots can be taken before or after it. energy() sums |amplitude|^2 by side, order along x and band,
    in eV. Same definition as interfacephonons.interface_conductance.crystal_mode_energy, but with the eigenvectors computed only once.
    With "whole" the box is one crystal, without a row, and there is one side.
    """

    def __init__(self, packet, whole=False, padding=2):
        size = 2 * packet.cells
        self.cells, self.layers = packet.cells, packet.wide // size if whole else packet.layers
        count = padding * self.layers
        k = np.zeros((packet.cells, count, 3))
        k[..., 0] = 2 * np.pi * np.arange(packet.cells)[:, None] / packet.box[0]
        k[..., 2] = 2 * np.pi * np.arange(count) / (count * LAYER)
        value, self.vector = np.linalg.eigh(packet.crystal.matrix(k.reshape(-1, 3)))
        self.vector = self.vector.reshape(packet.cells, count, 6, 6)
        self.omega = 1e-12 * np.sqrt(np.clip(value, 0, None)).reshape(packet.cells, count, 6)
        layer = np.arange(self.layers)[:, None] * size + np.arange(size)
        self.atoms = np.stack([layer] if whole else [layer, packet.wide - self.layers * size + layer])  # Side, layer, atom
        along = packet.positions[self.atoms[:, :, ::2], 0]
        self.phase = np.exp(-1j * k[:, 0, 0] * along[..., None])  # Side, layer, cell, order
        self.unit = np.sqrt(EV * MASS / 2 / (count * packet.cells))
        self.keys = [(side, order, band) for side in range(len(self.atoms))
                     for order in range(packet.cells) for band in range(6)]

    def amplitudes(self, state):
        sides = len(self.atoms)
        cells = state[self.atoms].reshape(sides, self.layers, self.cells, 2, 2, 3)  # The last but one: u and v
        waves = np.einsum('slco,slcaxi->soxlai', self.phase, cells).reshape(sides, self.cells, 2, self.layers, 6)
        waves = np.fft.fft(waves, n=self.omega.shape[1], axis=3)
        modes = np.einsum('okam,soxka->soxkm', self.vector.conj(), waves, optimize=True)
        return self.unit * (self.omega * modes[:, :, 0] + 1j * modes[:, :, 1])

    def energy(self, amplitudes):
        """In the order of keys. Both transverse bands count as the first one where they are equal"""
        energy = np.sum(np.abs(amplitudes) ** 2, axis=2)  # Side, order, band
        energy[:, 0, 0] += energy[:, 0, 1]
        energy[:, 0, 1] = 0
        return energy.ravel()


def model(packet, table, times, folder='.'):

    """Shares of the outgoing waves at 0 K from the S matrix, and at "times" with the decay before and after the row"""

    k, omega, *_ = packet.incoming()
    speed = 1e-12 * np.gradient(omega, k[:, 2])[200]
    arrival = (middle_of(packet) - packet.positions[LAYERS * 2 * packet.cells, 2] + START) / speed
    lifetime_in = table(k[200], 2)
    stored = Path(folder) / 'green.row.csv'  # A minute or two
    if not stored.exists():
        np.savetxt(stored, [(*key, share) for key, share in PACKET.expected(packet).items()], delimiter=',',
                   fmt=3 * ['%d'] + ['%.8f'])
    shares = {tuple(row[:3].astype(int).tolist()): row[3] for row in np.loadtxt(stored, delimiter=',')}
    result = packet.interface.scattering(packet.plane, omega[200])
    lifetime = {}
    for side, wave in zip(result.side_out, result.wave_vector_out):
        values = np.linalg.eigvalsh(packet.crystal.matrix(wave))
        band = int(np.flatnonzero(np.abs(values - omega[200] ** 2) < 1e-4 * omega[200] ** 2)[0])
        order = int(np.round(wave[0] * packet.box[0] / (2 * np.pi))) % packet.cells
        lifetime.setdefault((int(side), order, band), []).append(table(wave, band))
    keys = [key for key in shares if key in lifetime]
    left_out = sum(value for key, value in shares.items() if key not in lifetime)
    out = np.array([1 / np.mean(1 / np.array(lifetime[key])) for key in keys])
    share = np.array([shares[key] for key in keys])
    print(f'{omega[200] / 2e12 / np.pi:.2f} THz, {speed:.1f} angstrom/ps, at the row after {arrival:.2f} ps, lifetime '
          f'{lifetime_in:.2f} ps, of the outgoing waves {out.min():.2f} to {out.max():.2f} ps. Left out: {left_out:.4f}')
    decayed = [surviving_share(share, time, arrival, lifetime_in, out) for time in times]
    return shares, [dict(zip(keys, values)) for values in decayed]


def snapshots(name, folder, cold=False):
    files = sorted(Path(folder).glob(f'energy.{name}.*'))
    for file in files:
        seed = file.name.split('.')[-1]
        if (seed == '0') != cold:
            continue
        rows = np.atleast_2d(np.loadtxt(file))
        for n in np.unique(rows[:, 0]).astype(int):
            energy = {int(s): value for m, s, value in rows if m == n}
            if len(energy) == 3 and Path(folder, f'profile.{name}.{seed}.{n}.-1').exists():
                yield f'{name}.{seed}.{n}', energy


def read_profile(path):
    """Twice the kinetic energy of each layer [eV], shape (times, layers)"""
    values, lines = [], iter(open(path))
    for line in lines:
        if line.startswith('#'):
            continue
        count = int(line.split()[1])
        block = np.array([next(lines).split() for _ in range(count)], dtype=float)
        values.append(2 * block[:, -1] * block[:, -2])
    return np.array(values)


def reduced(packet, tag, folder, periods=PERIODS):

    """Odd part of the motion, averaged along the pores, shape (frames, atoms of one period, 6)"""

    cache = Path(folder) / f'odd.{tag}.npy'
    if not cache.exists():
        frames = []
        for plus, minus in zip(*(read_dump(Path(folder) / f'frames.{tag}.{s}') for s in (1, -1))):
            odd = odd_part(plus['atoms'][:, 1:], minus['atoms'][:, 1:])
            frames.append(odd.reshape(periods, packet.wide, 6).mean(axis=0))
        np.save(cache, np.array(frames))
    return np.load(cache)


def gather(packet, name, folder, cold=False):

    """All snapshots: the odd part, the layer profiles of the even part [share] and the energy of the packet [eV]"""

    odd, even, added = [], [], []
    for tag, energy in snapshots(name, folder, cold):
        profile = [read_profile(Path(folder) / f'profile.{tag}.{s}') for s in (1, -1, 0)]
        if len(profile[1]) < len(profile[2]):
            print(f'{tag} is not complete')
            continue
        odd.append(reduced(packet, tag, folder))
        added.append(even_part(energy[1], energy[-1], energy[0]))
        even.append(even_part(*profile))
    return np.array(odd), np.array(even) / np.mean(added), float(np.mean(added))


def pictures(packet, odd, cold, folder, tag='row.1.1', half=225.0):

    """
    Writes atoms.row.npz: displacement of the atoms along z at the times SHOWN [1e-5 angstrom], within "half" of the row

    "cold" and "mean", the mean over the snapshots, are averages along the pores, and hold for each period of the box. "one"
    is the odd part in a single snapshot, for every period: the wave, and what collisions made of it
    """

    chosen = [int(round(time / FRAME)) for time in SHOWN]
    height = packet.positions[:, 2] - middle_of(packet)
    near = np.abs(height) < half
    frames = zip(*(read_dump(Path(folder) / f'frames.{tag}.{s}') for s in (1, -1)))
    one = [odd_part(plus['atoms'][:, 3], minus['atoms'][:, 3]).reshape(-1, packet.wide)[:, near]
           for n, (plus, minus) in enumerate(frames) if n in chosen]
    values = {'cold': cold[0][chosen][:, near, 2], 'mean': odd.mean(axis=0)[chosen][:, near, 2], 'one': np.array(one)}
    place = np.column_stack([packet.positions[:, 0] - packet.box[0] / 2, packet.positions[:, 1], height])[near]
    np.savez_compressed(Path(folder) / 'atoms.row.npz', time=SHOWN, box=packet.box[:2], position=place.astype(np.float32),
                        **{key: np.round(1e5 * value).astype(np.int16) for key, value in values.items()})


def middle_of(packet):
    edge = LAYERS * 2 * packet.cells
    return (packet.positions[edge, 2] + packet.positions[-edge - 1, 2]) / 2


def analyse(name, folder='.', table=None):

    packet = packet_of(name, folder)
    table = Lifetimes(table or Path(folder) / 'lifetimes.csv')
    modes = Modes(packet, whole=name == 'crystal')

    def waves(odd):
        return np.array([[modes.amplitudes(state) for state in frames] for frames in odd])

    odd, even, added = gather(packet, name, folder)
    times = FRAME * np.arange(odd.shape[1])
    waves_warm = waves(odd) * np.sqrt(PERIODS / added)  # Snapshot, frame, ...: |amplitude|^2 is a share of the energy
    print(f'{name}: {len(odd)} snapshots, the packet adds {added:.3f} eV, {modes.energy(waves_warm[0, 0]).sum():.4f} of it in the '
          'modes at the start')
    if name == 'crystal':
        analyse_crystal(packet, table, modes, times, waves_warm, folder)
    else:
        analyse_row(packet, table, modes, times, waves_warm, waves, even, folder)
        pictures(packet, odd, gather(packet, name, folder, cold=True)[0], folder)


def analyse_crystal(packet, table, modes, times, warm, folder):

    """Decay of the packet where nothing is in its way, and its lifetime with a standard error (jackknife)"""

    def total(chosen):
        return np.array([coherent_energy(chosen[:, n], lambda x: modes.energy(x).sum()) for n in range(len(times))]).T

    coherent, coherent_se = total(warm)
    use, number = (times >= 0.5) & (times <= 5), len(warm)
    others = [fit_lifetime(times[use], total(np.delete(warm, n, axis=0))[0][use]) for n in range(number)]
    k, *_ = packet.incoming()
    print(f'lifetime {fit_lifetime(times[use], coherent[use]):.2f} +- {np.sqrt((number - 1) * np.var(others)):.2f} ps, '
          f'phono3py {table(k[200], 2):.2f} ps')
    rows = np.column_stack([times, coherent, coherent_se, np.exp(-times / table(k[200], 2))])
    np.savetxt(Path(folder) / 'decay.crystal.csv', rows, delimiter=',', fmt='%.5f', comments='',
               header='time_ps,waves,waves_se,model')


def analyse_row(packet, table, modes, times, warm, waves, even, folder):

    late = [n for n, time in enumerate(times) if time >= LEFT]
    at, count = int(round(TIME / FRAME)), len(warm)
    shares, decayed = model(packet, table, times[late], folder)
    now = decayed[late.index(at)]
    cold_odd, cold_even, cold_added = gather(packet, 'row', folder, cold=True)
    cold = waves(cold_odd)[0] * np.sqrt(PERIODS / cold_added)
    share, share_se = coherent_energy(warm[:, at], modes.energy)
    rows = np.array([(*key, shares.get(key, 0), cold_share, now.get(key, 0), *found) for key, cold_share, *found
                     in zip(modes.keys, modes.energy(cold[at]), share, share_se)])
    rows = rows[np.max(rows[:, 3:5], axis=1) > 5e-4]
    np.savetxt(Path(folder) / 'waves.row.csv', rows, delimiter=',', fmt=3 * ['%d'] + 5 * ['%.5f'], comments='',
               header='side,order,band,green_0K,lammps_0K,model_300K,lammps_300K,lammps_300K_se')

    # Energy that is still a wave, and all energy, on each side of the middle of the row and on both
    half = even.shape[2] // 2
    window = [slice(int(round(times[n] / SLICE)) - 3, int(round(times[n] / SLICE)) + 2) for n in late]
    columns = [times[late]]
    for sides, cut in (((0,), slice(None, half)), ((1,), slice(half, None)), ((0, 1), slice(None))):
        wave = np.array([coherent_energy(warm[:, n][:, list(sides)], lambda x: np.sum(np.abs(x) ** 2)) for n in late]).T
        every = np.array([snapshot_mean(even[:, w][:, :, cut].sum(axis=2).mean(axis=1)) for w in window]).T
        columns += [*wave, [sum(v for key, v in one.items() if key[0] in sides) for one in decayed], *every,
                    [np.sum(np.abs(cold[n][list(sides)]) ** 2) for n in late],
                    [cold_even[0][w][:, cut].sum(axis=1).mean() for w in window]]
    names = 'waves', 'waves_se', 'model', 'all', 'all_se', 'waves_0K', 'all_0K'
    np.savetxt(Path(folder) / 'decay.row.csv', np.column_stack(columns), delimiter=',', fmt='%.5f', comments='',
               header='time_ps,' + ','.join(f'{x}_{side}' for side in ('back', 'passed', 'both') for x in names))
    np.savez_compressed(Path(folder) / 'map.row.npz', warm=even.mean(axis=0).astype(np.float32),
                        cold=cold_even[0].astype(np.float32))
    print(f'{count} snapshots\n' + np.array2string(rows, precision=4, suppress_small=True))


if __name__ == '__main__':
    {'write': write, 'lifetimes': lifetimes, 'analyse': analyse}[sys.argv[1]](*sys.argv[2:])
