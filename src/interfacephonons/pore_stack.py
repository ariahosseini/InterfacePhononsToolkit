"""
Rows of pores one behind the other as waves: packets that start between them, and the heat current of the whole crystal

pore_row.py follows phonons as particles from row to row. Each row scatters them as waves do, but waves from different rows do
not interfere. Here the atoms of all rows and of the crystal between them move together, with harmonic forces. PoreStack puts
the force constants together from those of one row (interfacephonons.interface_conductance.Interface), so a stack needs no new molecular
dynamics. Two things can be computed with it:

- evolve() lets a packet run, as LAMMPS would for small displacements, and records its energy by layer and its heat current.
  follow_rays() does the same with particles, so the difference is the interference between rows.
- current_correlation() gives the heat current autocorrelation of a crystal with rows without end, from its normal modes.

Heat current. With e_i = v_i^2/2 + sum_j u_i.D_ij.u_j/2 for the energy of atom i, in mass weighted displacements u, the current
is the rate of change of sum_i z_i e_i:

    J = 1/2 sum_ij (z_j - z_i) v_i . D_ij u_j

For a packet in a perfect crystal it is the energy times the group velocity. How the energy of a bond is shared among its atoms
is a convention, and with this one J is not 0 when a crystal with pores moves as a whole. So this module takes off

    1/2 sum_i v_i . S_i u_i,    S_i = symmetric part of sum_j (z_j - z_i) D_ij

which is the rate of change of 1/4 sum_i u_i.S_i u_i. It moves energy within the reach of the forces, to and fro, and changes
neither the heat that a packet carries over a distance nor the conductivity. The papers do not have these equations. They
follow from Newton's law for harmonic forces, and the tests check them.

Axes as in Interface: x along a row, y along the pores, z across the rows. Units: lengths in angstrom, times in ps, wave vectors
in 1/angstrom, angular frequencies in rad/ps, force constants D in 1/ps^2. Energies of packets have the unit of the start.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_array
from scipy.sparse.linalg import splu, spsolve_triangular
from scipy.spatial import cKDTree

BOLTZMANN = 1.380649e-23  # [J/K]


class PoreStack:

    """
    Rows of pores with perfect crystal between them

    :arg
        interface: interfacephonons.interface_conductance.Interface
            One row, with the same crystal below and above
        gaps: list of int
            Layers of perfect crystal below the first row, between the rows, and above the last one, so one more than there are
            rows. They add to the crystal that is part of "interface"
        periodic: bool
            Repeat the stack without end along z. Otherwise its ends are free

    Attributes:
        positions: of the atoms [angstrom], shape (n, 3)
        layer: number of the layer that each atom is in, shape (n,). Layers have the thickness of those of the crystal
        rows: z of the middle of each row [angstrom]
        height: of the stack along z [angstrom]
        area: of its cross section [angstrom^2]
    """

    def __init__(self, interface, gaps, periodic: bool = False):

        crystal = self.crystal = interface.crystals[0]
        self.interface, self.area = interface, interface.area
        sites, thick = crystal.blocks.shape[1]//3, crystal.thickness
        i, j, images, blocks = interface._links
        region = interface.positions
        bottom, top = interface.points
        count = len(bottom)
        self.basis = region[:sites] - [*bottom[0], region[0, 2]]
        lift = region[-count*sites, 2] - region[0, 2]  # From the first layer of the region to its last one
        up = crystal.vectors[crystal.steps == 1]
        shift = up[np.argmin(np.linalg.norm(up, axis=1)), :2]

        # Pieces from bottom to top: a layer of crystal or a region. Each is known by its first atom, z, and first and last layer
        positions, links, ends, plain, self.rows = [], [], [], [], []
        atoms, z, points = 0, 0.0, bottom - shift*gaps[0]
        for n, gap in enumerate(gaps):
            for _ in range(gap):
                cell = points[:, None] + self.basis[:, :2]
                height = np.broadcast_to(z + self.basis[:, 2], cell.shape[:2])
                positions.append(np.concatenate([cell, height[..., None]], axis=-1).reshape(-1, 3))
                links.append(self._crystal_links(crystal, points, points, 0, atoms, atoms))
                ends.append((points, atoms, points, atoms))
                plain.append(True)
                atoms, z, points = atoms + count*sites, z + thick, points + shift
            if n == len(gaps) - 1:
                break
            self._match(points, bottom)
            positions.append(region + [0, 0, z - region[0, 2]])
            links.append((i + atoms, j + atoms, images, blocks*1e-24))
            ends.append((bottom, atoms, top, atoms + len(region) - count*sites))
            plain.append(False)
            self.rows.append(z + lift/2 + self.basis[:, 2].mean())
            atoms, z, points = atoms + len(region), z + lift + thick, top + shift
        self.positions, self.height = np.concatenate(positions), z
        self.rows = np.array(self.rows)
        pairs = list(zip(ends, ends[1:])) + ([(ends[-1], ends[0])] if periodic else [])
        for below, above in pairs:
            links.append(self._crystal_links(crystal, below[2], above[0], 1, below[3], above[1]))
            links.append(self._crystal_links(crystal, above[0], below[2], -1, above[1], below[3]))
        self._i, self._j, self._images, self._blocks = (np.concatenate(part) for part in zip(*links))
        away = self.positions[self._j, 2] - self.positions[self._i, 2]
        self._turns = -np.round(away/z) if periodic else np.zeros(len(away))  # Periods along z between the two atoms
        self._away = away + z*self._turns
        if periodic and interface.masses is not None:
            self._hold_still(np.sqrt(np.concatenate([np.tile(interface.masses[:sites], len(part)//sites) if crystal_piece else
                                                     interface.masses for part, crystal_piece in zip(positions, plain)])))
        self._anchors = [piece[:2] for piece in ends] + [piece[2:] for piece in ends]
        self._shift = shift
        self.layer = np.clip(np.floor(self.positions[:, 2]/thick + 1e-3), 0, None).astype(int)

    def _local(self):
        """S_i of the text above as a block diagonal matrix [angstrom/ps^2]"""
        total = np.zeros((len(self.positions), 3, 3))
        np.add.at(total, self._i, self._blocks*self._away[:, None, None])
        rows = 3*np.arange(len(total))[:, None, None] + np.arange(3)[:, None]
        rows = np.broadcast_to(rows, total.shape)
        return csr_array((((total + total.transpose(0, 2, 1))/2).ravel(), (rows.ravel(), rows.transpose(0, 2, 1).ravel())),
                         shape=(3*len(total),)*2)

    def _hold_still(self, weight):
        """Correct the force of each atom on itself, so that no force acts when all atoms move together"""
        force = np.zeros((len(weight), 3, 3))
        np.add.at(force, self._i, self._blocks*(weight[self._j]/weight[self._i])[:, None, None])
        own = np.flatnonzero((self._i == self._j) & ~self._images.any(axis=1) & (self._turns == 0))
        self._blocks[own] -= (force[self._i[own]] + force[self._i[own]].transpose(0, 2, 1))/2

    def _match(self, points, others):
        """For each lattice point the equal one among the others, and the vector of the supercell between them"""
        fraction = (points[:, None] - others)@np.linalg.inv(self.interface.supercell)
        turns = np.round(fraction)
        distance = np.linalg.norm((fraction - turns)@self.interface.supercell, axis=-1)
        partner = np.argmin(distance, axis=1)
        here = np.arange(len(points))
        if distance[here, partner].max() > 0.2:
            raise ValueError("the layers of crystal do not fit between the rows. Use one more or one less")
        return partner, turns[here, partner]@self.interface.supercell

    def _crystal_links(self, crystal, points, others, step, first, second):
        """Force constants between two layers of crystal, whose atoms start at the numbers first and second"""
        sites = crystal.blocks.shape[1]//3
        chosen = np.flatnonzero(crystal.steps == step)
        found = []
        for vector, block in zip(crystal.vectors[chosen, :2], crystal.blocks[chosen]):
            partner, images = self._match(points + vector, others)
            for a in range(sites):
                for b in range(sites):
                    part = np.broadcast_to(block[3*a:3*a + 3, 3*b:3*b + 3]*1e-24, (len(points), 3, 3))
                    found.append((first + sites*np.arange(len(points)) + a, second + sites*partner + b, images, part))
        return tuple(np.concatenate(part) for part in zip(*found))

    def matrix(self, wave_vector=(0.0, 0.0, 0.0), current: bool = False):

        """
        Dynamical matrix D [1/ps^2], or with "current" the matrix (z_j - z_i) D_ij [angstrom/ps^2]

        :arg
            wave_vector: of the wave along x and y, and along z for a periodic stack [1/angstrom]
        :returns
            matrix: csr_array of shape (3 n, 3 n), real for the wave vector 0
        """

        k = np.asarray(wave_vector, dtype=float)
        blocks = self._blocks*(self._away[:, None, None] if current else 1)
        if k.any():
            blocks = blocks*np.exp(1j*(self._images@k[:2] + self.height*k[2]*self._turns))[:, None, None]
        rows = np.broadcast_to(3*self._i[:, None, None] + np.arange(3)[:, None], blocks.shape)
        columns = np.broadcast_to(3*self._j[:, None, None] + np.arange(3), blocks.shape)
        size = 3*len(self.positions)
        result = csr_array((blocks.ravel(), (rows.ravel(), columns.ravel())), shape=(size, size))
        # Newton's third law holds in the force constants only to about 1e-6
        return ((result + (-1 if current else 1)*result.conj().T)/2).tocsr()

    def packet(self, center, axis, sigma: float, start: float, periods: int = 8, points: int = 401):

        """
        A plane wave along x and y with a Gaussian along z, in one band of the crystal

        :arg
            center: np.ndarray
                Wave vector [1/angstrom], shape (3,). Along x and y it has to fit the stack: 0, or the one for matrix()
            axis: np.ndarray
                Direction in which the atoms move: picks the acoustic band, shape (3,)
            sigma: float
                Width in k_z [1/angstrom]. The energy has the standard deviation 1/(sqrt(2) sigma) along z
            start: float
                z of its middle [angstrom]
        :returns
            u, v: np.ndarray
                Mass weighted displacements and velocities, with an energy of 1, shape (3 n,). Real for center[:2] = 0
            omega, speed, weight: np.ndarray
                Angular frequencies [rad/ps], group velocity along z [angstrom/ps] and share of the energy of the waves in it
        """

        center = np.asarray(center, dtype=float)
        k = np.tile(center, (points, 1))
        k[:, 2] += np.linspace(-5, 5, points)*sigma
        value, vector = np.linalg.eigh(self.crystal.matrix(k)*1e-24)
        sites = len(self.basis)
        wanted = np.tile(np.asarray(axis, dtype=float), sites)/np.sqrt(sites)/np.linalg.norm(axis)
        band, middle = np.empty((points, 3*sites), dtype=complex), points//2
        omega = np.empty(points)
        for n in [*range(middle, points), *range(middle - 1, -1, -1)]:
            near = wanted if n == middle else band[n - 1] if n > middle else band[n + 1]
            overlap = vector[n].conj().T@near
            best = np.argmax(np.abs(overlap[:3] if n == middle else overlap))
            same = np.abs(value[n] - value[n, best]) < 1e-6*value[n, best]  # Bands that touch
            one = vector[n][:, same]@overlap[same]
            band[n], omega[n] = one/np.linalg.norm(one), np.sqrt(value[n, best])
        site, lattice = self._lattice(start)
        lattice = lattice - [0, 0, start]
        amplitude = np.exp(-(k[:, 2] - center[2])**2/(2*sigma**2))
        near = np.abs(lattice[:, 2]) < 8/sigma
        u, v = np.zeros((2, len(lattice), 3), dtype=complex)
        place = lattice[near]
        for a in range(sites):
            here = np.flatnonzero(near)[site[near] == a]
            waves = np.exp(1j*place[site[near] == a]@k.T)*amplitude
            u[here] = waves@band[:, 3*a:3*a + 3]
            v[here] = waves@(-1j*omega[:, None]*band[:, 3*a:3*a + 3])
        u, v = u.ravel(), v.ravel()
        if not center[:2].any():
            u, v = u.real, v.real
        matrix = self.matrix([*center[:2], 0])
        energy = (np.vdot(v, v) + np.vdot(u, matrix@u)).real/2
        weight = amplitude**2*omega**2
        return u/np.sqrt(energy), v/np.sqrt(energy), omega, np.gradient(omega, k[:, 2]), weight/weight.sum()

    def _lattice(self, start):
        """
        Site of each atom in its cell, and the lattice point that it belongs to, for the perfect crystal that goes through the
        layer closest to the height "start"
        """
        sites, thick = len(self.basis), self.crystal.thickness
        points, atom = min(self._anchors, key=lambda anchor: abs(self.positions[anchor[1], 2] - start))
        z = self.positions[atom, 2] - self.basis[0, 2]
        layers = np.arange(-int(z/thick) - 2, int((self.height - z)/thick) + 3)[:, None, None]
        flat = points + layers*self._shift
        lattice = np.concatenate([flat, np.broadcast_to(z + layers*thick, (*flat.shape[:2], 1))], axis=-1)
        ideal = (lattice[:, :, None] + self.basis).reshape(-1, 3)
        # Compare within one supercell and its neighbors
        cell = np.eye(3)
        cell[:2, :2] = self.interface.supercell

        def whole(positions):
            return np.floor(positions@np.linalg.inv(cell)*[1, 1, 0])@cell

        images = [np.array([a, b, 0])@cell for a in (-1, 0, 1) for b in (-1, 0, 1)]
        copies = np.concatenate([ideal - whole(ideal) + image for image in images])
        _, index = cKDTree(copies).query(self.positions - whole(self.positions))
        site = index % sites
        return site, copies[index] - self.basis[site] + whole(self.positions)


@dataclass
class Run:

    """
    What a packet did

    time: [ps], shape (m,)
    energy: by layer, as a share of the energy at the start, shape (m, layers)
    current: heat current along z over the energy at the start [angstrom/ps], shape (m,)
    absorbed: energy that the lower and the upper half of the absorbing layers have taken up, shape (m, 2)
    u, v: mass weighted displacements and velocities at the end, shape (3 n,)
    """

    time: np.ndarray
    energy: np.ndarray
    current: np.ndarray
    absorbed: np.ndarray
    u: np.ndarray
    v: np.ndarray


def evolve(stack: PoreStack, u, v, duration: float, wave_vector=(0.0, 0.0), step: float = 0.002, every: int = 25, damping=None,
           inside=None):

    """
    Move the atoms with harmonic forces (velocity Verlet)

    :arg
        u, v: np.ndarray
            Mass weighted displacements and velocities at the start, shape (3 n,) or for several packets (3 n, p)
        duration, step: float
            [ps]
        wave_vector: of the packets along x and y [1/angstrom]
        every: int
            Steps between two records
        damping: np.ndarray
            Rate g [1/ps] of a friction -g v for each atom, which absorbs the waves that leave, shape (n,). See
            interfacephonons.hole_scattering.absorbing_layers
        inside: np.ndarray
            True for the atoms whose heat current counts, shape (n,). All by default
    :returns
        runs: Run, or a list of them for several packets
    """

    single = np.ndim(u) == 1
    u, v = (np.array(x, order="C").reshape(len(x), -1) for x in (u, v))
    k = [*wave_vector, 0.0]
    matrix, across = stack.matrix(k), stack.matrix(k, current=True) - stack._local()
    count = len(stack.positions)
    g = np.zeros((3*count, 1)) if damping is None else np.repeat(damping, 3)[:, None]
    keep = np.exp(-g*step/2)
    counts = np.ones((3*count, 1)) if inside is None else np.repeat(inside, 3)[:, None].astype(float)
    lower = np.repeat(stack.positions[:, 2] < stack.height/2, 3)
    layers = np.repeat(stack.layer, 3)
    by_layer = csr_array((np.ones(3*count), (layers, np.arange(3*count))), shape=(layers.max() + 1, 3*count))
    absorbed, records = np.zeros((2, u.shape[1])), []
    force = -(matrix@u)
    total = (np.sum(np.abs(v)**2, axis=0) - np.sum((u.conj()*force).real, axis=0))/2

    def lose(v):
        new = v*keep
        lost = (np.abs(v)**2 - np.abs(new)**2)/2
        absorbed[0] += lost[lower].sum(axis=0)
        absorbed[1] += lost[~lower].sum(axis=0)
        return new

    steps = round(duration/step)
    for n in range(steps + 1):
        if n % every == 0:
            energy = by_layer@((np.abs(v)**2 - (u.conj()*force).real)/2)
            current = np.sum((v.conj()*(across@u)).real*counts, axis=0)/2
            records.append((n*step, energy/total, current/total, absorbed/total))
        if n == steps:
            break
        if damping is not None:
            v = lose(v)
        v = v + step/2*force
        u = u + step*v
        force = -(matrix@u)
        v = v + step/2*force
        if damping is not None:
            v = lose(v)
    time, energy, current, taken = (np.array(part) for part in zip(*records))
    runs = [Run(time, energy[..., p], current[:, p], taken[..., p], u[:, p], v[:, p])
            for p in range(u.shape[1])]
    return runs[0] if single else runs


@dataclass
class Rays:

    """
    What particles did that started like a packet, see follow_rays

    time: [ps], shape (m,)
    place: z of each particle [angstrom], shape (m, num)
    speed: velocity along z [angstrom/ps], shape (m, num). All particles carry the same energy
    """

    time: np.ndarray
    place: np.ndarray
    speed: np.ndarray


def follow_rays(stack: PoreStack, center, axis, sigma: float, start: float, time, num: int = 4000, frequencies: int = 24,
                rng=None) -> Rays:

    """
    Particles with the frequencies and places of a packet. At each row they draw the next wave from the S matrix of that row,
    so energy is shared as in evolve(), but without interference between waves from different rows

    :arg
        center, axis, sigma, start: see PoreStack.packet
        time: np.ndarray
            Evenly spaced from 0 [ps], shape (m,). A particle may meet several rows between two of them
        num: int
            Number of particles for each frequency
        frequencies: int
            Number of frequencies that stand for the packet, with equal energies
        rng: None, int or np.random.Generator
            Generator or its seed
    """

    rng = np.random.default_rng(rng)
    *_, omega, _, weight = stack.packet(center, axis, sigma, start)
    order = np.argsort(omega)
    levels = np.interp((np.arange(frequencies) + 0.5)/frequencies, np.cumsum(weight[order]) - weight[order]/2, omega[order])
    axis = np.tile(np.asarray(axis, dtype=float), len(stack.basis))
    runs = []
    for level in levels:
        result = stack.interface.scattering(np.asarray(center[:2], dtype=float), level*1e12)
        arriving = np.argsort(result.side_in, kind="stable")  # Up below the row, then down above it
        leaving = np.argsort(-result.side_out, kind="stable")  # The same waves: up above, then down below
        vectors = np.array(result.vectors_in)[arriving]
        # The waves on both sides of S need the same phase, and where polarizations are equal in energy, the same mixture
        overlap = vectors.conj()@np.array(result.vectors_out)[leaving].T
        same = np.linalg.norm(result.wave_vector_in[arriving][:, None] - result.wave_vector_out[leaving], axis=-1) < 1e-5
        amplitude = (overlap*same)@result.amplitude[np.ix_(leaving, arriving)]
        speed = result.velocity_in[arriving, 2]
        k = result.wave_vector_in[arriving]
        # Turn equal waves so that one of them moves along "axis": the mirror planes of the row then keep them apart
        turn = np.eye(len(k), dtype=complex)
        left = list(range(len(k)))
        while left:
            group = [n for n in left if np.linalg.norm(k[n] - k[left[0]]) < 1e-5 and speed[n]*speed[left[0]] > 0]
            left = [n for n in left if n not in group]
            if len(group) > 1:
                along = vectors[group].conj()@axis
                full = np.linalg.qr(np.column_stack([along, np.eye(len(group))]))[0][:, :len(group)]
                if np.linalg.norm(along) > 1e-3*np.linalg.norm(axis):
                    turn[np.ix_(group, group)] = full
        shares = np.abs(turn.conj().T@amplitude@turn).T**2
        shares /= shares.sum(axis=1, keepdims=True)
        likeness = np.abs((turn.T@vectors)@axis)*(speed > 0)*(np.linalg.norm(k[:, :2] - center[:2], axis=1) < 1e-5)
        closest = np.abs(k[:, 2] - center[2]) < 5*sigma
        mode = np.full(num, np.argmax(likeness*closest))
        runs.append(_walk(mode, speed, np.cumsum(shares, axis=1), stack.rows, start + rng.normal(0, 1/np.sqrt(2)/sigma, num),
                          np.asarray(time), rng))
    return Rays(np.asarray(time), *(np.concatenate(part, axis=1) for part in zip(*runs)))


def _walk(mode, speed, cumulative, rows, z, time, rng):
    """Places and velocities, shape (len(time), num), of particles that change their mode when they cross a row"""
    walls = np.concatenate([[-np.inf], rows, [np.inf]])
    cell = np.searchsorted(rows, z)
    mode, places, speeds = mode.copy(), [z], [speed[mode]]
    for step in np.diff(time):
        left, z = np.full(len(z), step), z.copy()
        moving = np.arange(len(z))
        while moving.size:
            v = speed[mode[moving]]
            wall = np.where(v > 0, walls[cell[moving] + 1], walls[cell[moving]])
            need = (wall - z[moving])/v
            hit = need < left[moving]
            stop = moving[~hit]
            z[stop] += v[~hit]*left[stop]
            moving, v, wall = moving[hit], v[hit], wall[hit]
            left[moving] -= need[hit]
            z[moving] = wall
            draw = rng.random(len(moving))[:, None]
            mode[moving] = np.minimum(np.sum(cumulative[mode[moving]] < draw, axis=1), len(speed) - 1)
            passed = v*speed[mode[moving]] > 0
            cell[moving[passed]] += np.sign(v[passed]).astype(int)
        places.append(z)
        speeds.append(speed[mode])
    return np.array(places), np.array(speeds)


def current_correlation(stack: PoreStack, wave_vectors, weights, time, edges=None, decay=None):

    """
    Heat current autocorrelation along z of a periodic stack with harmonic forces and classical statistics, by frequency

    Every pair of normal modes n and m with the same wave vector contributes a beat. With the
    energy k_B T in each mode,

        A(t) = k_B/V sum_nm |W_nm|^2 cos((omega_n - omega_m) t) e^{-(g_n + g_m) t/2},
        W_nm = [(omega_n + omega_m) <n|dD/dk_z|m> + i (omega_n - omega_m) <n|S|m>]/(4 omega_n omega_m)

    and the same with -omega_m for omega_m: fast beats, because kinetic and potential energy take turns. Their integral over
    time is 0. Pairs n = m give the squared group velocities, which do not decay without collisions: waves that belong to all
    rows.

    :arg
        stack: PoreStack
            Periodic
        wave_vectors, weights: np.ndarray
            In the Brillouin zone of the stack [1/angstrom], shape (p, 3), and their shares of the zone, shape (p,)
        time: np.ndarray
            [ps], shape (m,)
        edges: np.ndarray
            Limits of frequency ranges [rad/ps], shape (b + 1,). One range by default. A pair counts for half in the range of
            each of its modes
        decay: function
            Takes angular frequencies and gives the rates g = 1/lifetime [1/ps]. None by default
    :returns
        acf: np.ndarray
            [k_B/(volume of the stack) angstrom^2/ps^2], shape (m, b). The volume is that of the solid if it is counted so
    """

    time = np.asarray(time, dtype=float)
    edges = np.array([0, np.inf]) if edges is None else np.asarray(edges, dtype=float)
    result, local = np.zeros((len(time), len(edges) - 1)), stack._local()
    for k, weight in zip(wave_vectors, weights):
        value, vector = eigh(stack.matrix(k).toarray(), driver="evr", overwrite_a=True, check_finite=False)
        omega = np.sqrt(np.clip(value, 1e-12, None))
        apart = vector.conj().T@(stack.matrix(k, current=True)@vector)
        shared = vector.conj().T@(local@vector)
        both, change = omega[:, None] + omega, omega[:, None] - omega
        scale = 4*omega[:, None]*omega/np.sqrt(weight)
        rate = np.zeros(len(omega)) if decay is None else decay(omega)
        phase = np.exp(np.multiply.outer(1j*omega - rate/2, time))  # (modes, times)
        beats = np.abs((both*apart - change*shared)/scale)**2
        part = phase.real*(beats@phase.real) + phase.imag*(beats@phase.imag)
        beats = np.abs((change*apart - both*shared)/scale)**2
        part += phase.real*(beats@phase.real) - phase.imag*(beats@phase.imag)
        group = np.searchsorted(edges, omega, side="right") - 1
        for b in range(result.shape[1]):
            result[:, b] += part[group == b].sum(axis=0)
    return result


def thermal_correlation(stack: PoreStack, wave_vectors, weights, time, samples: int = 4, step: float = 0.002, rng=None):

    """
    The same as current_correlation from atoms that move, for stacks with too many atoms for all normal modes

    With the state x = (u, v), the current x^H B x and the covariance k_B T C of a crystal in equilibrium, C = diag(1/D, 1),

        A(t) = 2 k_B/V Tr[C B C B(t)] = 2 k_B/V <(C B x)(t)^H B x(t)>

    for random states x with the covariance C. Both x and C B x move with harmonic forces. The noise is smaller the more atoms
    there are. All beats are included, also those at the sum of two frequencies.

    :arg
        stack, wave_vectors, weights: see current_correlation
        time: np.ndarray
            Evenly spaced from 0, in multiples of step [ps], shape (m,)
        samples: int
            Random states for each wave vector
        step: float
            Of velocity Verlet [ps]
        rng: None, int or np.random.Generator
            Generator or its seed
    :returns
        acf, acf_se: np.ndarray
            And its standard error [k_B/(volume of the stack) angstrom^2/ps^2], shape (m,)
    """

    rng = np.random.default_rng(rng)
    every = round((time[1] - time[0])/step)
    if abs(every*step - (time[1] - time[0])) > 1e-9:
        raise ValueError("time has to be in multiples of step")
    size = 3*len(stack.positions)
    values, local = np.zeros((len(time), len(weights), samples)), stack._local()
    for n, k in enumerate(wave_vectors):
        matrix, across = stack.matrix(k), stack.matrix(k, current=True) - local
        back = across.conj().T.tocsr()
        # Without exchange of rows, D = L U with U = diagonal L^H
        solver = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        if not np.array_equal(solver.perm_r, solver.perm_c):
            raise ValueError("the stack is not stable at this wave vector")
        noise = (rng.normal(size=(2, size, samples)) + 1j*rng.normal(size=(2, size, samples)))/np.sqrt(2)
        diagonal = solver.U.diagonal().real
        u = spsolve_triangular(solver.U.tocsr(), np.sqrt(diagonal)[:, None]*noise[0], lower=False)[solver.perm_c]
        v = noise[1]
        # B x = (M^H v, M u)/4 with M = across
        other = solver.solve(back@v)/4, (across@u)/4
        u, v = np.hstack([u, other[0]]), np.hstack([v, other[1]])
        force = -(matrix@u)
        for m in range(len(time)):
            part = np.sum(v[:, samples:].conj()*(across@u[:, :samples]) +
                          u[:, samples:].conj()*(back@v[:, :samples]), axis=0).real/4
            values[m, n] = 2*part
            if m == len(time) - 1:
                break
            for _ in range(every):
                v += step/2*force
                u += step*v
                force = -(matrix@u)
                v += step/2*force
    weights = np.asarray(weights, dtype=float)
    error = values.std(axis=2, ddof=1)/np.sqrt(samples)
    return values.mean(axis=2)@weights, np.sqrt(error**2@weights**2)


def ray_correlation(table, rows, height: float, time, num: int = 100000, decay=None, rng=None):

    """
    The same as current_correlation for particles that follow the S matrix of each row and do not interfere

    :arg
        table: interfacephonons.pore_row.RowTable
            All rows are the same
        rows, height: np.ndarray, float
            z of each row within one period, and the period [angstrom]
        time: np.ndarray
            Evenly spaced from 0 [ps], shape (m,)
        num: int
            Number of particles
        decay: function
            See current_correlation
        rng: None, int or np.random.Generator
            Generator or its seed
    :returns
        acf, acf_se: np.ndarray
            And its standard error [k_B/volume angstrom^2/ps^2], shape (m,): k_B times a density of modes [1/angstrom^3]
    """

    rng = np.random.default_rng(rng)
    order = np.argsort(rows)
    rows = np.asarray(rows, dtype=float)[order]
    before = np.diff(rows, prepend=rows[-1] - height)  # Width of the gap below each row
    start = np.searchsorted(np.cumsum(table.density), rng.uniform(0, table.density.sum(), num), side="right")
    speed = 10*table.velocity[:, 0]
    mode, gap = start.copy(), rng.choice(len(rows), num, p=before/before.sum())
    z = rng.uniform(0, 1, num)*before[gap]  # Above the lower row of the gap
    first, total = speed[start], []
    rate = np.zeros(num) if decay is None else decay(table.omega[start])
    for now, step in zip(time, np.diff(time, prepend=time[0])):
        left, moving = np.full(num, step), np.arange(num if step else 0)
        while moving.size:
            v = speed[mode[moving]]
            need = np.where(v > 0, before[gap[moving]] - z[moving], z[moving])/np.abs(v)
            hit = need < left[moving]
            z[moving[~hit]] += (v*left[moving])[~hit]
            moving, v = moving[hit], v[hit]
            left[moving] -= need[hit]
            mode[moving] = table.scatter(mode[moving], rng)
            new = speed[mode[moving]]
            # The row above the gap g has the number g, the one below it g - 1
            above = np.where(v > 0, gap[moving], gap[moving] - 1)
            gap[moving] = np.where(new > 0, above + 1, above) % len(rows)
            z[moving] = np.where(new > 0, 0.0, before[gap[moving]])
        product = first*speed[mode]*np.exp(-rate*now)
        total.append((product.mean(), product.std()/np.sqrt(num)))
    return tuple(np.array(total).T*table.density.sum()/1000)
