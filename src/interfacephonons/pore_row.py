"""
Ray tracing in which the harmonic Green's function decides how a row of pores scatters a phonon

The other ray tracing models scatter phonons like particles, by mirror reflection or in a random direction. That holds for
wavelengths much shorter than the pores and their distance. Here a row of pores is an "interface" with the same crystal on
both sides, and interfacephonons.interface_conductance computes its S matrix: for each phonon that arrives, the share of its energy that
leaves in each phonon with the same frequency, on either side. This includes the interference of waves from all pores of the
row, the change of polarization and the bands of the real crystal. RowTable holds these shares, and a phonon that meets a row
draws its next mode from them.

What a periodic row conserves: the frequency, the wave vector along the pores, and the wave vector along the row up to
multiples of 2 pi/pitch. So the table falls into small blocks, one for each frequency and in-plane wave vector. In each block
the shares add up to 1 over the outgoing phonons (energy is conserved) and over the incoming ones (a gas in equilibrium stays
in equilibrium).

What the model leaves out: interference between different rows, because a phonon arrives at each row as a particle, and
scattering by anharmonic forces at the pores. Between the rows phonons fly at the group velocity of their mode and scatter
after its lifetime. The energy then leaves the same place in a random mode i, with a probability in proportion to C_i/tau_i,
as in endless_paths.py. None of this is in the papers of the ray tracing model (P2: Hosseini et al., Materials Today Physics
27, 100719 (2022)); full-band Monte Carlo with a Green's function for grain boundaries is in arXiv:2108.02339.

Axes as in phonon_ensemble.py: x across the rows, y along the pores, z along the row. In the Interface these are z, y and x.

Units: lengths in nm, times in ps, velocities in nm/ps (= km/s), angular frequencies in rad/ps, temperatures in K, heat
capacities in J/(m^3 K) and conductivities in W/(m K).
"""

from dataclasses import dataclass, fields

import numpy as np

from .endless_paths import flux_correlation
from .palisade import meet_row
from .phonon_ensemble import _legendre
from .temperature_field import FlightAverages, carried, conductivity, solve

HBAR, BOLTZMANN = 1.054571817e-34, 1.380649e-23  # [J s], [J/K]
FIELDS = 6  # Odd Legendre polynomials that describe the temperature between two rows


@dataclass
class RowTable:

    """
    The phonons of a crystal on a grid of frequencies and in-plane wave vectors, and how a row of pores scatters them

    Only wave vectors with positive y and z components are stored. A row with mirror planes normal to y and z treats the
    others alike, so a phonon in flight carries a sign for each of the two directions.

    omega: angular frequency of each mode [rad/ps], shape (n,)
    velocity: group velocity along x, y, z [nm/ps], shape (n, 3)
    density: number of modes per volume that each entry stands for [1/nm^3], shape (n,). It includes all signs
    first: index of the first mode of the block that each mode is in, shape (n,)
    size: number of modes in this block, shape (n,)
    shares: probabilities, one block after the other, each of shape (size, size) with a row for every incoming mode. Mode i
        stands for "arrives in mode i" and "leaves in mode i": the side of the row follows from the sign of v_x
    pitch: distance between the pores of the row [nm]
    """

    omega: np.ndarray
    velocity: np.ndarray
    density: np.ndarray
    first: np.ndarray
    size: np.ndarray
    shares: np.ndarray
    pitch: float

    def __post_init__(self):
        # The cumulative probabilities of the mode i, plus i: one ascending list for all modes
        starts = np.concatenate([[0], np.cumsum(self.size)])
        total = np.cumsum(self.shares, dtype=float)
        before = np.concatenate([[0.0], total])[starts]
        rows = np.repeat(np.arange(len(self.size)), self.size)
        self._cumulative = rows + (total - before[rows])/np.diff(before)[rows]
        self._starts = starts

    def scatter(self, mode: np.ndarray, rng) -> np.ndarray:

        """
        Modes in which phonons leave the row that they met in "mode", both of shape (num,)
        """

        place = np.searchsorted(self._cumulative, mode + rng.random(len(mode)), side="right") - self._starts[mode]
        return self.first[mode] + np.minimum(place, self.size[mode] - 1)

    def transmission(self) -> np.ndarray:

        """
        Share of the energy of each mode that gets to the other side of the row [unit-less], shape (n,)
        """

        rows = np.repeat(np.arange(len(self.size)), self.size)
        leaving = self.first[rows] + np.arange(len(rows)) - self._starts[rows]
        passes = self.velocity[rows, 0]*self.velocity[leaving, 0] > 0
        return np.bincount(rows, self.shares*passes, minlength=len(self.size))

    def heat_capacity(self, temperature: float, classical: bool = False) -> np.ndarray:

        """
        Contribution of each mode to the heat capacity [J/(m^3 K)], shape (n,). "classical" gives k_B to every mode
        """

        x = HBAR*self.omega*1e12/(2*BOLTZMANN*temperature)
        return self.density*1e27*BOLTZMANN*(1 if classical else (x/np.sinh(x))**2)

    def save(self, path) -> None:
        """Write the table to a npz file"""
        np.savez_compressed(path, **{field.name: getattr(self, field.name) for field in fields(self)})

    @classmethod
    def load(cls, path) -> "RowTable":
        """Read what "save" has written"""
        with np.load(path) as data:
            return cls(**{name: data[name] if data[name].ndim else float(data[name]) for name in data.files})

    @classmethod
    def join(cls, tables) -> "RowTable":
        """One table from several with different frequencies or wave vectors, whose densities add up"""
        counts = np.cumsum([0] + [len(table.omega) for table in tables])
        parts = {name: np.concatenate([getattr(table, name) for table in tables])
                 for name in ("omega", "velocity", "density", "size", "shares")}
        first = np.concatenate([table.first + count for table, count in zip(tables, counts)])
        return cls(first=first, pitch=tables[0].pitch, **parts)


def balance(shares: np.ndarray, rounds: int = 50) -> np.ndarray:

    """
    Scale rows and columns of a square matrix in turn until both add up to 1. The shares of the Green's function miss 1 by
    about 1e-3 because its frequency has a small imaginary part, and path tracing would add up the difference
    """

    for _ in range(rounds):
        shares = shares/shares.sum(axis=0)
        shares = shares/shares.sum(axis=1, keepdims=True)
    return shares


def row_table(interface, omega: np.ndarray, mesh: tuple, part: slice = slice(None), tolerance: float = 0.05) -> RowTable | None:

    """
    Compute the table of a row of pores with the Green's function

    :arg
        interface: interfacephonons.interface_conductance.Interface
            The row, with the same crystal below and above. The pores are along its y axis and their distance is its period
            along x. It has mirror planes normal to both
        omega: np.ndarray
            Evenly spaced angular frequencies, the middles of the intervals that they stand for [rad/ps]
        mesh: tuple
            Number of wave vectors along the row (z) and along the pores (y), in the positive quarter of the zone
        part: slice
            Compute only these of the mesh[0]*mesh[1]*len(omega) points, to share the work. See RowTable.join
        tolerance: float
            Largest error of the energy balance of a phonon that is accepted [unit-less]
    :returns
        table: RowTable
            None if there are no phonons at these points
    """

    edges = np.diag(interface.supercell)
    points = [(k_row, k_pore, w) for w in omega for k_row in (np.arange(mesh[0]) + 0.5)*np.pi/edges[0]/mesh[0]
              for k_pore in (np.arange(mesh[1]) + 0.5)*np.pi/edges[1]/mesh[1]]
    per_area = 100/interface.area/(mesh[0]*mesh[1])  # Wave vectors per area of the row [1/nm^2]
    step = omega[1] - omega[0]
    data, count = [], 0
    for k_row, k_pore, w in points[part]:
        result = interface.scattering(np.array([k_row, k_pore]), w*1e12)
        if not len(result.side_in):
            continue
        arriving = np.argsort(result.side_in, kind="stable")  # Up on side 0, then down on side 1
        leaving = np.argsort(-result.side_out, kind="stable")  # The same modes: up on side 1, then down on side 0
        if not np.allclose(result.wave_vector_in[arriving], result.wave_vector_out[leaving], atol=1e-5):
            raise ValueError("the crystals below and above the row differ")
        shares = result.probability[np.ix_(leaving, arriving)].T
        error = max(np.abs(shares.sum(axis=axis) - 1).max() for axis in (0, 1))
        if error > tolerance:
            raise ValueError(f"energy balance off by {error:.2g} at {w/2/np.pi:.3f} THz: "
                             "use another frequency or a smaller loss")
        velocity = result.velocity_in[arriving][:, ::-1]/10
        number = len(velocity)
        data.append((np.full(number, w), velocity, per_area*step/(2*np.pi*np.abs(velocity[:, 0])),
                     np.full(number, count), np.full(number, number), balance(shares).ravel()))
        count += number
    if not data:
        return None
    return RowTable(*(np.concatenate(values) for values in zip(*data)), pitch=edges[0]/10)


class WaveRow:

    """
    Rows that scatter as the table says
    """

    def __init__(self, table: RowTable):
        self.table = table

    def meet(self, mode, sign, rng):
        """New modes and signs of phonons that meet a row, of the same shapes (num,) and (num, 3)"""
        return self.table.scatter(mode, rng), sign


class RayRow:

    """
    Rows of cylinders with rough surfaces for the same phonons: the ray model, to compare with

    A phonon flies along its group velocity and strikes a cylinder as in palisade.meet_row. It leaves in a random mode of the
    same frequency, with a probability in proportion to the energy that this mode carries away from the surface, v.n for the
    normal n. In a crystal that is the cosine law: it keeps a gas in equilibrium.

    :arg
        table: RowTable
            Only its modes are used
        alpha: float
            Diameter of the cylinders over their distance [unit-less]
    """

    def __init__(self, table: RowTable, alpha: float):
        self.table, self.alpha = table, alpha
        order = np.argsort(table.omega, kind="stable")
        _, self.level, count = np.unique(table.omega, return_inverse=True, return_counts=True)
        self.order, self.end = order, np.cumsum(count)
        self.direction = _unit(table.velocity)
        speed = np.linalg.norm(table.velocity, axis=1)
        self.cumulative = np.concatenate([[0.0], np.cumsum((table.density*speed)[order])])

    def emit(self, level, normal, rng):
        """Modes and signs for a surface with the given normals, in the frequency intervals "level" """
        mode, sign = np.zeros(len(level), dtype=int), np.ones((len(level), 3))
        open_ = np.arange(len(level))
        bottom, top = self.cumulative[np.append(0, self.end[:-1])], self.cumulative[self.end]
        while open_.size:
            at = level[open_]
            pick = np.searchsorted(self.cumulative, bottom[at] + rng.random(len(at))*(top - bottom)[at], side="right") - 1
            new = self.order[np.minimum(pick, len(self.order) - 1)]
            signs = random_signs(len(at), rng)
            good = rng.random(len(at)) < np.sum(self.direction[new]*signs*normal[open_], axis=1)
            mode[open_[good]], sign[open_[good]] = new[good], signs[good]
            open_ = open_[~good]
        return mode, sign

    def meet(self, mode, sign, rng):
        """See WaveRow"""
        mode, sign = mode.copy(), sign.copy()

        def reflect(before, normal):
            index = before[:, 3].astype(int)
            mode[index], sign[index] = self.emit(self.level[mode[index]], normal, rng)
            return np.column_stack([self.direction[mode[index]]*sign[index], index])

        meet_row(np.column_stack([self.direction[mode]*sign, np.arange(len(mode))]), self.alpha, reflect, rng)
        return mode, sign


def _unit(vectors):
    return vectors/np.linalg.norm(vectors, axis=1, keepdims=True)


def random_signs(num: int, rng) -> np.ndarray:

    """
    Signs of the velocity along x, y, z of "num" phonons, shape (num, 3). The table has both signs along x
    """

    return np.column_stack([np.ones(num), rng.choice([-1.0, 1.0], (num, 2))])


def _choose(cumulative, num, rng):
    return np.searchsorted(cumulative, rng.uniform(0, cumulative[-1], num), side="right")


@dataclass
class RowConductivity:

    """
    Conductivity across rows of pores, per volume of solid

    kappa, kappa_se: with its standard error [W/(m K)]
    bulk: of the crystal without pores, from the same modes [W/(m K)]
    omega: middles of frequency ranges [rad/ps], shape (m,)
    kappa_omega, bulk_omega: part of kappa and bulk that the modes in each range carry [W/(m K)], shape (m,)
    """

    kappa: float
    kappa_se: float
    bulk: float
    omega: np.ndarray
    kappa_omega: np.ndarray
    bulk_omega: np.ndarray


def _flights(row, mode, lifetime, spacing, rng):

    """
    Follow phonons from one scattering event inside the crystal to the next

    :returns
        displacement, free: np.ndarray
            Along x, with and without the rows [nm], shape (num,)
        birth, death: np.ndarray
            Places between two rows, from 0 to 1 [unit-less], shape (num,)
    """

    velocity = row.table.velocity
    num = len(mode)
    sign, left = random_signs(num, rng), rng.exponential(1.0, num)  # Time to the next event, over the lifetime
    x = rng.uniform(0, spacing, num)
    birth, free = x/spacing, velocity[mode, 0]*left*lifetime[mode]
    mode, displacement, alive = mode.copy(), np.zeros(num), np.arange(num)
    while alive.size:
        now = mode[alive]
        v, tau = velocity[now, 0], lifetime[now]
        flight = np.where(v > 0, spacing - x[alive], x[alive])/np.abs(v)/tau
        hit = flight < left[alive]
        duration = np.minimum(flight, left[alive])
        displacement[alive] += v*tau*duration
        x[alive] = np.clip(x[alive] + v*tau*duration, 0, spacing)
        left[alive] -= duration
        alive = alive[hit]
        mode[alive], sign[alive] = row.meet(mode[alive], sign[alive], rng)
        x[alive] = np.where(velocity[mode[alive], 0] > 0, 0, spacing)
    return displacement, free, birth, x/spacing


def row_conductivity(row, lifetime: np.ndarray, spacing: float, temperature: float = 300.0, num_phonons: int = 40000,
                     ranges: int = 20, classical: bool = False, rng=None) -> RowConductivity:

    """
    Thermal conductivity across rows of pores, from single flights and the temperature field between the rows

    See temperature_field.py for the method. The energy is conserved. Half of the phonons are spread evenly over the frequency
    ranges, the other half in proportion to the bulk conductivity of each.

    :arg
        row: WaveRow or RayRow
        lifetime: np.ndarray
            Mean lifetime of each mode of the table [ps], shape (n,)
        spacing: float
            Distance between the rows [nm]. The rows have no thickness. It should be larger than the pores
        temperature: float
            For the heat capacities [K]
        num_phonons: int
            In all ranges together
        ranges: int
            Number of frequency ranges
        classical: bool
            Give all modes the heat capacity k_B, as in molecular dynamics
        rng: None, int or np.random.Generator
            Generator or its seed
    :returns
        result: RowConductivity
    """

    if not spacing > 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    rng = np.random.default_rng(rng)
    table = row.table
    capacity = table.heat_capacity(temperature, classical)
    lifetime = np.broadcast_to(np.asarray(lifetime, dtype=float), capacity.shape)
    rate = capacity/lifetime  # Energy that is emitted into each mode
    in_bulk = capacity*lifetime*table.velocity[:, 0]**2*1e-6  # [W/(m K)]: nm^2/ps = 1e-6 m^2/s
    edges = np.linspace(0, table.omega.max()*(1 + 1e-9), ranges + 1)
    group = np.searchsorted(edges, table.omega, side="right") - 1
    shape, orders = (FIELDS, 0), range(1, 2*FIELDS, 2)
    used, moments = [], []
    for n in range(ranges):
        members = np.flatnonzero(group == n)
        if not members.size:
            continue
        bulk = in_bulk[members].sum()
        num = max(10*FIELDS, int(num_phonons*(1/ranges + bulk/in_bulk.sum())/2))
        chosen = members[_choose(np.cumsum(rate[members]), num, rng)]
        displacement, free, birth, death = _flights(row, chosen, lifetime, spacing, rng)
        averages = FlightAverages(num, *shape)
        averages.add(np.arange(num), displacement/spacing, free/spacing, _legendre(birth, orders), _legendre(death, orders))
        moments.append(averages.moments(bulk/rate[members].sum()*1e6/spacing**2)*bulk)
        used.append((n, bulk))
    used, bulk = np.array([n for n, _ in used]), np.array([value for _, value in used])
    total = np.sum(moments, axis=0)
    kappa, kappa_se = conductivity(total, shape)
    _, field, density = solve(total.mean(axis=0), shape)
    parts = np.sum(carried(np.mean(moments, axis=1), shape, field, density), axis=0)
    middle = (edges[1:] + edges[:-1])/2
    return RowConductivity(kappa, kappa_se, float(bulk.sum()), middle[used], parts, bulk)


def row_acf(row, lifetime: np.ndarray, spacing: float, time: np.ndarray, temperature: float = 300.0,
            num_phonons: int = 20000, classical: bool = False, rng=None, chunk: int = 2000):

    """
    Heat current auto-correlation between rows of pores, from paths without end

    :arg
        row, lifetime, spacing, temperature, classical, rng: see row_conductivity
        time: np.ndarray
            Correlation times, evenly spaced from 0 [ps], shape (m,). The flux is averaged over one step
        num_phonons, chunk: int
            Number of paths, and of those held in memory together
    :returns
        acf, acf_se: np.ndarray
            Along x, y, z, and its standard error [W/(m K ps)], shape (m, 3). The integral over all times is the conductivity
    """

    rng = np.random.default_rng(rng)
    velocity = row.table.velocity
    capacity = row.table.heat_capacity(temperature, classical)
    lifetime = np.broadcast_to(np.asarray(lifetime, dtype=float), capacity.shape)
    at_start, inside = np.cumsum(capacity), np.cumsum(capacity/lifetime)

    def trace(recorder, num):
        mode, sign = _choose(at_start, num, rng), random_signs(num, rng)
        left, x = rng.exponential(1.0, num), rng.uniform(0, spacing, num)
        while not recorder.done:
            v, tau = velocity[mode]*sign, lifetime[mode]
            flight = np.where(v[:, 0] > 0, spacing - x, x)/np.abs(v[:, 0])
            hit = flight < left*tau
            duration = np.minimum(flight, left*tau)
            recorder.record(duration, v, v, hit)
            left = left - duration/tau
            x = np.clip(x + v[:, 0]*duration, 0, spacing)
            mode[hit], sign[hit] = row.meet(mode[hit], sign[hit], rng)
            x[hit] = np.where(velocity[mode[hit], 0] > 0, 0, spacing)
            ended = np.flatnonzero(~hit)
            mode[ended], sign[ended] = _choose(inside, len(ended), rng), random_signs(len(ended), rng)
            left[ended] = rng.exponential(1.0, len(ended))

    acf, acf_se = flux_correlation(trace, time, num_phonons, chunk)
    unit = capacity.sum()*1e-6
    return acf*unit, acf_se*unit
