"""
Superlattices with every phonon of the real crystals, and the S matrix of the interface between them

    table = wave_table(interface, omega, mesh=20)                      # an Interface of interfacephonons.interface_conductance
    contact = WaveCrossing(table, silicon, germanium, temperature=300)   # spectra from phono3py, for the lifetimes
    run = composite_transport(Layers(10e-9, 10e-9), contact)
    contact = Crossing.from_table(silicon, germanium, table.angles())    # the same transmission for any geometry

interface_crossing.py gives every mode the same speed in all directions and looks the transmission up by frequency, band and
angle. Here a phonon is a wave of the crystal, with its wave vector and group velocity, on a grid of frequencies and in-plane
wave vectors. Where it meets the interface, its next mode is drawn from the squared S matrix (Interface.scattering), with
all changes of band and direction. This is what pore_row.py does for a row of pores, with a different crystal on either side.
It works for flat layers, one crystal direction at a time.

A superlattice has the interface both ways round. The second one is taken as the mirror image of the first. So a phonon always
meets the same table, and a sign tells whether it travels along +x or -x. This needs crystals in which the wave (k, -k_z) is
the mirror image of (k, k_z), as in diamond along [001] and [110], not along [111]. In the plane a wave stands for the one
with the opposite k too, with the same S matrix. This needs a twofold axis normal to the interface.

Phonons are particles here too: waves from different interfaces do not interfere.

Axes: the interface is normal to x in the ray tracing and to z in interfacephonons.interface_conductance, whose x and y are y and z here.

Units: SI. Frequencies in THz are not angular. The table itself has nm and ps, as pore_row.py.
"""

from dataclasses import dataclass, fields

import numpy as np

from .interface_conductance import BOLTZMANN, HBAR
from .interface_crossing import _beyond
from .phonon_spectrum import PhononSpectrum, _live
from .pore_row import balance
from .transmission_angle import _primitive, _same_wave, wave_vector_range

TURN = 2e12*np.pi  # Angular frequency of 1 THz [rad/s]
TRIES = 5  # Wave vectors that are tried in a cell of the mesh, if one is too close to the end of a band


@dataclass
class WaveTable:

    """
    Phonons of two crystals on a grid of frequencies and in-plane wave vectors, and their squared S matrix. Arrays of shape
    (n,) unless noted

    side: 0 for the lower crystal, 1 for the upper one
    frequency: [THz]
    velocity: group velocity along x (across the interface), y and z [nm/ps], shape (n, 3). The first one is positive and
        stands for both signs
    density: number of modes per volume that the entry stands for, with both signs [1/nm^3]
    band: number of bands of the crystal below it at the same wave vector
    wave_number: length of the shortest equivalent wave vector [1/nm]
    refracted: share of the energy that passes and keeps the wave vector in the plane, see IncidentWaves
    first, size: the first entry of the block (one frequency, one in-plane wave vector of the supercell), and its length
    shares: probabilities, block after block, each of shape (size, size) with a row for each phonon that arrives. A phonon
        that leaves is listed as the one that arrives with the same velocity but for the sign along x
    """

    side: np.ndarray
    frequency: np.ndarray
    velocity: np.ndarray
    density: np.ndarray
    band: np.ndarray
    wave_number: np.ndarray
    refracted: np.ndarray
    first: np.ndarray
    size: np.ndarray
    shares: np.ndarray

    def __post_init__(self):
        starts = np.concatenate([[0], np.cumsum(self.size)])
        total = np.cumsum(self.shares, dtype=float)
        before = np.concatenate([[0.0], total])[starts]
        self._rows = np.repeat(np.arange(len(self.size)), self.size)
        self._cumulative = self._rows + (total - before[self._rows])/np.diff(before)[self._rows]
        self._starts = starts

    def scatter(self, mode: np.ndarray, rng) -> np.ndarray:
        """Modes in which phonons leave the interface that they met in "mode", both of shape (num,)"""
        place = np.searchsorted(self._cumulative, mode + rng.random(len(mode)), side="right") - self._starts[mode]
        return self.first[mode] + np.minimum(place, self.size[mode] - 1)

    @property
    def transmission(self) -> np.ndarray:
        """Share of the energy of each phonon that passes [unit-less], shape (n,)"""
        leaving = self.first[self._rows] + np.arange(len(self._rows)) - self._starts[self._rows]
        passes = self.side[self._rows] != self.side[leaving]
        return np.bincount(self._rows, self.shares*passes, minlength=len(self.size))

    def heat_capacity(self, temperature: float, classical: bool = False) -> np.ndarray:
        """Contribution of each entry to the heat capacity of its crystal [J/(m^3 K)]. "classical" gives k_B to every mode"""
        x = HBAR*TURN*self.frequency/(2*BOLTZMANN*temperature)
        return self.density*1e27*BOLTZMANN*(1 if classical else (x/np.sinh(x))**2)

    def angles(self, copies: int = 4, width: float = 0.5, step: float = 10.0) -> np.ndarray:

        """
        Rows for Crossing.from_table: side, group, frequency [THz], angle [degrees], modes, transmission, refracted

        Phonons with the same frequency, angle and band can have quite different transmissions, by their wave vector. Those
        that pass one interface easily also pass the next one, so the mean is not enough for a superlattice. Each cell of the
        table is therefore split into "copies" parts with as many phonons each, from the lowest transmission to the highest.

        :arg
            copies: int
                Number of rows for each cell
            width, step: float
                Size of the cells in frequency [THz] and angle [degrees]
        """

        value, kept, flux = self.transmission, self.refracted, self.density*self.velocity[:, 0]
        angle = np.degrees(np.arctan2(np.hypot(self.velocity[:, 1], self.velocity[:, 2]), self.velocity[:, 0]))
        column = np.minimum((angle/step).astype(int), int(round(90/step)) - 1)
        keys = np.column_stack([self.side, np.digitize(self.band, [2, 3]), (self.frequency/width).astype(int), column])
        cells, owner = np.unique(keys, axis=0, return_inverse=True)
        order = np.lexsort((value, owner))
        limits = np.linspace(0, 1, copies + 1)
        rows = []
        for cell, members in zip(cells, np.split(order, np.cumsum(np.bincount(owner))[:-1])):
            weight = flux[members]
            place = np.concatenate([[0], np.cumsum(weight)])/weight.sum()
            parts = [copies*np.diff(np.interp(limits, place, np.concatenate([[0], np.cumsum(weight*of[members])])/weight.sum()))
                     for of in (value, kept)]
            rows += [(cell[0], cell[1], width*(cell[2] + 0.5), step*(cell[3] + 0.5), weight.sum()/copies, one, two)
                     for one, two in zip(*np.clip(parts, 0, 1))]
        return np.array(rows)

    def save(self, path) -> None:
        """Write the table to a npz file"""
        np.savez_compressed(path, **{field.name: getattr(self, field.name) for field in fields(self)})

    @classmethod
    def load(cls, path) -> "WaveTable":
        """Read what "save" has written"""
        with np.load(path) as data:
            return cls(**{name: data[name] for name in data.files})

    @classmethod
    def join(cls, tables) -> "WaveTable":
        """One table from several with different frequencies"""
        counts = np.cumsum([0] + [len(table.side) for table in tables])
        parts = {field.name: np.concatenate([getattr(table, field.name) for table in tables]) for field in fields(cls)}
        parts["first"] = np.concatenate([table.first + count for table, count in zip(tables, counts)])
        return cls(**parts)


def _mirrored(crystal, wave_in, wave_out, velocity_in, velocity_out):
    """For each outgoing wave the incoming one with the opposite k_z, as indices, for one side"""
    phase = np.exp(1j*crystal.thickness*wave_in[:, 2]) - np.exp(-1j*crystal.thickness*wave_out[:, 2])[:, None]
    away = np.abs(phase) + np.linalg.norm((wave_in - wave_out[:, None])[..., :2], axis=-1)
    speed = np.linalg.norm(velocity_in*[1, 1, -1] - velocity_out[:, None], axis=-1)
    result = np.full(len(wave_out), -1)
    for number in range(len(wave_out)):  # Bands that touch have the same wave vector: any order will do
        for other in np.argsort(away[number] + 1e-3*speed[number]):
            if other not in result:
                result[number] = other
                break
        if away[number, other] > 1e-3 or speed[number, other] > 0.05*np.linalg.norm(velocity_out[number]) + 0.01:
            raise ValueError("the crystal has no mirror plane at the interface")
    return result


def wave_table(interface, omega: np.ndarray, mesh: int, rng=None, tolerance: float = 0.05) -> WaveTable | None:

    """
    Compute the table of an interface with the Green's function

    :arg
        interface: interfacephonons.interface_conductance.Interface
            The interface, with the first crystal of the superlattice below
        omega: np.ndarray
            Evenly spaced angular frequencies, the middles of the intervals that they stand for [rad/s]
        mesh: int
            Number of wave vectors along each reciprocal vector. At low frequencies they cover only the part of the zone that
            has phonons. Each is at a random place in its cell of the mesh
        rng: None, int or np.random.Generator
            Generator or its seed
        tolerance: float
            Largest error of the energy balance of a phonon that is accepted [unit-less]. It is large where a band ends, and
            another wave vector in the same cell is taken then
    :returns
        table: WaveTable
            None if there are no phonons. Compute a part of the frequencies in each process and join them
    """

    rng, omega = np.random.default_rng(rng), np.asarray(omega, dtype=float)
    if len(omega) < 2:
        raise ValueError("at least two frequencies are needed, for the distance between them")
    corner = np.stack(np.meshgrid(range(mesh), range(mesh), indexing="ij"), -1).reshape(-1, 2)
    reciprocal = 2*np.pi*np.linalg.inv(interface.supercell).T
    cells = [2*np.pi*np.linalg.inv(_primitive(crystal)).T for crystal in interface.crystals]
    around = np.stack(np.meshgrid(*[[0, -1, 1]]*3, indexing="ij"), -1).reshape(-1, 3)
    step = (omega[1] - omega[0])*1e-12/(2*np.pi)  # [THz]
    parts, count = [], 0
    for w, share in zip(omega, wave_vector_range(interface, omega)):
        per_area = 100/interface.area*(share/mesh)**2  # Wave vectors per area of the interface [1/nm^2]
        for place in corner:
            for _ in range(TRIES):
                point = share*((place + rng.random(2))/mesh - 0.5) @ reciprocal
                result = interface.scattering(point, w)
                number = len(result.side_in)
                sums = [result.probability.sum(axis=axis) for axis in (0, 1)] if number else [np.ones(1)]
                error = max(np.abs(values - 1).max() for values in sums)
                if error <= tolerance:
                    break
            else:
                raise ValueError(f"energy balance off by {error:.2g} at {w/TURN:.3f} THz: use another frequency")
            if not number:
                continue
            partner = np.empty(number, dtype=int)
            for side, crystal in enumerate(interface.crystals):
                one, two = np.flatnonzero(result.side_in == side), np.flatnonzero(result.side_out == side)
                partner[two] = one[_mirrored(crystal, result.wave_vector_in[one], result.wave_vector_out[two],
                                             result.velocity_in[one], result.velocity_out[two])]
            shares = np.empty((number, number))
            shares[:, partner] = result.probability.T
            shares = balance(shares)
            same = _same_wave(interface.crystals, result.wave_vector_in, result.wave_vector_in)
            across = result.side_in[:, None] != result.side_in
            band, length = np.empty(number, dtype=int), np.empty(number)
            for n, (side, k) in enumerate(zip(result.side_in, result.wave_vector_in)):
                below = np.linalg.eigvalsh(interface.crystals[side].matrix(k))
                band[n] = np.sum(below < w**2*(1 - 1e-4))
                images = k - (np.round(k @ np.linalg.inv(cells[side])) + around) @ cells[side]
                length[n] = 10*np.linalg.norm(images, axis=1).min()
            velocity = np.abs(result.velocity_in[:, [2]])/10
            velocity = np.column_stack([velocity, result.velocity_in[:, :2]/10])
            parts.append((result.side_in, np.full(number, w/TURN), velocity, 2*per_area*step/velocity[:, 0], band, length,
                          np.sum(shares*(across & same), axis=1), np.full(number, count), np.full(number, number),
                          shares.ravel()))
            count += number
    return WaveTable(*(np.concatenate(values) for values in zip(*parts))) if parts else None


def lifetimes(spectrum: PhononSpectrum, frequency: np.ndarray, width: float = 0.5) -> np.ndarray:

    """
    Mean lifetime [s] of a spectrum at other frequencies [THz], weighted by C v^2 in intervals of "width". Below the first
    interval it goes as 1/frequency^2
    """

    weight = spectrum.heat_capacity*spectrum.speed**2*_live(spectrum)
    row = (spectrum.frequency/width).astype(int)
    total = np.bincount(row, weight)
    found = np.flatnonzero(total)
    middle = width*(found + 0.5)
    value = np.bincount(row, weight*spectrum.lifetime)[found]/total[found]
    frequency = np.asarray(frequency, dtype=float)
    return np.exp(np.interp(np.log(frequency), np.log(middle), np.log(value)))*np.minimum(1, frequency/middle[0])**-2


class WaveCrossing:

    """
    Interface for composite_ray_tracing.py with the phonons of a WaveTable, in place of a Crossing. Only for Layers

    :arg
        table: WaveTable
            The first layer is its lower crystal
        first, second: PhononSpectrum
            Give the lifetimes of the two crystals at each frequency, see "lifetimes"
        temperature: float
            For the heat capacities [K]. It should be that of the spectra
        classical: bool
            Give all modes the heat capacity k_B
    """

    layers_only = True

    def __init__(self, table: WaveTable, first: PhononSpectrum, second: PhononSpectrum, temperature: float = 300.0,
                 classical: bool = False):
        if np.any(np.diff(table.first) < 0):
            raise ValueError("the blocks of the table are not in order")
        self.table, self.side = table, table.side
        capacity, speed = table.heat_capacity(temperature, classical), np.linalg.norm(table.velocity, axis=1)
        lifetime = np.where(table.side == 0, *(lifetimes(crystal, table.frequency) for crystal in (first, second)))
        self._unit = table.velocity/speed[:, None]
        self.capacity, self.speed, self.lifetime, self.frequency = capacity, 1e3*speed, lifetime, table.frequency
        self.flux = capacity*1e3*table.velocity[:, 0]/2  # Heat that arrives [W/(m^2 K)]

    def square(self, axis: int) -> np.ndarray:
        """Mean square of the direction of travel of each mode along an axis [unit-less], shape (n,)"""
        return self._unit[:, axis]**2

    def directions(self, mode: np.ndarray, rng) -> np.ndarray:
        """Unit vectors along the velocity, with a random sign along x and another one in the plane, shape (num, 3)"""
        result = self._unit[mode]
        result[:, 0] *= rng.choice([-1.0, 1.0], len(mode))
        result[:, 1:] *= rng.choice([-1.0, 1.0], len(mode))[:, None]
        return result

    def beyond(self, values: np.ndarray) -> np.ndarray:
        """See Crossing.beyond. The modes of one frequency are a group"""
        return _beyond(values, self.flux*self.table.transmission, np.unique(self.frequency, return_inverse=True)[1], self.side)

    @property
    def conductance(self) -> float:
        """See Crossing.conductance [W/(m^2 K)]"""
        return float(np.sum((self.flux*self.table.transmission)[self.side == 0]))

    @property
    def resistance(self) -> float:
        """See Crossing.resistance [m^2 K/W]"""
        return 1/self.conductance - (1/np.bincount(self.side, self.flux)).sum()/2

    def cross(self, mode: np.ndarray, direction: np.ndarray, normal: np.ndarray, rng):
        """See Crossing.cross. The normal is along x"""
        new = self.table.scatter(mode, rng)
        passed = self.side[new] != self.side[mode]
        result = self._unit[new]
        result[:, 0] *= np.where(passed, 1, -1)*normal[:, 0]
        turned = np.sum(direction[:, 1:]*self._unit[mode, 1:], axis=1) < 0  # A phonon with the opposite wave vector in the plane
        result[turned, 1:] *= -1
        return new, result, passed
