"""
Monte Carlo ray tracing of phonons between explicit cylindrical pores, aligned or staggered, in three dimensions

The mean-field models of ray_tracing.py and phonon_ensemble.py replace a row of pores by a reflection probability. Here
the pores are resolved: a phonon flies through a periodic lattice of cylinders and scatters from the point of the surface
that it hits. This is the model of P2 section 3.2.4 and P3 section 5, and a port of the notebook
MC_RayTracing_HCACF_Thermalization_Parallel.ipynb.

The pores are of one size on a regular lattice (PoreLattice). All functions here also take a PoreCell of pore_cell.py, with
pores of any size at any place, and with the two surfaces of a membrane.

Axes: the pores are along z, as in the notebook. In ray_tracing.py and phonon_ensemble.py they are along y. In both, heat
flows along x across the rows of pores, so the x components can be compared directly; y and z swap their roles.

Two defaults differ from P2 and P3: diffuse pores emit by the cosine law, and the energy of a phonon that scatters inside
the crystal is emitted again. For mean free paths much shorter than the pores this gives Fourier's law for heat that has to
flow around them. ray_tracing.PUBLISHED restores the model of the papers: simulate_pores(..., **PUBLISHED). There the
conductivity per volume of solid goes to that of the bulk instead.

The volume of the pores is not included: results are per volume of solid. Multiply them by 1 - PoreLattice.porosity, which
is S_V in P3 Eq. 11, for the conductivity of the porous material.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.

Units: any consistent set. With time in ps and length in nm, velocities are in nm/ps (= km/s).
"""

from dataclasses import dataclass

import numpy as np

from .endless_paths import GRAY, _control_variate, average, default_window
from .phonon_ensemble import _emit, _isotropic
from .phonon_spectrum import (
    PhononSpectrum,
    SuppressionTable,
    check_correlation,
    correlation_of_spectrum,
    field_table,
    knudsen_grid,
    spectrum_k_eta,
)
from .pore_cell import PoreCell
from .ray_tracing import check_emission
from .rough_surface import check_k_eta, reflect_rough
from .temperature_field import FlightAverages

LAYOUTS = ("aligned", "staggered")


@dataclass(frozen=True)
class PoreLattice:

    """
    Periodic array of cylindrical pores along z. Rows of pores run along x and are stacked along y

    spacing: distance d between neighbouring pores of one row, along x [length]
    pitch: distance between neighbouring rows, along y [length]
    radius: pore radius r [length]. The pore must fit into the cell: r < pitch/2, and a little less if spacing is small
    layout: "aligned": pores of all rows are at the same x, which makes dense columns that are "spacing" apart
        "staggered": every other row is shifted by spacing/2, which makes columns that are spacing/2 apart, with twice
        the distance between the pores of a column

    "pitch" is L in the notebook. It is half of the L in P3 Fig. 7(a): the arrow there spans two rows, so its L = 26 nm is
    a pitch of 13 nm. The suppression of about 0.86 at small Kn in P3 Fig. 7(b, c) confirms this, see "porosity".
    """

    spacing: float
    pitch: float
    radius: float
    layout: str = "aligned"

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, not {self.layout!r}")
        if not (self.spacing > 0 and self.pitch > 0 and self.radius >= 0):
            raise ValueError("spacing and pitch must be positive, and radius must not be negative")
        # Distance from the pore to the sides of the cell, which are parallel to (shift, pitch)
        side = self.spacing/2*self.pitch/np.hypot(self.shift, self.pitch)
        if self.radius >= min(self.pitch/2, side):
            raise ValueError(f"radius must be less than {min(self.pitch/2, side)}, not {self.radius}")

    @property
    def shift(self) -> float:
        """Shift along x from one row to the next [length]"""
        return self.spacing/2 if self.layout == "staggered" else 0.0

    @property
    def extent(self) -> float:
        """Largest distance between neighbouring pores, over which the temperature can vary [length]"""
        return max(self.spacing, self.pitch)

    @property
    def porosity(self) -> float:
        """Volume fraction phi of the pores [unit-less]"""
        return np.pi*self.radius**2/(self.spacing*self.pitch)

    @property
    def surface_to_volume(self) -> float:
        """Pore surface per volume of solid [1/length]. An isotropic gas hits it surface_to_volume/4 times per length"""
        return 2*np.pi*self.radius/(self.spacing*self.pitch*(1 - self.porosity))

    def over(self, length: float) -> "PoreLattice":
        """The same lattice with all lengths over "length" """
        return PoreLattice(self.spacing/length, self.pitch/length, self.radius/length, self.layout)


def check_options(specularity: float, thermalization: float, emission: str, k_eta=None) -> None:

    """
    Raise ValueError unless the probabilities are between 0 and 1, the emission law is known and the roughness fits to both
    """

    for name, value in (("specularity", specularity), ("thermalization", thermalization)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1, not {value}")
    check_emission(emission)
    check_k_eta(k_eta, specularity, emission)


@dataclass
class PoreTracingResult:

    """
    Averages over an ensemble of phonons, per volume of solid. "_se" is the standard error of the mean.

    The three components are x (across the columns of pores), y and z (along the pores).

    time: correlation time [time], shape (n,)
    acf, acf_se: auto-correlation of the flux, per mean lifetime [velocity^2], shape (n, 3). The bulk value at time 0 is
        v_g^2 / 3
    kappa_time: integral of acf from 0 to time, by the trapezoidal rule [velocity^2 * time], shape (n, 3)
    kappa, kappa_se: thermal conductivity over volumetric heat capacity [velocity^2 * time], shape (3,). It has no
        time-step error. The bulk value is v_g^2 tau_mean / 3
    kappa_cv, kappa_cv_se: the same as kappa, with less noise, see endless_paths._control_variate
        [velocity^2 * time], shape (3,)
    v_squared, v_squared_se: time average of the squared velocity over v_g^2 [unit-less], shape (3,). 1/3 each when the
        pores leave an isotropic phonon gas isotropic
    collisions, collisions_se: number of times that a phonon hits a pore in its lifetime [unit-less]
    window: only with re_emission, see simulate_pores [time]
    kappa_half, kappa_half_se: only with re_emission: kappa from half the window. It agrees with kappa within the errors if
        the window is long enough [velocity^2 * time], shape (3,)
    """

    time: np.ndarray
    acf: np.ndarray
    acf_se: np.ndarray
    kappa_time: np.ndarray
    kappa: np.ndarray
    kappa_se: np.ndarray
    kappa_cv: np.ndarray
    kappa_cv_se: np.ndarray
    v_squared: np.ndarray
    v_squared_se: np.ndarray
    collisions: float
    collisions_se: float
    window: float | None = None
    kappa_half: np.ndarray | None = None
    kappa_half_se: np.ndarray | None = None


@dataclass
class _Paths:

    """
    Trajectories of "num" phonons as a list of velocity steps, in units where v_g = tau_mean = 1

    A path is cut into segments where the phonon thermalizes. Each segment starts and ends with zero flux.

    segment: number of the segment that a step belongs to, shape (m,)
    phonon: number of the phonon, shape (m,)
    time: when the step happens, shape (m,)
    step: change of the velocity, shape (m, 3)
    free: displacement of the same phonons in the bulk, shape (num, 3)
    collisions: number of collisions with a pore, shape (num,)
    """

    segment: np.ndarray
    phonon: np.ndarray
    time: np.ndarray
    step: np.ndarray
    free: np.ndarray
    collisions: np.ndarray


def _birth_places(num: int, lattice: PoreLattice | PoreCell, rng) -> np.ndarray:

    """
    "num" positions, uniform over the solid part of the cell, in units of the lattice vectors (spacing, 0) and
    (shift, pitch), from -1/2 to 1/2 with the pore at the center [unit-less], shape (num, 2)
    """

    if isinstance(lattice, PoreCell):
        return lattice.birth_places(num, rng)
    places = np.empty((0, 2))
    while len(places) < num:
        new = rng.uniform(-0.5, 0.5, (num, 2))
        x, y = new[:, 0]*lattice.spacing + new[:, 1]*lattice.shift, new[:, 1]*lattice.pitch
        places = np.concatenate([places, new[np.hypot(x, y) > lattice.radius]])
    return places[:num]


def _positions(place, lattice: PoreLattice | PoreCell) -> np.ndarray:
    """x and y of the places of _birth_places [length], shape (n, 2)"""
    if isinstance(lattice, PoreCell):
        return lattice.positions(place)
    return np.column_stack([place[:, 0]*lattice.spacing + place[:, 1]*lattice.shift, place[:, 1]*lattice.pitch])


def _reflect(direction, normal, specularity: float, emission: str, rng, k_eta=None, lattice=None) -> np.ndarray:

    """
    Directions after a collision with a surface: specular with probability "specularity", else diffuse. With "k_eta", for all
    phonons or for each, by rough_surface.reflect_rough. The surfaces of a membrane can have a specularity of their own

    :arg
        direction, normal: np.ndarray
            Unit vectors along the velocity and along the outward normal of the pore [unit-less], shape (n, 3)
        lattice: PoreLattice or PoreCell
            Only for its surface_specularity
    """

    flat_specularity = getattr(lattice, "surface_specularity", None)
    if flat_specularity is not None:
        flat = normal[:, 2] != 0
        new = np.empty(direction.shape)
        new[flat] = _reflect(direction[flat], normal[flat], flat_specularity, emission, rng)
        each = k_eta if np.ndim(k_eta) == 0 else k_eta[~flat]
        new[~flat] = _reflect(direction[~flat], normal[~flat], specularity, emission, rng, each)
        return new
    if k_eta is not None:
        return reflect_rough(direction, normal, k_eta, rng)
    new = direction - 2*np.sum(direction*normal, axis=1, keepdims=True)*normal
    diffuse = rng.random(len(new)) >= specularity
    new[diffuse] = _emit(normal[diffuse], emission, rng)
    return new


def _next_event(place, direction, lattice: PoreLattice | PoreCell):

    """
    Flight of each phonon to the pore of its cell or to the side of the cell, in units where v_g = tau_mean = 1

    :arg
        place, direction: np.ndarray
            As in _trace, shapes (n, 2) and (n, 3)
    :returns
        flight: np.ndarray
            Duration [unit-less], shape (n,)
        is_hit: np.ndarray
            True where the flight ends at the pore, shape (n,)
        side: np.ndarray
            Lattice vector, 0 or 1, along which the phonon leaves the cell otherwise, shape (n,)
        speed: np.ndarray
            Velocity in units of the lattice vectors [unit-less], shape (n, 2)
    """

    if isinstance(lattice, PoreCell):
        return lattice.next_event(place, direction)
    speed_2 = direction[:, 1]/lattice.pitch
    speed = np.column_stack([(direction[:, 0] - lattice.shift*speed_2)/lattice.spacing, speed_2])
    with np.errstate(divide="ignore", invalid="ignore"):
        flights = np.maximum((0.5 - np.sign(speed)*place)/np.abs(speed), 0)
    flights[speed == 0] = np.inf
    side = np.argmin(flights, axis=1)
    flight = flights[np.arange(len(side)), side]

    # Flight time to the pore. A phonon that moves away from its axis, as after a collision, cannot hit it
    x = place[:, 0]*lattice.spacing + place[:, 1]*lattice.shift
    y = place[:, 1]*lattice.pitch
    a = direction[:, 0]**2 + direction[:, 1]**2
    b = x*direction[:, 0] + y*direction[:, 1]
    root = b**2 - a*(x**2 + y**2 - lattice.radius**2)
    hit = np.flatnonzero((b < 0) & (root > 0))
    flight[hit] = np.maximum((-b[hit] - np.sqrt(root[hit]))/a[hit], 0)
    is_hit = np.zeros(len(flight), dtype=bool)
    is_hit[hit] = True
    return flight, is_hit, side, speed


def _cross(place, speed, flight, side, lattice: PoreLattice | PoreCell) -> np.ndarray:

    """
    Places after the flights of _next_event to the side of the cell, seen from the next cell, shape of "place"
    """

    if isinstance(lattice, PoreCell):
        return lattice.cross(place, speed, flight, side)
    new, rows = place + speed*flight[:, None], np.arange(len(place))
    new[rows, side] = -0.5*np.sign(speed[rows, side])
    return new


def _touch(place, direction, flight, lattice: PoreLattice | PoreCell, side=None):

    """
    Places on the surface of the pore after the flights of _next_event, shape (n, 2), and the outward normals there,
    shape (n, 3), both [unit-less]. "side" is that of _next_event, only for a PoreCell
    """

    if isinstance(lattice, PoreCell):
        return lattice.touch(place, direction, flight, side)
    normal = np.zeros((len(place), 3))
    normal[:, 0] = place[:, 0]*lattice.spacing + place[:, 1]*lattice.shift
    normal[:, 1] = place[:, 1]*lattice.pitch
    normal[:, :2] += direction[:, :2]*flight[:, None]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    y = normal[:, 1]*lattice.radius/lattice.pitch
    return np.column_stack([(normal[:, 0]*lattice.radius - y*lattice.shift)/lattice.spacing, y]), normal


def _trace_endless(recorder, num: int, lattice: PoreLattice | PoreCell, specularity: float, thermalization: float, emission: str, rng,
                   gas=GRAY, k_eta=None):

    """
    Follow "num" phonons that are emitted again where they scatter inside the crystal, until the recorder is full

    Arguments as in _trace. "recorder" is an endless_paths.Recorder and "gas" an endless_paths.Gas. The gray gas has
    v_g = tau_mean = 1. "lattice" is in the unit of length of the gas. A pore that absorbs a phonon emits its energy again at
    the same place, by the law "emission" and in any mode of the gas. "k_eta" is one number, or one for each mode of the gas.
    """

    place, direction = _birth_places(num, lattice, rng), _isotropic(num, rng)
    free = direction.copy()  # Direction of the same phonons if there were no pores
    velocity, lifetime, mode = gas.draw("start", num, rng)
    left = rng.exponential(1.0, num)*lifetime  # Time to the next scattering event inside the crystal

    while not recorder.done:
        flight, is_hit, side, speed = _next_event(place, direction, lattice)  # In lengths, for unit velocities
        with np.errstate(divide="ignore"):
            inside = flight/velocity >= left
            duration = np.minimum(flight/velocity, left)
        recorder.record(duration, direction*velocity[:, None], free*velocity[:, None], is_hit & ~inside, place, mode)
        left = left - duration

        cross = np.flatnonzero(~is_hit & ~inside)
        hit = np.flatnonzero(is_hit & ~inside)
        inside = np.flatnonzero(inside)
        place[cross] = _cross(place[cross], speed[cross], flight[cross], side[cross], lattice)
        if hit.size:
            place[hit], normal = _touch(place[hit], direction[hit], flight[hit], lattice, side[hit])
            each = k_eta if np.ndim(k_eta) == 0 else k_eta[mode[hit]]
            direction[hit] = _reflect(direction[hit], normal, specularity, emission, rng, each, lattice)
            if thermalization:
                absorbed = rng.random(len(hit)) < thermalization
                again = hit[absorbed]
                direction[again] = _emit(normal[absorbed], emission, rng)
                velocity[again], lifetime[again], mode[again] = gas.draw("surface", len(again), rng)
                left[again] = rng.exponential(1.0, len(again))*lifetime[again]
        place[inside] += speed[inside]*(velocity[inside]*duration[inside])[:, None]
        direction[inside] = free[inside] = _isotropic(len(inside), rng)
        velocity[inside], lifetime[inside], mode[inside] = gas.draw("inside", len(inside), rng)
        left[inside] = rng.exponential(1.0, len(inside))*lifetime[inside]


def _trace(place, direction, life, lattice: PoreLattice | PoreCell, specularity: float, thermalization: float, emission: str,
           rng, k_eta: float | None = None) -> _Paths:

    """
    Follow phonons from birth to annihilation. "lattice" is in units of the mean free path v_g*tau_mean

    :arg
        place: np.ndarray
            Places of birth, see _birth_places [unit-less], shape (num, 2)
        direction: np.ndarray
            Unit vectors along the velocity [unit-less], shape (num, 3)
        life: np.ndarray
            Lifetimes over tau_mean [unit-less], shape (num,)
    """

    num = len(life)
    free = direction*life[:, None]
    collisions = np.zeros(num, dtype=int)
    records = []

    alive = np.arange(num)
    segment, num_segments = np.arange(num), num
    now = np.zeros(num)
    left = life.copy()
    place = place.copy()
    records.append((segment, alive, now, direction))

    # The arrays hold the living phonons only. Each turn of the loop takes them to the pore of the cell, to its side, or
    # to the end of their life
    while alive.size:
        flight, is_hit, side, speed = _next_event(place, direction, lattice)
        dead = flight >= left
        records.append((segment[dead], alive[dead], life[alive[dead]], -direction[dead]))

        # Across the side of the cell, into the next one
        cross = np.flatnonzero(~is_hit & ~dead)
        place[cross] = _cross(place[cross], speed[cross], flight[cross], side[cross], lattice)
        now = now + flight  # A new array, because the records keep the old one
        left = left - flight

        hit = np.flatnonzero(is_hit & ~dead)
        if hit.size:
            place[hit], normal = _touch(place[hit], direction[hit], flight[hit], lattice, side[hit])
            collisions[alive[hit]] += 1
            new = _reflect(direction[hit], normal, specularity, emission, rng, k_eta, lattice)

            cut = rng.random(len(hit)) < thermalization
            stay, cut_hit = hit[~cut], hit[cut]
            records.append((segment[stay], alive[stay], now[stay], new[~cut] - direction[stay]))
            records.append((segment[cut_hit], alive[cut_hit], now[cut_hit], -direction[cut_hit]))
            segment = segment.copy()
            segment[cut_hit] = num_segments + np.arange(len(cut_hit))
            num_segments += len(cut_hit)
            records.append((segment[cut_hit], alive[cut_hit], now[cut_hit], new[cut]))
            direction = direction.copy()
            direction[hit] = new

        if dead.any():
            keep = ~dead
            alive, segment, now, left = alive[keep], segment[keep], now[keep], left[keep]
            place, direction = place[keep], direction[keep]

    segment, phonon, time, step = (np.concatenate([record[i] for record in records]) for i in range(4))
    # Steps of one segment next to each other, in the order in which they happen
    order = np.argsort(segment, kind="stable")
    return _Paths(segment[order], phonon[order], time[order], step[order], free, collisions)


def _displacement(paths: _Paths):

    """
    Displacement of each segment, shape (k, 3), its phonon, shape (k,), and the time integral of the squared velocity of
    each phonon, shape (num, 3), in units where v_g = tau_mean = 1
    """

    first = np.flatnonzero(np.diff(paths.segment, prepend=-1))
    displacement = -np.add.reduceat(paths.step*paths.time[:, None], first, axis=0)

    # The velocity between two steps is the running sum, which returns to zero at the end of each segment
    velocity = np.cumsum(paths.step, axis=0)
    duration = np.diff(paths.time, append=paths.time[-1])
    duration[np.append(first[1:], len(paths.time)) - 1] = 0
    num = len(paths.free)
    v_squared = np.column_stack([np.bincount(paths.phonon, velocity[:, i]**2*duration, minlength=num)
                                 for i in range(3)])
    return displacement, paths.phonon[first], v_squared


def _correlate(paths: _Paths, lag: np.ndarray, block: np.ndarray, num_blocks: int) -> np.ndarray:

    """
    Sum of the auto-correlations of all segments, exact at the points "lag"

    The flux of a segment is a sum of steps s_a at the times t_a, so its auto-correlation is a broken line:

        A(lag) = - sum over the pairs with t_a > t_b of  s_a s_b max(t_a - t_b - lag, 0)

    A kink between two points of the grid is shared between them such that A does not change at the grid points.

    :arg
        lag: np.ndarray
            Correlation times over tau_mean, ascending from 0 [unit-less], shape (n,)
        block: np.ndarray
            Number of the block that each phonon belongs to, shape (num,)
    :returns
        acf: np.ndarray
            In units where v_g = tau_mean = 1 [unit-less], shape (num_blocks, n, 3)
    """

    size = len(lag)
    kinks = np.zeros((num_blocks*size, 3))  # Weight of the kinks at each grid point
    beyond = np.zeros((num_blocks, 2, 3))  # The kinks after the last one: sums of the weight, and of weight*time

    first = np.flatnonzero(np.diff(paths.segment, prepend=-1))
    length = np.diff(np.append(first, len(paths.segment)))
    for n in np.unique(length):  # Segments with the same number of steps together
        later, earlier = np.tril_indices(n, -1)
        starts = first[length == n]
        for part in np.array_split(starts, int(len(starts)*len(later)//1e6) + 1):
            index_1, index_2 = (part[:, None] + later).ravel(), (part[:, None] + earlier).ravel()
            delay = paths.time[index_1] - paths.time[index_2]
            weight = -paths.step[index_1]*paths.step[index_2]
            owner = block[paths.phonon[index_1]]

            inside = delay < lag[-1]
            lower = np.searchsorted(lag, delay[inside], side="right") - 1
            share = (delay[inside] - lag[lower])/(lag[lower + 1] - lag[lower])
            at = owner[inside]*size + lower
            for i in range(3):
                w = weight[inside, i]
                kinks[:, i] += np.bincount(at, w*(1 - share), minlength=len(kinks))
                kinks[:, i] += np.bincount(at + 1, w*share, minlength=len(kinks))
                w = weight[~inside, i]
                beyond[:, 0, i] += np.bincount(owner[~inside], w, minlength=num_blocks)
                beyond[:, 1, i] += np.bincount(owner[~inside], w*delay[~inside], minlength=num_blocks)

    kinks = kinks.reshape(num_blocks, size, 3)
    lag = lag[:, None]
    weight = np.cumsum(kinks[:, ::-1], axis=1)[:, ::-1] + beyond[:, None, 0]
    moment = np.cumsum((kinks*lag)[:, ::-1], axis=1)[:, ::-1] + beyond[:, None, 1]
    return moment - weight*lag


def _field_functions(x, y, lattice: PoreLattice | PoreCell, at_pore=None) -> np.ndarray:

    """
    Functions of the place for temperature_field.py [unit-less], shape (n, number of functions)

    They have the symmetry of the lattice: odd in x, even in y, periodic. In the solid they are linear between the points of
    a grid that is finer close to the pores, seen from the nearest pore of the nearest row. A pore that thermalizes phonons has a temperature of its own at each point of
    its surface: "at_pore" marks places there, and cosines of the angle describe it.
    """

    if isinstance(lattice, PoreCell):
        return lattice.field_functions(x, y, at_pore)
    half = lattice.pitch/2
    row = np.round(y/lattice.pitch)
    y, x = y - row*lattice.pitch, x - row*lattice.shift
    x = x - lattice.spacing*np.round(x/lattice.spacing)  # From the axis of the nearest pore of the row

    finest = max(lattice.radius, 0.01*lattice.spacing)
    grid_x = finest*np.sinh(np.linspace(0, 1, 11)*np.arcsinh(lattice.spacing/2/finest))
    grid_y = np.linspace(0, half, 4)
    cells_x, cells_y = len(grid_x) - 1, len(grid_y) - 1
    i = np.clip(np.searchsorted(grid_x, np.abs(x), side="right") - 1, 0, cells_x - 1)
    j = np.clip(np.searchsorted(grid_y, np.abs(y), side="right") - 1, 0, cells_y - 1)
    part_x = (np.abs(x) - grid_x[i])/np.diff(grid_x)[i]
    part_y = (np.abs(y) - grid_y[j])/np.diff(grid_y)[j]

    values = np.zeros((len(x), (cells_x + 1)*(cells_y + 1)))
    for step_x, share_x in ((0, 1 - part_x), (1, part_x)):
        for step_y, share_y in ((0, 1 - part_y), (1, part_y)):
            values[np.arange(len(x)), (i + step_x)*(cells_y + 1) + j + step_y] = np.sign(x)*share_x*share_y
    values = values[:, cells_y + 1:-cells_y - 1]  # Odd and periodic functions are zero at both ends of the grid
    if at_pore is None:
        return values
    angle = np.arctan2(y, x)
    return np.column_stack([values*~at_pore[:, None], np.cos(angle[:, None]*[1, 3, 5, 7])*at_pore[:, None]])


def _field_moments(lattice: PoreLattice | PoreCell, num_phonons: int, specularity: float, thermalization: float, emission: str, rng,
                   chunk: int = 5000, k_eta: float | None = None):

    """
    Averages over the flights of a gray gas from which temperature_field.conductivity gets kappa_x/kappa_bulk, as from
    phonon_ensemble.field_moments, and their number of functions. "lattice" is in mean free paths, the other arguments are
    those of simulate_pores
    """

    averages = None
    for start in range(0, num_phonons, chunk):
        num = min(chunk, num_phonons - start)
        birth = _birth_places(num, lattice, rng)
        paths = _trace(birth, _isotropic(num, rng), rng.exponential(1.0, num), lattice, specularity, thermalization,
                       emission, rng, k_eta)
        flight, phonon, _ = _displacement(paths)
        order = np.argsort(phonon, kind="stable")  # The flights of one phonon next to each other, in the order of time
        flight, phonon = flight[order, :2], phonon[order]

        # Where each flight ends: the birth place plus all flights of the phonon so far
        first = np.diff(phonon, prepend=-1) > 0
        last = np.append(first[1:], True)
        end = np.cumsum(flight, axis=0)
        end -= (end - flight)[first][phonon]
        end += _positions(birth, lattice)[phonon]
        begin = end - flight
        at_pore = (None, None) if thermalization == 0 else (~first, ~last)  # Only these flights begin or end at a pore
        functions = [_field_functions(*places.T, lattice, there) for places, there in zip((begin, end), at_pore)]
        if averages is None:
            averages = FlightAverages(num_phonons, functions[0].shape[1])
        # Lengths over the spacing, the same unit for all Knudsen numbers, because modes share the field
        averages.add(phonon, flight[:, 0]/lattice.spacing, paths.free[:, 0]/lattice.spacing, *functions,
                     jumps=~(first & last) if thermalization else None)
    bulk = 1/(3*lattice.spacing**2)
    return averages.moments(bulk), averages.jump_moments(bulk), averages.shape


def simulate_pores(lattice: PoreLattice | PoreCell, v_g: float, tau_mean: float, num_phonons: int = 20000,
                   specularity: float = 0.0, thermalization: float = 0.0, emission: str = "cosine", rng=None,
                   time=None, chunk: int = 5000, re_emission: bool = True,
                   window: float | None = None, second_collision: bool = True,
                   k_eta: float | None = None) -> PoreTracingResult:

    """
    Heat current auto-correlation and thermal conductivity of a gray phonon gas between cylindrical pores

    Each phonon starts at a random place in the solid in a random direction and flies for an exponentially distributed time
    (P2 section 3.2.2, Eqs. 13 and 14), until it scatters inside the crystal. Its energy then leaves the same place in a
    random direction and the path goes on, see endless_paths.py. At a pore it is scattered back at the point of impact,
    specularly or diffusely (P2 section 3.2.4). The conductivity is half the growth rate of <displacement^2> at long times,
    the integral of the auto-correlation over all times. All averages are over time in the steady state.

    With re_emission=False the path ends at the first scattering event inside the crystal, as in P2 and P3, and the
    conductivity is <displacement^2> / (2 tau_mean). It is then too high across dense columns, unless Kn is large.

    Thermalization: the pore absorbs the phonon and emits its energy again at the same place, by the emission law and, in
    pore_spectrum_acf, in any mode. In a gray gas this is a diffuse collision. With re_emission=False the energy is lost
    instead, as in P2 section 3.2.4: the path goes on as if the phonon were scattered back, which obeys detailed balance,
    but the parts before and after the collision are correlated separately. The notebook does this too, for thermalization
    at every collision. Its "thermalization_probability" is different: it ends the path, so the phonons that the pore emits
    are missing.

    Paths are long for small Kn, their number of flights grows as 1/Kn^2. pore_suppression_table gets the same conductivity
    from single flights.

    :arg
        lattice: PoreLattice or PoreCell
            Arrangement of the pores [length]
        v_g: float
            Group velocity [length/time]
        tau_mean: float
            Mean lifetime [time]. The Knudsen number of P3 is v_g*tau_mean/lattice.spacing
        num_phonons: int
            Number of phonons, 20,000 in the notebook
        specularity: float
            Probability that a collision is specular and not diffuse [unit-less], 0 to 1
        thermalization: float
            Probability that a phonon thermalizes in a collision [unit-less], 0 to 1
        emission: str
            Law for the direction after a diffuse collision, "cosine" or "uniform", see
            ray_tracing.random_half_space_direction. Only "cosine" leaves an isotropic gas isotropic
        rng: None, int or np.random.Generator
            Generator or its seed. None takes a new seed from the operating system
        time: array_like
            Correlation times, ascending from 0 [time], shape (n,). The auto-correlation is exact at these points, however
            far apart they are; only its integral kappa_time needs a fine grid. Default: 0 to 5 tau_mean in 500 steps. An
            empty list leaves out the auto-correlation, which saves time. With re_emission the points must be evenly
            spaced, and the flux is averaged over one step
        chunk: int
            Number of phonons held in memory together
        re_emission: bool
            True emits the energy of a phonon again where it scatters inside the crystal or is absorbed. False loses it
        window: float
            Only for re_emission: time after which the flux has forgotten its past, in units of tau_mean [unit-less]. A
            path lasts 5 windows, and the default, endless_paths.default_window, grows as 1/Kn^2 for small Kn. Compare
            kappa_half with kappa to check it
        second_collision: bool
            No effect. Resolved pores have all collisions, also in the papers. It is here so that **PUBLISHED works
        k_eta: float
            Wave number times rms roughness of the pores [unit-less], in place of "specularity". Each collision is then
            specular with a probability that depends on the angle, see rough_surface.py. 0 is a mirror and np.inf diffuse
    :returns
        result: PoreTracingResult
    """

    check_options(specularity, thermalization, emission, k_eta)
    if not (v_g > 0 and tau_mean > 0):
        raise ValueError("v_g and tau_mean must be positive")
    if num_phonons < 2:
        raise ValueError("a standard error needs at least 2 phonons")
    rng = np.random.default_rng(rng)

    lag = np.linspace(0, 5, 501) if time is None else np.asarray(time, dtype=float)/tau_mean
    if lag.size and not (lag.ndim == 1 and lag.size > 1 and lag[0] == 0 and np.all(np.diff(lag) > 0)):
        raise ValueError("time must ascend from 0 and have at least 2 points")

    scaled = lattice.over(v_g*tau_mean)

    def result(acf, acf_se, **rest):
        increments = (acf[1:] + acf[:-1])/2*np.diff(lag)[:, None]
        kappa_time = np.concatenate([np.zeros((min(len(lag), 1), 3)), np.cumsum(increments, axis=0)])
        unit = v_g**2*tau_mean
        scaled = {name: value*unit if name.startswith("kappa") else value for name, value in rest.items()}
        return PoreTracingResult(time=lag*tau_mean, acf=acf*v_g**2, acf_se=acf_se*v_g**2, kappa_time=kappa_time*unit,
                                 **scaled)

    if re_emission:
        if lag.size and not np.allclose(np.diff(lag), lag[1], rtol=1e-6):
            raise ValueError("re_emission needs evenly spaced times")
        window = default_window(1/scaled.extent) if window is None else window
        mean = average(lambda recorder, num: _trace_endless(recorder, num, scaled, specularity, thermalization, emission,
                                                                    rng, k_eta=k_eta),
                       num_phonons, chunk, window, lag[1] if lag.size else 0.0, len(lag))
        return result(*mean.acf, kappa=mean.kappa[0], kappa_se=mean.kappa[1], kappa_cv=mean.kappa_cv[0],
                      kappa_cv_se=mean.kappa_cv[1], v_squared=mean.v_squared[0], v_squared_se=mean.v_squared[1],
                      collisions=float(mean.collisions[0]), collisions_se=float(mean.collisions[1]),
                      window=window*tau_mean, kappa_half=mean.half[0], kappa_half_se=mean.half[1])

    num_blocks = min(100, num_phonons)  # The error of the auto-correlation comes from the scatter of block averages
    block = np.arange(num_phonons)*num_blocks//num_phonons
    acf = np.zeros((num_blocks, len(lag), 3))
    kappa, v_squared, free, collisions = [], [], [], []

    for start in range(0, num_phonons, chunk):
        num = min(chunk, num_phonons - start)
        paths = _trace(_birth_places(num, scaled, rng), _isotropic(num, rng), rng.exponential(1.0, num), scaled,
                       specularity, thermalization, emission, rng, k_eta)
        displacement, phonon, v2 = _displacement(paths)
        kappa.append(np.column_stack([np.bincount(phonon, displacement[:, i]**2/2, minlength=num) for i in range(3)]))
        v_squared.append(v2)
        free.append(paths.free)
        collisions.append(paths.collisions)
        if lag.size:
            acf += _correlate(paths, lag, block[start:start + num], num_blocks)

    def mean_and_error(values):
        return values.mean(axis=0), values.std(axis=0, ddof=1)/np.sqrt(len(values))

    acf_mean, acf_se = mean_and_error(acf/np.bincount(block)[:, None, None])
    kappa = np.concatenate(kappa)
    kappa_mean, kappa_se = mean_and_error(kappa)
    kappa_cv, kappa_cv_se = _control_variate(kappa, np.concatenate(free)**2/2, expected=1/3)
    v2_mean, v2_se = mean_and_error(np.concatenate(v_squared))
    hits, hits_se = mean_and_error(np.concatenate(collisions))

    return result(acf_mean, acf_se, kappa=kappa_mean, kappa_se=kappa_se, kappa_cv=kappa_cv, kappa_cv_se=kappa_cv_se,
                  v_squared=v2_mean, v_squared_se=v2_se, collisions=float(hits), collisions_se=float(hits_se))


def pore_suppression_table(lattice: PoreLattice | PoreCell, kn=None, num_phonons: int = 20000, specularity: float = 0.0,
                           thermalization: float = 0.0, emission: str = "cosine", rng=None,
                           correlation: bool | None = None, max_lag: float = 8.0,
                           re_emission: bool = True, second_collision: bool = True,
                           k_eta: float | None = None) -> SuppressionTable:

    """
    Suppression S(Kn) along x over a range of Knudsen numbers, also for the sum over a phonon spectrum with
    phonon_spectrum.multigray_conductivity. Pass that spacing=lattice.spacing, in m

    With re_emission only single flights are traced, see temperature_field.py. This is much faster than simulate_pores for
    small Kn. It needs detailed balance: the cosine law, or pores that are never diffuse.

    S is per volume of solid. Multiply it by 1 - lattice.porosity to compare it with P3 Fig. 7(b, c) and Eq. 11.

    :arg
        lattice, num_phonons, specularity, thermalization, emission: see simulate_pores. num_phonons is for each Knudsen
            number
        kn: array_like
            Knudsen numbers v_g*tau_mean/lattice.spacing [unit-less]. Default: 41 values from 0.01 to 100, evenly spaced
            on a logarithmic scale, the range of P3 Fig. 7
        rng: None, int or np.random.Generator
            Generator or its seed. All Knudsen numbers get independent random numbers
        correlation: bool
            Only without re_emission, and then the default: compute the auto-correlation for
            phonon_spectrum.multigray_acf. Else the table has no lags
        max_lag: float
            Longest correlation time over the mean lifetime [unit-less]
        re_emission: bool
            True conserves the energy of phonons that scatter inside the crystal, see simulate_pores.
            ray_tracing.PUBLISHED has the settings of P2 and P3
        second_collision: bool
            No effect, see simulate_pores
        k_eta: float
            Wave number times rms roughness, the same for all Knudsen numbers, see simulate_pores [unit-less]. A spectrum needs
            a table for several values, see phonon_spectrum.roughness_table
    :returns
        table: SuppressionTable
    """

    kn = knudsen_grid(kn, np.logspace(-2, 2, 41))
    correlation = check_correlation(correlation, re_emission)
    rng = np.random.default_rng(rng)

    if re_emission:
        check_options(specularity, thermalization, emission, k_eta)
        if emission != "cosine" and specularity < 1:
            raise ValueError("a table with re_emission needs the cosine law, use simulate_pores for other laws")
        rows = [_field_moments(lattice.over(lattice.spacing*value), num_phonons, specularity, thermalization,
                               emission, rng, k_eta=k_eta) for value in kn]
        return field_table(kn, [row[:2] for row in rows], rows[0][2])

    lags, runs = [], []
    for value in kn:
        lag = np.empty(0)
        if correlation:
            # Fine steps while a phonon flies 4 pore spacings, or for 2 lifetimes, then steps in proportion to the lag
            fine = min(4/value, 2, max_lag/2)
            lag = np.append(np.linspace(0, fine, 300, endpoint=False), np.geomspace(fine, max_lag, 200))
        lags.append(lag)
        runs.append(simulate_pores(lattice, lattice.spacing*value, 1.0, num_phonons, specularity, thermalization,
                                   emission, rng, time=lag, re_emission=False, k_eta=k_eta))

    bulk = (lattice.spacing*kn)**2/3
    return SuppressionTable(
        kn=kn,
        suppression=np.array([run.kappa_cv[0] for run in runs])/bulk,
        suppression_se=np.array([run.kappa_cv_se[0] for run in runs])/bulk,
        lag=np.array(lags),
        acf=np.array([run.acf[:, 0] for run in runs])/bulk[:, None],
        acf_se=np.array([run.acf_se[:, 0] for run in runs])/bulk[:, None])


def pore_spectrum_acf(spectrum: PhononSpectrum, lattice: PoreLattice | PoreCell, time, num_phonons: int = 20000,
                      specularity: float = 0.0, thermalization: float = 0.0, emission: str = "cosine", rng=None,
                      chunk: int = 2000, roughness: float | None = None):

    """
    Heat current auto-correlation along x of a whole spectrum between resolved pores, per volume of solid, with energy that
    is emitted again in other modes. See phonon_spectrum.spectrum_acf

    :arg
        lattice: PoreLattice or PoreCell
            Arrangement of the pores [m]
        time: array_like
            Correlation times, evenly spaced from 0 [s], shape (n,). The flux is averaged over one step
        num_phonons, specularity, thermalization, emission, rng, chunk: see simulate_pores
        roughness: float
            Rms roughness of the pores, in place of "specularity" [m]. The spectrum must have wave numbers
    :returns
        acf, acf_se: np.ndarray
            Auto-correlation and its standard error [W/(m K s)], shape (n,)
    """

    k_eta = None if roughness is None else spectrum_k_eta(spectrum, roughness)
    check_options(specularity, thermalization, emission, k_eta)
    rng = np.random.default_rng(rng)
    return correlation_of_spectrum(
        spectrum, lambda recorder, num, gas: _trace_endless(recorder, num, lattice, specularity, thermalization, emission,
                                                            rng, gas, k_eta), time, num_phonons, chunk)
