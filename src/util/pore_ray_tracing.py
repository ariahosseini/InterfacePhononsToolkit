"""
Monte Carlo ray tracing of phonons between explicit cylindrical pores, aligned or staggered, in three dimensions

The mean-field models of ray_tracing.py and phonon_ensemble.py replace a row of pores by a reflection probability. Here
the pores are resolved: a phonon flies through a periodic lattice of cylinders and scatters from the point of the surface
that it hits. This is the model of P2 section 3.2.4 and P3 section 5, and a port of the notebook
MC_RayTracing_HCACF_Thermalization_Parallel.ipynb.

Axes: the pores are along z, as in the notebook. In ray_tracing.py and phonon_ensemble.py they are along y. In both, heat
flows along x across the rows of pores, so the x components can be compared directly; y and z swap their roles.

What the model leaves out: phonons are independent of each other (relaxation time approximation). For mean free paths
much shorter than the pores the conductivity per volume of solid therefore goes to that of the bulk, and not to the lower
value that Fourier's law gives for heat that has to flow around the pores.

The volume of the pores is not included either: results are per volume of solid. Multiply them by
1 - PoreLattice.porosity, which is S_V in P3 Eq. 11, for the conductivity of the porous material.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.

Units: any consistent set. With time in ps and length in nm, velocities are in nm/ps (= km/s).
"""

from dataclasses import dataclass

import numpy as np

from .endless_paths import _control_variate, average, default_window
from .phonon_ensemble import _emit, _isotropic
from .phonon_spectrum import SuppressionTable
from .ray_tracing import check_emission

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
    def porosity(self) -> float:
        """Volume fraction phi of the pores [unit-less]"""
        return np.pi*self.radius**2/(self.spacing*self.pitch)

    @property
    def surface_to_volume(self) -> float:
        """Pore surface per volume of solid [1/length]. An isotropic gas hits it surface_to_volume/4 times per length"""
        return 2*np.pi*self.radius/(self.spacing*self.pitch*(1 - self.porosity))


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


def _birth_places(num: int, lattice: PoreLattice, rng) -> np.ndarray:

    """
    "num" positions, uniform over the solid part of the cell, in units of the lattice vectors (spacing, 0) and
    (shift, pitch), from -1/2 to 1/2 with the pore at the center [unit-less], shape (num, 2)
    """

    places = np.empty((0, 2))
    while len(places) < num:
        new = rng.uniform(-0.5, 0.5, (num, 2))
        x, y = new[:, 0]*lattice.spacing + new[:, 1]*lattice.shift, new[:, 1]*lattice.pitch
        places = np.concatenate([places, new[np.hypot(x, y) > lattice.radius]])
    return places[:num]


def _reflect(direction, normal, specularity: float, emission: str, rng) -> np.ndarray:

    """
    Directions after a collision with a surface: specular with probability "specularity", else diffuse

    :arg
        direction, normal: np.ndarray
            Unit vectors along the velocity and along the outward normal of the pore [unit-less], shape (n, 3)
    """

    new = direction - 2*np.sum(direction*normal, axis=1, keepdims=True)*normal
    diffuse = rng.random(len(new)) >= specularity
    new[diffuse] = _emit(normal[diffuse], emission, rng)
    return new


def _next_event(place, direction, lattice: PoreLattice):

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


def _touch(place, direction, flight, lattice: PoreLattice):

    """
    Places on the surface of the pore after the flights of _next_event, shape (n, 2), and the outward normals there,
    shape (n, 3), both [unit-less]
    """

    normal = np.zeros((len(place), 3))
    normal[:, 0] = place[:, 0]*lattice.spacing + place[:, 1]*lattice.shift
    normal[:, 1] = place[:, 1]*lattice.pitch
    normal[:, :2] += direction[:, :2]*flight[:, None]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    y = normal[:, 1]*lattice.radius/lattice.pitch
    return np.column_stack([(normal[:, 0]*lattice.radius - y*lattice.shift)/lattice.spacing, y]), normal


def _trace_endless(recorder, num: int, lattice: PoreLattice, specularity: float, emission: str, rng):

    """
    Follow "num" phonons that are emitted again where they scatter inside the crystal, until the recorder is full. Units
    and arguments as in _trace, "recorder" is an endless_paths.Recorder
    """

    place, direction = _birth_places(num, lattice, rng), _isotropic(num, rng)
    free = direction.copy()  # Direction of the same phonons if there were no pores
    left = rng.exponential(1.0, num)  # Time to the next scattering event inside the crystal

    while not recorder.done:
        flight, is_hit, side, speed = _next_event(place, direction, lattice)
        inside = flight >= left
        duration = np.minimum(flight, left)
        recorder.record(duration, direction, free, is_hit & ~inside)
        left = left - duration

        cross = np.flatnonzero(~is_hit & ~inside)
        hit = np.flatnonzero(is_hit & ~inside)
        inside = np.flatnonzero(inside)
        place[cross] += speed[cross]*duration[cross, None]
        place[cross, side[cross]] = -0.5*np.sign(speed[cross, side[cross]])
        if hit.size:
            place[hit], normal = _touch(place[hit], direction[hit], duration[hit], lattice)
            direction[hit] = _reflect(direction[hit], normal, specularity, emission, rng)
        place[inside] += speed[inside]*duration[inside, None]
        direction[inside] = free[inside] = _isotropic(len(inside), rng)
        left[inside] = rng.exponential(1.0, len(inside))


def _trace(place, direction, life, lattice: PoreLattice, specularity: float, thermalization: float, emission: str,
           rng) -> _Paths:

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
        place[cross] += speed[cross]*flight[cross, None]
        place[cross, side[cross]] = -0.5*np.sign(speed[cross, side[cross]])
        now = now + flight  # A new array, because the records keep the old one
        left = left - flight

        hit = np.flatnonzero(is_hit & ~dead)
        if hit.size:
            place[hit], normal = _touch(place[hit], direction[hit], flight[hit], lattice)
            collisions[alive[hit]] += 1
            new = _reflect(direction[hit], normal, specularity, emission, rng)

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


def simulate_pores(lattice: PoreLattice, v_g: float, tau_mean: float, num_phonons: int = 20000,
                   specularity: float = 0.0, thermalization: float = 0.0, emission: str = "uniform", rng=None,
                   time=None, chunk: int = 5000, re_emission: bool = False,
                   window: float | None = None) -> PoreTracingResult:

    """
    Heat current auto-correlation and thermal conductivity of a gray phonon gas between cylindrical pores

    Each phonon starts at a random place in the solid in a random direction and lives for an exponentially distributed
    time (P2 section 3.2.2, Eqs. 13 and 14). At a pore it is scattered back at the point of impact, specularly or
    diffusely (P2 section 3.2.4). The conductivity is <displacement^2> / (2 tau_mean), the integral of the
    auto-correlation over all times.

    Thermalization: the pore absorbs the phonon and emits another one that is not correlated with it. Following P2 section
    3.2.4, the path goes on as if the phonon were scattered back, which obeys detailed balance, but the parts before and
    after the collision are correlated separately. The notebook does this too, for thermalization at every collision.
    Its "thermalization_probability" is different: it ends the path, so the phonons that the pore emits are missing.

    By default the path ends where the phonon scatters inside the crystal, as in P2 and P3. With re_emission its energy
    leaves the same place in a random direction and the path goes on, see endless_paths.py. The conductivity then is half
    the growth rate of <displacement^2> at long times, and all averages are over time in the steady state. For mean free
    paths much shorter than the pores this gives Fourier's law for heat that flows around them. Thermalization would leave
    out what the pores emit, in the same way as the default does inside the crystal, so it must be 0 then. A pore that
    absorbs a phonon and emits its energy again is the diffuse pore.

    :arg
        lattice: PoreLattice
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
            Law for the direction after a diffuse collision, "uniform" or "cosine", see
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
            True emits the energy of a phonon again where it scatters inside the crystal
        window: float
            Only for re_emission: time after which the flux has forgotten its past, in units of tau_mean [unit-less]. A
            path lasts 5 windows, and the default, endless_paths.default_window, grows as 1/Kn^2 for small Kn. Compare
            kappa_half with kappa to check it
    :returns
        result: PoreTracingResult
    """

    for name, value in (("specularity", specularity), ("thermalization", thermalization)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1, not {value}")
    if not (v_g > 0 and tau_mean > 0):
        raise ValueError("v_g and tau_mean must be positive")
    if num_phonons < 2:
        raise ValueError("a standard error needs at least 2 phonons")
    check_emission(emission)
    rng = np.random.default_rng(rng)

    lag = np.linspace(0, 5, 501) if time is None else np.asarray(time, dtype=float)/tau_mean
    if lag.size and not (lag.ndim == 1 and lag.size > 1 and lag[0] == 0 and np.all(np.diff(lag) > 0)):
        raise ValueError("time must ascend from 0 and have at least 2 points")

    free_path = v_g*tau_mean
    scaled = PoreLattice(lattice.spacing/free_path, lattice.pitch/free_path, lattice.radius/free_path, lattice.layout)

    def result(acf, acf_se, **rest):
        increments = (acf[1:] + acf[:-1])/2*np.diff(lag)[:, None]
        kappa_time = np.concatenate([np.zeros((min(len(lag), 1), 3)), np.cumsum(increments, axis=0)])
        unit = v_g**2*tau_mean
        scaled = {name: value*unit if name.startswith("kappa") else value for name, value in rest.items()}
        return PoreTracingResult(time=lag*tau_mean, acf=acf*v_g**2, acf_se=acf_se*v_g**2, kappa_time=kappa_time*unit,
                                 **scaled)

    if re_emission:
        if thermalization:
            raise ValueError("re_emission needs thermalization=0")
        if lag.size and not np.allclose(np.diff(lag), lag[1], rtol=1e-6):
            raise ValueError("re_emission needs evenly spaced times")
        window = default_window(1/max(scaled.spacing, scaled.pitch)) if window is None else window
        mean = average(lambda recorder, num: _trace_endless(recorder, num, scaled, specularity, emission, rng),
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
                       specularity, thermalization, emission, rng)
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


def pore_suppression_table(lattice: PoreLattice, kn=None, num_phonons: int = 20000, specularity: float = 0.0,
                           thermalization: float = 0.0, emission: str = "uniform", rng=None, correlation: bool = True,
                           max_lag: float = 8.0) -> SuppressionTable:

    """
    Suppression S(Kn) and auto-correlation along x over a range of Knudsen numbers, for the sum over a phonon spectrum
    with phonon_spectrum.multigray_conductivity and multigray_acf. Pass them spacing=lattice.spacing, in m

    There is no re_emission here: with a spectrum, energy is emitted again at other frequencies, and a sum of gray results
    does not describe that.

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
            False leaves out the auto-correlation. The table then has no lags
        max_lag: float
            Longest correlation time over the mean lifetime [unit-less]
    :returns
        table: SuppressionTable
    """

    kn = np.logspace(-2, 2, 41) if kn is None else np.unique(np.asarray(kn, dtype=float))
    if kn.size == 0 or not kn[0] > 0:
        raise ValueError("Knudsen numbers must be positive")
    rng = np.random.default_rng(rng)

    lags, runs = [], []
    for value in kn:
        lag = np.empty(0)
        if correlation:
            # Fine steps while a phonon flies 4 pore spacings, or for 2 lifetimes, then steps in proportion to the lag
            fine = min(4/value, 2, max_lag/2)
            lag = np.append(np.linspace(0, fine, 300, endpoint=False), np.geomspace(fine, max_lag, 200))
        lags.append(lag)
        runs.append(simulate_pores(lattice, lattice.spacing*value, 1.0, num_phonons, specularity, thermalization,
                                   emission, rng, time=lag))

    bulk = (lattice.spacing*kn)**2/3
    return SuppressionTable(
        kn=kn,
        suppression=np.array([run.kappa_cv[0] for run in runs])/bulk,
        suppression_se=np.array([run.kappa_cv_se[0] for run in runs])/bulk,
        lag=np.array(lags),
        acf=np.array([run.acf[:, 0] for run in runs])/bulk[:, None],
        acf_se=np.array([run.acf_se[:, 0] for run in runs])/bulk[:, None])
