"""
Phonon paths that go on after scattering inside the crystal, and the conductivity and auto-correlation along them

This is the default of the ray tracing. In P2 and P3 the path of a phonon ends where it scatters inside the crystal, and the
energy that it passes on counts as uncorrelated with it. That energy does not vanish, though: it is emitted again at the
same place. Here it leaves in a random direction and the path goes on without end. This is the Boltzmann equation in the
relaxation time approximation, with a local temperature that conserves energy.

Why it matters: energy that is held up at an obstacle scatters in front of it and is emitted there again. It is still at
the same obstacle and turns back more often than it goes on. Paths that end miss this, so their conductivity across
obstacles is too high. It is not zero even between closed walls. The two models agree where the place of a scattering
event says nothing about the way ahead: along walls, and between walls for mean free paths much longer than their
distance.

In a crystal with many modes the energy is emitted again in other modes, see Gas. temperature_field.py gets the
conductivity of the same model from the flights between two scattering events, without long paths.

phonon_ensemble.simulate_ensemble, pore_ray_tracing.simulate_pores and flux_correlation use this module.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.

Units here: v_g = tau_mean = 1, so lengths are in mean free paths and times in mean lifetimes. With more than one mode, any
consistent set.
"""

from dataclasses import dataclass

import numpy as np

PARTS = 16  # Points of the displacement grid in one window


def default_window(kn: float) -> float:

    """
    Time after which the flux has forgotten its past, over the mean lifetime [unit-less]

    Six times the relaxation time, which is estimated as one lifetime plus the time L^2/(pi^2 D) to diffuse between
    obstacles at a distance L, with D = v_g^2 tau_mean/3.

    :arg
        kn: float
            Mean free path over the largest distance between obstacles [unit-less]
    """

    return 6*(1 + 3/(np.pi*kn)**2)


class Gas:

    """
    Modes of the phonons that a path goes through

    Energy that is emitted inside the crystal goes to the mode i with a probability in proportion to C_i/tau_i, and energy
    that a surface absorbs and emits again in proportion to C_i v_i. A phonon then spends a share of its time in the mode
    that is in proportion to C_i, as in equilibrium.

    :arg
        heat_capacity: array_like
            C_i, any unit, shape (n,)
        speed: array_like
            v_i [length/time], shape (n,)
        lifetime: array_like
            Mean lifetimes tau_i, positive [time], shape (n,)
    """

    def __init__(self, heat_capacity, speed, lifetime):
        capacity, self.speed, self.lifetime = (np.asarray(x, dtype=float) for x in (heat_capacity, speed, lifetime))
        self._cumulative = {"start": np.cumsum(capacity), "inside": np.cumsum(capacity/self.lifetime),
                            "surface": np.cumsum(capacity*self.speed)}

    def draw(self, where: str, num: int, rng):
        """
        Speeds [length/time], mean lifetimes [time] and numbers of the modes of "num" phonons, shape (num,). "where" is
        "start" for a random moment in equilibrium, or the place where the energy is emitted, "inside" or "surface"
        """
        if len(self.speed) == 1:
            return np.full(num, self.speed[0]), np.full(num, self.lifetime[0]), np.zeros(num, dtype=int)
        weights = self._cumulative[where]
        mode = np.searchsorted(weights, rng.uniform(0, weights[-1], num), side="right")
        return self.speed[mode], self.lifetime[mode], mode


GRAY = Gas([1.0], [1.0], [1.0])


class _Grid:

    """
    Positions of "num" phonons at the times start, start + step, ... ("count" steps) [unit-less], shape (num, count+1, 3)
    """

    def __init__(self, num: int, start: float, step: float, count: int):
        self.start, self.step, self.count = start, step, count
        self.position = np.zeros((num, count + 1, 3))

    def record(self, now, duration, position, velocity):
        """Straight flights of all phonons from "position" at the time "now", shapes (num,) and (num, 3)"""
        first = np.clip(np.ceil((now - self.start)/self.step), 0, self.count + 1).astype(int)
        last = np.clip(np.ceil((now + duration - self.start)/self.step), 0, self.count + 1).astype(int)
        number = last - first
        row = np.repeat(np.arange(len(now)), number)
        if row.size:
            column = np.arange(len(row)) - np.repeat(np.cumsum(number) - number, number) + first[row]
            flown = self.start + column*self.step - now[row]
            self.position[row, column] = position[row] + velocity[row]*flown[:, None]


class Recorder:

    """
    Follows positions along endless paths. The tracing codes call "record" for each flight

    The first window is left out: from then on the phonons are in the steady state of the model, which is not the
    isotropic gas they start from if the obstacles do not obey detailed balance.

    :arg
        num: int
            Number of phonons
        window: float
            See default_window [unit-less]
        lag_step: float
            Step of the auto-correlation [unit-less]
        num_lags: int
            Number of points of the auto-correlation, 0 to leave it out
    """

    def __init__(self, num: int, window: float, lag_step: float = 0.0, num_lags: int = 0):
        self.window, self.num_lags = window, num_lags
        self.coarse = _Grid(num, window, window/PARTS, 4*PARTS)
        self.grids = [self.coarse]
        self.free = _Grid(num, window, window/PARTS, 4*PARTS)
        end = 5*window
        if num_lags:  # Time origins over as long a time as the longest lag
            self.fine = _Grid(num, window, lag_step, 2*num_lags)
            self.grids.append(self.fine)
            end = max(end, window + 2*num_lags*lag_step)
        self.end = end*(1 + 1e-9)  # The last point must lie inside a flight
        self.now = np.zeros(num)
        self.position = np.zeros((num, 3))
        self.free_position = np.zeros((num, 3))
        self.v_squared = np.zeros((num, 3))
        self.collisions = np.zeros(num)

    def record(self, duration, velocity, free_velocity, hit, place=None, mode=None):
        """
        One flight of every phonon, all [unit-less]

        :arg
            duration: np.ndarray
                shape (num,)
            velocity, free_velocity: np.ndarray
                Direction of travel, and that of the same phonon if there were no obstacles, shape (num, 3)
            hit: np.ndarray
                True where the flight ends at an obstacle, shape (num,)
            place, mode:
                Where in the unit cell the flight starts, in the form that the tracing code uses, and the numbers of the
                modes, shape (num,). Not used here, but by normal_scattering.py
        """
        for grid in self.grids:
            grid.record(self.now, duration, self.position, velocity)
        self.free.record(self.now, duration, self.free_position, free_velocity)
        self.position += velocity*duration[:, None]
        self.free_position += free_velocity*duration[:, None]
        later = self.now + duration
        counted = np.clip(np.minimum(later, self.end) - np.maximum(self.now, self.window), 0, None)
        self.v_squared += velocity**2*counted[:, None]
        self.collisions += hit & (later > self.window) & (later < self.end)
        self.now = later

    @property
    def done(self) -> bool:
        return bool(np.all(self.now >= self.end))

    def averages(self) -> dict:

        """
        Time averages for each phonon, all [unit-less]

        kappa, half: conductivity, half the growth rate of the squared displacement between one and two windows, and the
            same between half a window and one, shape (num, 3)
        free: like kappa, for the same phonons without obstacles, shape (num, 3)
        v_squared: shape (num, 3)
        collisions: number per lifetime, shape (num,)
        acf: auto-correlation of the flux averaged over steps of the lag grid, shape (num, num_lags, 3)
        """

        time = self.end - self.window
        out = dict(kappa=_growth(self.coarse, PARTS), half=_growth(self.coarse, PARTS//2),
                   free=_growth(self.free, PARTS), v_squared=self.v_squared/time, collisions=self.collisions/time)
        if self.num_lags:
            flux = np.diff(self.fine.position, axis=1)/self.fine.step
            size = 2**int(np.ceil(np.log2(3*self.num_lags)))  # Origins and lags do not wrap around
            origins = np.fft.rfft(flux[:, :self.num_lags], size, axis=1)
            product = np.conj(origins)*np.fft.rfft(flux, size, axis=1)
            out["acf"] = np.fft.irfft(product, size, axis=1)[:, :self.num_lags]/self.num_lags
        return out


def _growth(grid: _Grid, lag: int) -> np.ndarray:

    """
    Half the growth rate of the squared displacement between the lags "lag" and 2*"lag" steps [unit-less], shape (num, 3)

    The squared displacement approaches 2 kappa t + constant. The difference removes the constant.
    """

    place = grid.position
    origins = place.shape[1] - 2*lag
    start = place[:, :origins]
    one = np.mean((place[:, lag:lag + origins] - start)**2, axis=1)
    two = np.mean((place[:, 2*lag:] - start)**2, axis=1)
    return (two - one)/(2*lag*grid.step)


def _control_variate(values, control, expected: float):

    """
    Mean of "values" and its standard error, with "control", a quantity of known mean "expected", as control variate

    The control is what each phonon would contribute without scatterers. Where they matter little, the two are nearly
    equal and their noise cancels: the error then goes to zero with the Knudsen number, while that of the plain mean
    stays at about 2 % for 20,000 phonons. The coefficient is fitted to the same sample. That makes a bias of the order
    1/number of phonons, much smaller than the standard error.

    :arg
        values, control: np.ndarray
            One row per phonon, any unit, shape (num, 3)
    :returns
        mean, mean_se: np.ndarray
            Same unit, shape (3,)
    """

    deviation = control - control.mean(axis=0)
    slope = np.sum(deviation*values, axis=0)/np.sum(deviation**2, axis=0)
    corrected = values - slope*(control - expected)
    return corrected.mean(axis=0), corrected.std(axis=0, ddof=1)/np.sqrt(len(values))


@dataclass
class EndlessAverages:

    """
    Means over all phonons and their standard errors [unit-less]: tuples (mean, error), see Recorder.averages

    kappa_cv: kappa with the free path of the same phonons as control variate. Its expected value is taken as 1/3, that for
        long windows, which also removes the small error that the finite window makes in the bulk
    """

    kappa: tuple
    kappa_cv: tuple
    half: tuple
    v_squared: tuple
    collisions: tuple
    acf: tuple


def average(trace, num_phonons: int, chunk: int, window: float, lag_step: float, num_lags: int) -> EndlessAverages:

    """
    Follow "num_phonons" phonons and average over them

    :arg
        trace: callable
            trace(recorder, num) follows "num" phonons until recorder.done
        chunk: int
            Number of phonons held in memory together
        window, lag_step, num_lags: see Recorder
    """

    if not window > 0:
        raise ValueError("window must be positive")
    parts, acf, acf_squared = [], np.zeros((num_lags, 3)), np.zeros((num_lags, 3))
    for start in range(0, num_phonons, chunk):
        num = min(chunk, num_phonons - start)
        recorder = Recorder(num, window, lag_step, num_lags)
        trace(recorder, num)
        one = recorder.averages()
        if num_lags:
            values = one.pop("acf")
            acf += values.sum(axis=0)
            acf_squared += (values**2).sum(axis=0)
        parts.append(one)
    data = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}

    def mean_and_error(values):
        return values.mean(axis=0), values.std(axis=0, ddof=1)/np.sqrt(num_phonons)

    acf /= num_phonons
    acf_error = np.sqrt(np.maximum(acf_squared/num_phonons - acf**2, 0)/(num_phonons - 1))
    return EndlessAverages(
        kappa=mean_and_error(data["kappa"]), half=mean_and_error(data["half"]),
        kappa_cv=_control_variate(data["kappa"], data["free"], expected=1/3),
        v_squared=mean_and_error(data["v_squared"]), collisions=mean_and_error(data["collisions"]),
        acf=(acf, acf_error))


def flux_correlation(trace, time, num_phonons: int, chunk: int):

    """
    Auto-correlation of the flux of single phonons in the steady state, without the conductivity

    :arg
        trace: see "average"
        time: array_like
            Correlation times, evenly spaced from 0 [time], shape (n,)
    :returns
        acf, acf_se: np.ndarray
            Along x, y, z, averaged over one time step, and its standard error [velocity^2], shape (n, 3)
    """

    time = np.asarray(time, dtype=float)
    if not (time.ndim == 1 and time.size > 1 and time[0] == 0 and time[1] > 0
            and np.allclose(np.diff(time), time[1], rtol=1e-6)):
        raise ValueError("time must be evenly spaced and ascend from 0")
    if num_phonons < 2:
        raise ValueError("a standard error needs at least 2 phonons")
    # The first part of each path, half as long as the correlation, only serves to reach the steady state
    return average(trace, num_phonons, chunk, time[-1]/2, time[1], len(time)).acf
