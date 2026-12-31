"""
Event-based Monte Carlo ray tracing of many phonons at once, for the four mean-field scattering models of P2

ray_tracing.py steps one phonon along a time grid. This module moves an array of phonons from one row of scatterers to
the next, so the flight times are exact and parameter sweeps are affordable. The tests check the two against each other and
against scattering_limits.py.

Three defaults differ from P2: diffuse surfaces emit by the cosine law, the energy of a phonon that scatters inside the
crystal is emitted again, and a phonon can strike several cylinders of a palisade before it leaves the row. ray_tracing.PUBLISHED restores the model of P2: simulate_ensemble(..., **PUBLISHED).

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.

Units: any consistent set, as in ray_tracing.py. With time in ps and length in nm, velocities are in nm/ps (= km/s).
Rows of scatterers are normal to x; the pores of the palisade models are along y.
"""

from dataclasses import dataclass

import numpy as np

from .endless_paths import GRAY, _control_variate, average, default_window
from .palisade import meet_row, mirror
from .ray_tracing import check_emission
from .rough_surface import check_k_eta, reflect_rough
from .temperature_field import FlightAverages

MODES = ("SpecWall", "DiffWall", "SpecCyli", "DiffCyli")


@dataclass
class EnsembleResult:

    """
    Averages over an ensemble of phonons. "_se" is the standard error of the mean over phonons.

    time: correlation time [time], shape (n,)
    acf, acf_se: auto-correlation of the flux along x, <A_xx> of P2 Eq. 13 per mean lifetime [velocity^2], shape (n,).
        The bulk value at time 0 is v_g^2 / 3
    kappa_time: integral of acf from 0 to time [velocity^2 * time], shape (n,)
    kappa, kappa_se: thermal conductivity over volumetric heat capacity along x, y, z [velocity^2 * time], shape (3,).
        The bulk value is v_g^2 tau_mean / 3
    kappa_cv, kappa_cv_se: the same as kappa, with less noise: most of the part that comes from the random directions and
        lifetimes at birth is removed, see endless_paths._control_variate [velocity^2 * time], shape (3,)
    v_squared, v_squared_se: time average of the squared velocity along x, y, z over v_g^2 [unit-less], shape (3,).
        1/3 each when the scatterers leave an isotropic phonon gas isotropic
    frequency: frequency, not angular [1/time], shape (m,)
    spectrum: Fourier transform of acf over both signs of the correlation time [velocity^2 * time], shape (m,)
    window: only with re_emission, see simulate_ensemble [time]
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
    frequency: np.ndarray
    spectrum: np.ndarray
    window: float | None = None
    kappa_half: np.ndarray | None = None
    kappa_half_se: np.ndarray | None = None


def _isotropic(num: int, rng) -> np.ndarray:

    """
    "num" unit vectors, uniform over the sphere [unit-less], shape (num, 3)
    """

    mu = rng.uniform(-1, 1, num)
    phi = rng.uniform(-np.pi, np.pi, num)
    sin = np.sqrt(1 - mu**2)
    return np.column_stack([mu, sin*np.cos(phi), sin*np.sin(phi)])


def _emit(normal: np.ndarray, emission: str, rng) -> np.ndarray:

    """
    Array version of ray_tracing.random_half_space_direction. "normal" and the result have shape (n, 3) [unit-less]
    """

    direction = _isotropic(len(normal), rng)
    if emission == "cosine":
        direction += normal
        return direction/np.linalg.norm(direction, axis=1, keepdims=True)
    projection = np.sum(direction*normal, axis=1, keepdims=True)
    return direction - 2*np.minimum(projection, 0)*normal


def check_scatterers(mode: str, alpha: float, emission: str, k_eta=None) -> None:

    """
    Raise ValueError for arguments that "scatter" does not know
    """

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be between 0 and 1, not {alpha}")
    check_emission(emission)
    check_k_eta(k_eta, emission=emission)
    if k_eta is not None and mode.startswith("Spec"):
        raise ValueError("a roughness needs one of the diffuse modes, DiffWall or DiffCyli")


def scatter(direction: np.ndarray, mode: str, alpha: float, emission: str, rng,
            second_collision: bool = True, k_eta=None) -> np.ndarray:

    """
    Directions of travel after phonons have met one row of scatterers

    Walls: reflected with probability alpha, else unchanged (P2 section 3.2.2). Palisades: see palisade.meet_row.

    :arg
        direction: np.ndarray
            Unit vectors along the velocity [unit-less], shape (n, 3)
        mode: str
            One of MODES
        alpha: float
            Reflection probability of a wall, or pore diameter over pore spacing of a palisade [unit-less], 0 to 1
        emission: str
            "uniform" or "cosine", see ray_tracing.random_half_space_direction. Ignored by the specular modes
        rng: np.random.Generator
            Source of random numbers
        second_collision: bool
            See simulate_ensemble
        k_eta: float or np.ndarray
            See simulate_ensemble. One number, or one for each phonon, shape (n,)
    :returns
        direction: np.ndarray
            New unit vectors [unit-less], shape (n, 3)
    """

    if k_eta is not None:  # In a fourth column, so that each phonon keeps its own
        direction = np.column_stack([direction, np.broadcast_to(k_eta, len(direction))])

    def reflect(before, normal):
        if k_eta is not None:
            return np.column_stack([reflect_rough(before[:, :3], normal, before[:, 3], rng), before[:, 3]])
        return mirror(before, normal) if mode.startswith("Spec") else _emit(normal, emission, rng)

    if mode in ("SpecCyli", "DiffCyli"):
        return meet_row(direction, alpha, reflect, rng, second_collision)[:, :3]

    direction = direction.copy()
    hit = rng.random(len(direction)) < alpha
    normal = np.zeros((hit.sum(), 3))
    normal[:, 0] = -np.sign(direction[hit, 0])
    direction[hit] = reflect(direction[hit], normal)
    return direction[:, :3]


def _trace(num: int, mode: str, inv_kn: float, alpha: float, emission: str, rng, num_bins: int, time_step: float,
           paired: bool = False, second_collision: bool = True, k_eta: float | None = None):

    """
    Follow "num" phonons from birth to annihilation, in units where v_g = tau_mean = 1 and rows are "inv_kn" apart. If
    "paired", every other phonon starts like the one before it, in the opposite direction

    :returns
        flux: np.ndarray
            x velocity averaged over each time bin of width "time_step" [unit-less], shape (num, num_bins)
        displacement: np.ndarray
            From birth to annihilation [unit-less], shape (num, 3)
        v_squared: np.ndarray
            Time integral of the squared velocity components [unit-less], shape (num, 3)
        free: np.ndarray
            Displacement of the same phonons if nothing scattered them [unit-less], shape (num, 3)
        birth: np.ndarray
            Position between two rows at birth, from 0 to 1 [unit-less], shape (num,)
        end: np.ndarray
            Direction at the end [unit-less], shape (num, 3)
        struck: np.ndarray
            True if a scatterer has changed the direction, shape (num,)
    """

    direction = _isotropic(num, rng)
    life = np.minimum(rng.exponential(1.0, num), num_bins*time_step*(1 - 1e-12))
    x = rng.uniform(0, inv_kn, num)  # Position between two rows
    if paired:
        direction[1::2], life[1::2], x[1::2] = -direction[::2], life[::2], x[::2]
    free = direction*life[:, None]
    birth = x/inv_kn
    struck = np.zeros(num, dtype=bool)
    now = np.zeros(num)
    displacement = np.zeros((num, 3))
    v_squared = np.zeros((num, 3))

    # The flux is a sum of steps. A step inside a bin is shared between it and the next one, and the running sum of
    # "steps" is then the exact average of the flux over each bin
    steps = np.zeros((num, num_bins + 1))

    def add_step(index, time, height):
        position = time/time_step
        k = position.astype(int)
        part = k + 1 - position
        steps[index, k] += height*part
        steps[index, k + 1] += height*(1 - part)

    alive = np.arange(num)
    add_step(alive, now, direction[:, 0])
    with np.errstate(divide="ignore"):
        flight = np.where(direction[:, 0] > 0, inv_kn - x, x)/np.abs(direction[:, 0])

    while alive.size:
        v = direction[alive]
        duration = np.minimum(flight, life[alive] - now[alive])
        displacement[alive] += v*duration[:, None]
        v_squared[alive] += v**2*duration[:, None]
        survives = now[alive] + flight < life[alive]

        dead = alive[~survives]
        add_step(dead, life[dead], -direction[dead, 0])

        alive = alive[survives]
        now[alive] += flight[survives]
        new = scatter(v[survives], mode, alpha, emission, rng, second_collision, k_eta)
        add_step(alive, now[alive], new[:, 0] - direction[alive, 0])
        struck[alive] |= np.any(new != direction[alive], axis=1)
        direction[alive] = new
        with np.errstate(divide="ignore"):
            flight = inv_kn/np.abs(new[:, 0])  # The next row is one spacing away on either side

    return np.cumsum(steps, axis=1)[:, :num_bins], displacement, v_squared, free, birth, direction, struck


def _trace_endless(recorder, num: int, mode: str, spacing: float, alpha: float, emission: str, rng, gas=GRAY,
                   second_collision: bool = True, k_eta=None):

    """
    Follow "num" phonons that are emitted again where they scatter inside the crystal, until the recorder is full

    Arguments as in _trace. "recorder" is an endless_paths.Recorder and "gas" an endless_paths.Gas. The gray gas has
    v_g = tau_mean = 1. "spacing" is the distance of the rows in the unit of length of the gas. "k_eta" is one number, or one
    for each mode of the gas.
    """

    direction = _isotropic(num, rng)
    free = direction.copy()  # Direction of the same phonons if there were no rows
    speed, lifetime, state = gas.draw("start", num, rng)
    left = rng.exponential(1.0, num)*lifetime  # Time to the next scattering event inside the crystal
    x = rng.uniform(0, spacing, num)  # Position between two rows

    while not recorder.done:
        ahead = direction[:, 0] > 0
        with np.errstate(divide="ignore"):
            flight = np.where(ahead, spacing - x, x)/np.abs(direction[:, 0])/speed
        hit = flight < left
        duration = np.minimum(flight, left)
        recorder.record(duration, direction*speed[:, None], free*speed[:, None], hit, x, state)
        left = left - duration
        x = np.clip(x + direction[:, 0]*speed*duration, 0, spacing)

        each = k_eta if np.ndim(k_eta) == 0 else k_eta[state[hit]]
        new = scatter(direction[hit], mode, alpha, emission, rng, second_collision, each)
        x[hit] = np.where(new[:, 0] > 0, 0, spacing)  # Next to the row, in the cell that the phonon enters
        direction[hit] = new
        inside = np.flatnonzero(~hit)
        direction[inside] = free[inside] = _isotropic(len(inside), rng)
        speed[inside], lifetime[inside], state[inside] = gas.draw("inside", len(inside), rng)
        left[inside] = rng.exponential(1.0, len(inside))*lifetime[inside]


def _legendre(position, orders) -> np.ndarray:

    """
    Legendre polynomials [unit-less] of the position between two rows, from 0 to 1, shape (n, len(orders))
    """

    values = [np.ones(len(position)), 2*position - 1]
    for n in range(1, max(orders)):
        values.append(((2*n + 1)*values[1]*values[n] - n*values[n - 1])/(n + 1))
    return np.column_stack([values[n] for n in orders])


def field_shape(mode: str, emission: str, second_collision: bool = True) -> tuple:

    """
    Number of odd and even functions of the position in "field_moments", see temperature_field.py. Scatterers that are
    specular or emit by the cosine law obey detailed balance and need no even ones, palisades only with second_collision
    """

    balanced = (mode.startswith("Spec") or emission == "cosine") and (mode.endswith("Wall") or second_collision)
    return (6, 0) if balanced else (6, 4)


def field_moments(mode: str, kn: float, alpha: float, num_phonons: int, emission: str, rng, chunk: int = 5000,
                  second_collision: bool = True, k_eta: float | None = None):

    """
    Averages over the flights of a gray gas from which temperature_field.conductivity gets kappa_x/kappa_bulk

    :arg
        mode, alpha, num_phonons, emission, rng, chunk, second_collision, k_eta: see simulate_ensemble. num_phonons and chunk
            must be even
        kn: float
            Knudsen number [unit-less]
    :returns
        moments, jumps: np.ndarray
            One row for each block of phonons [unit-less], see FlightAverages.moments and jump_moments. The functions are
            Legendre polynomials, see field_shape
    """

    shape = field_shape(mode, emission, second_collision)
    odd, even = range(1, 2*shape[0], 2), range(2, 2*shape[1] + 1, 2)
    # Without detailed balance, phonons in pairs with opposite directions: at small Kn most of their noise cancels
    paired = shape[1] > 0
    averages = FlightAverages(num_phonons, *shape, group=2 if paired else 1)
    for start in range(0, num_phonons, chunk):
        num = min(chunk, num_phonons - start)
        _, displacement, _, free, birth, *_ = _trace(num, mode, 1/kn, alpha, emission, rng, 40, 0.5, paired,
                                                       second_collision, k_eta)
        death = birth + displacement[:, 0]*kn
        passed = (death < 0) | (death > 1)
        death = np.mod(death, 1)
        extra = (_legendre(birth, even), _legendre(death, even)) if paired else ()
        # Lengths over the distance of the rows, the same unit for all Knudsen numbers, because modes share the field
        averages.add(np.arange(num), kn*displacement[:, 0], kn*free[:, 0], _legendre(birth, odd), _legendre(death, odd),
                     *extra, jumps=passed)
    return averages.moments(kn**2/3), averages.jump_moments(kn**2/3)


def simulate_ensemble(mode: str, v_g: float, tau_mean: float, L: float, alpha: float, num_phonons: int = 20000,
                      emission: str = "cosine", rng=None, max_time: float = 20.0, time_step: float = 0.005,
                      max_lag: float = 5.0, chunk: int = 2000, re_emission: bool = True,
                      window: float | None = None, second_collision: bool = True,
                      k_eta: float | None = None) -> EnsembleResult:

    """
    Heat current auto-correlation and thermal conductivity of a gray phonon gas between rows of scatterers

    Each phonon starts at a random position in a random direction and flies for an exponentially distributed time (P2
    section 3.2.2, Eqs. 13 and 14), until it scatters inside the crystal. Its energy then leaves the same place in a random
    direction and the path goes on, see endless_paths.py. The conductivity is half the growth rate of <displacement^2> at
    long times, the integral of the auto-correlation over all times, and has no time-step error. All averages are over
    time in the steady state. The auto-correlation is that of the flux averaged over time bins: it is smoothed over one
    time step.

    With re_emission=False the path ends at the first scattering event inside the crystal, as in P2, and the conductivity
    is <displacement^2> / (2 tau_mean). It is then too high across the rows, unless Kn is large.

    Paths are long for small Kn, their number of flights grows as 1/Kn^2. phonon_spectrum.suppression_table gets the same
    conductivity from single flights.

    :arg
        mode: str
            "SpecWall", "DiffWall", "SpecCyli" or "DiffCyli"
        v_g: float
            Group velocity [length/time]
        tau_mean: float
            Mean lifetime [time]
        L: float
            Distance between the rows (d in P2) [length]. The Knudsen number is v_g*tau_mean/L
        alpha: float
            Reflection probability of a wall, or pore diameter over pore spacing of a palisade [unit-less], 0 to 1
        num_phonons: int
            Number of phonons, 20,000 in P2
        emission: str
            Law for the direction after a diffuse reflection, "cosine" or "uniform", see
            ray_tracing.random_half_space_direction. Ignored by the specular modes
        rng: None, int or np.random.Generator
            Generator or its seed. None takes a new seed from the operating system
        max_time: float
            Longest lifetime that is followed, in units of tau_mean [unit-less]. Not used with re_emission
        time_step: float
            Width of the time bins, in units of tau_mean [unit-less]
        max_lag: float
            Longest correlation time that is returned, in units of tau_mean [unit-less]. With re_emission the
            correlation can last longer than that; "spectrum" is the transform of the part that is returned
        chunk: int
            Number of phonons held in memory together
        re_emission: bool
            True emits the energy of a phonon again where it scatters inside the crystal. False loses it
        window: float
            Only for re_emission: time after which the flux has forgotten its past, in units of tau_mean [unit-less]. A
            path lasts 5 windows. Default: endless_paths.default_window. Compare kappa_half with kappa to check it
        second_collision: bool
            Only for the palisades: True follows a phonon from cylinder to cylinder until it leaves the row. False stops
            after the first collision, as in P2: heat then gets through cylinders that touch. See palisade.py
        k_eta: float
            Only for the diffuse modes: wave number times rms roughness of the surfaces [unit-less]. Each collision is then
            specular with a probability that depends on the angle, see rough_surface.py. 0 is a mirror, and np.inf or None is
            diffuse
    :returns
        result: EnsembleResult
    """

    check_scatterers(mode, alpha, emission, k_eta)
    rng = np.random.default_rng(rng)

    num_bins = int(round(max_time/time_step))
    num_lags = min(int(round(max_lag/time_step)) + 1, num_bins)
    size = 2**int(np.ceil(np.log2(2*num_bins)))  # Zero padding, so that the correlation is not periodic

    if re_emission:
        inv_kn = L/(v_g*tau_mean)
        window = default_window(1/inv_kn) if window is None else window
        mean = average(lambda recorder, num: _trace_endless(recorder, num, mode, inv_kn, alpha, emission, rng,
                                                               second_collision=second_collision, k_eta=k_eta),
                       num_phonons, chunk, window, time_step, num_lags)
        acf, acf_se = mean.acf[0][:, 0], mean.acf[1][:, 0]
        both_signs = np.zeros(size)
        both_signs[:num_lags] = acf
        both_signs[-num_lags + 1:] = acf[:0:-1]
        unit = v_g**2*tau_mean
        return EnsembleResult(
            time=np.arange(num_lags)*time_step*tau_mean, acf=acf*v_g**2, acf_se=acf_se*v_g**2,
            kappa_time=np.concatenate([[0], np.cumsum((acf[1:] + acf[:-1])/2*time_step)])*unit,
            kappa=mean.kappa[0]*unit, kappa_se=mean.kappa[1]*unit,
            kappa_cv=mean.kappa_cv[0]*unit, kappa_cv_se=mean.kappa_cv[1]*unit,
            v_squared=mean.v_squared[0], v_squared_se=mean.v_squared[1],
            frequency=np.arange(size//2 + 1)/(size*time_step*tau_mean),
            spectrum=np.fft.rfft(both_signs).real*time_step*unit,
            window=window*tau_mean, kappa_half=mean.half[0]*unit, kappa_half_se=mean.half[1]*unit)

    acf, acf_sq, spectrum = np.zeros(num_lags), np.zeros(num_lags), np.zeros(size//2 + 1)
    displacement, v_squared, free = [], [], []

    for start in range(0, num_phonons, chunk):
        num = min(chunk, num_phonons - start)
        flux, dr, v2, dr_free, *_ = _trace(num, mode, L/(v_g*tau_mean), alpha, emission, rng, num_bins, time_step,
                                         second_collision=second_collision, k_eta=k_eta)
        power = np.abs(np.fft.rfft(flux, size, axis=1))**2*time_step
        one = np.fft.irfft(power, size, axis=1)[:, :num_lags]
        acf += one.sum(axis=0)
        acf_sq += (one**2).sum(axis=0)
        spectrum += power.sum(axis=0)*time_step
        displacement.append(dr)
        v_squared.append(v2)
        free.append(dr_free)

    def standard_error(values):
        return values.std(axis=0, ddof=1)/np.sqrt(num_phonons)

    acf /= num_phonons
    acf_se = np.sqrt(np.maximum(acf_sq/num_phonons - acf**2, 0)/(num_phonons - 1))
    kappa_one = np.concatenate(displacement)**2/2
    kappa_cv, kappa_cv_se = _control_variate(kappa_one, np.concatenate(free)**2/2, expected=1/3)
    v_squared = np.concatenate(v_squared)

    increments = (acf[1:] + acf[:-1])/2*time_step
    return EnsembleResult(
        time=np.arange(num_lags)*time_step*tau_mean,
        acf=acf*v_g**2,
        acf_se=acf_se*v_g**2,
        kappa_time=np.concatenate([[0], np.cumsum(increments)])*v_g**2*tau_mean,
        kappa=kappa_one.mean(axis=0)*v_g**2*tau_mean,
        kappa_se=standard_error(kappa_one)*v_g**2*tau_mean,
        kappa_cv=kappa_cv*v_g**2*tau_mean,
        kappa_cv_se=kappa_cv_se*v_g**2*tau_mean,
        v_squared=v_squared.mean(axis=0),
        v_squared_se=standard_error(v_squared),
        frequency=np.arange(size//2 + 1)/(size*time_step*tau_mean),
        spectrum=spectrum/num_phonons*v_g**2*tau_mean)
