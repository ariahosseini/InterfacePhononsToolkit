"""
Event-based Monte Carlo ray tracing of many phonons at once, for the four mean-field scattering models of P2

ray_tracing.py steps one phonon along a time grid. This module moves an array of phonons from one row of scatterers to
the next, so the flight times are exact and parameter sweeps are affordable. The physics is the same, and the tests check
the two against each other and against scattering_limits.py.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.

Units: any consistent set, as in ray_tracing.py. With time in ps and length in nm, velocities are in nm/ps (= km/s).
Rows of scatterers are normal to x; the pores of the palisade models are along y.
"""

from dataclasses import dataclass

import numpy as np

from .ray_tracing import check_emission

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
        lifetimes at birth is removed, see _control_variate [velocity^2 * time], shape (3,)
    v_squared, v_squared_se: time average of the squared velocity along x, y, z over v_g^2 [unit-less], shape (3,).
        1/3 each when the scatterers leave an isotropic phonon gas isotropic
    frequency: frequency, not angular [1/time], shape (m,)
    spectrum: Fourier transform of acf over both signs of the correlation time [velocity^2 * time], shape (m,)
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


def scatter(direction: np.ndarray, mode: str, alpha: float, emission: str, rng) -> np.ndarray:

    """
    Directions of travel after phonons have met one row of scatterers

    Walls: reflected with probability alpha, else unchanged (P2 section 3.2.2). Palisades: transmission probability P2
    Eq. 36, angle of incidence beta drawn from P(beta) with the limits of Eqs. 37 and 38, with |cos(chi)| for the printed
    cos(chi) so that phonons moving to -x are covered. Specular: Eq. 39. Diffuse: new direction about the normal at the
    angle chi + pi - beta (SI D).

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
    :returns
        direction: np.ndarray
            New unit vectors [unit-less], shape (n, 3)
    """

    direction = direction.copy()

    if mode in ("SpecWall", "DiffWall"):
        hit = rng.random(len(direction)) < alpha
        if mode == "SpecWall":
            direction[hit, 0] *= -1
        else:
            normal = np.zeros((hit.sum(), 3))
            normal[:, 0] = -np.sign(direction[hit, 0])
            direction[hit] = _emit(normal, emission, rng)
        return direction

    if alpha == 0:
        return direction

    chi = np.arctan2(direction[:, 2], direction[:, 0])
    hit = rng.random(len(direction)) < alpha/np.abs(np.cos(chi))
    chi = chi[hit]
    cos = np.abs(np.cos(chi))

    # Limits of sin(beta). They are -1 and 1 unless the neighbouring cylinder casts a shadow (cos < alpha)
    limit = np.maximum(1 - 2*cos/alpha, -1)
    limit[cos >= alpha] = -1
    side = np.where(np.sin(chi)*np.cos(chi) >= 0, 1, -1)
    beta = np.arcsin(side*(limit + rng.random(len(chi))*(1 - limit)))

    if mode == "SpecCyli":
        in_plane = np.hypot(direction[hit, 0], direction[hit, 2])
        direction[hit, 0] = in_plane*np.cos(chi + np.pi - 2*beta)
        direction[hit, 2] = in_plane*np.sin(chi + np.pi - 2*beta)
    else:
        angle = chi + np.pi - beta
        direction[hit] = _emit(np.column_stack([np.cos(angle), np.zeros(len(angle)), np.sin(angle)]), emission, rng)
    return direction


def _trace(num: int, mode: str, inv_kn: float, alpha: float, emission: str, rng, num_bins: int, time_step: float):

    """
    Follow "num" phonons from birth to annihilation, in units where v_g = tau_mean = 1 and rows are "inv_kn" apart

    :returns
        flux: np.ndarray
            x velocity averaged over each time bin of width "time_step" [unit-less], shape (num, num_bins)
        displacement: np.ndarray
            From birth to annihilation [unit-less], shape (num, 3)
        v_squared: np.ndarray
            Time integral of the squared velocity components [unit-less], shape (num, 3)
        free: np.ndarray
            Displacement of the same phonons if nothing scattered them [unit-less], shape (num, 3)
    """

    direction = _isotropic(num, rng)
    life = np.minimum(rng.exponential(1.0, num), num_bins*time_step*(1 - 1e-12))
    free = direction*life[:, None]
    x = rng.uniform(0, inv_kn, num)  # Position between two rows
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
        new = scatter(v[survives], mode, alpha, emission, rng)
        add_step(alive, now[alive], new[:, 0] - direction[alive, 0])
        direction[alive] = new
        with np.errstate(divide="ignore"):
            flight = inv_kn/np.abs(new[:, 0])  # The next row is one spacing away on either side

    return np.cumsum(steps, axis=1)[:, :num_bins], displacement, v_squared, free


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


def simulate_ensemble(mode: str, v_g: float, tau_mean: float, L: float, alpha: float, num_phonons: int = 20000,
                      emission: str = "uniform", rng=None, max_time: float = 20.0, time_step: float = 0.005,
                      max_lag: float = 5.0, chunk: int = 2000) -> EnsembleResult:

    """
    Heat current auto-correlation and thermal conductivity of a gray phonon gas between rows of scatterers

    Each phonon starts at a random position in a random direction and lives for an exponentially distributed time (P2
    section 3.2.2, Eqs. 13 and 14). The conductivity is <displacement^2> / (2 tau_mean), the integral of the
    auto-correlation over all times, and has no time-step error. The auto-correlation is that of the flux averaged over
    time bins: it is smoothed over one time step.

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
            Law for the direction after a diffuse reflection, "uniform" or "cosine", see
            ray_tracing.random_half_space_direction. Ignored by the specular modes
        rng: None, int or np.random.Generator
            Generator or its seed. None takes a new seed from the operating system
        max_time: float
            Longest lifetime that is followed, in units of tau_mean [unit-less]
        time_step: float
            Width of the time bins, in units of tau_mean [unit-less]
        max_lag: float
            Longest correlation time that is returned, in units of tau_mean [unit-less]
        chunk: int
            Number of phonons held in memory together
    :returns
        result: EnsembleResult
    """

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be between 0 and 1, not {alpha}")
    check_emission(emission)
    rng = np.random.default_rng(rng)

    num_bins = int(round(max_time/time_step))
    num_lags = min(int(round(max_lag/time_step)) + 1, num_bins)
    size = 2**int(np.ceil(np.log2(2*num_bins)))  # Zero padding, so that the correlation is not periodic
    acf, acf_sq, spectrum = np.zeros(num_lags), np.zeros(num_lags), np.zeros(size//2 + 1)
    displacement, v_squared, free = [], [], []

    for start in range(0, num_phonons, chunk):
        num = min(chunk, num_phonons - start)
        flux, dr, v2, dr_free = _trace(num, mode, L/(v_g*tau_mean), alpha, emission, rng, num_bins, time_step)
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
