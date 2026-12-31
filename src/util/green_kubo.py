"""
Heat current auto-correlation (HCACF) and thermal conductivity from the heat current of equilibrium molecular dynamics,
in the same units and with the same average over time as the ray tracing, so that the two can be laid over each other

    kappa_x = V/(k_B T^2) * integral of <J_x(0) J_x(t)> dt        (P1 Eq. 1, P3 Eq. 1)

The auto-correlation here is the integrand with its prefactor, A(t) = V/(k_B T^2) <J_x(0) J_x(t)> [W/(m K s)]. This is what
phonon_spectrum.spectrum_acf and pore_ray_tracing.pore_spectrum_acf return. For classical phonons without pores it starts at
the sum of C v^2/3 over all modes, so no curve has to be divided by its own start.

At short times MD has more than that: the current of atoms has parts that oscillate at up to twice the highest frequency of
the crystal, which carry no heat. The start of an MD curve therefore depends on the sampling and on the smoothing, and dividing
by it changes the depth of a dip. "heat_current_acf" averages the current over a time step, as the ray tracing does.

P1 is de Sousa Oliveira et al., Physical Review B 102, 205405 (2020), arXiv:2011.03404v1.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import angstrom, elementary_charge, k, pico
from scipy.fft import irfft, next_fast_len, rfft

EV_ANGSTROM_PER_PS = elementary_charge*angstrom/pico  # LAMMPS "metal" units of J*V, in W m


def read_current(files) -> tuple[np.ndarray, np.ndarray]:

    """
    Read the parts of one run, as fix ave/time of LAMMPS writes them, and join them

    :arg
        files: iterable of paths
            Tables with the step in the first column. The last line of a part may be the first line of the next one
    :returns
        step: np.ndarray
            Number of the time step, evenly spaced [unit-less], shape (n,)
        current: np.ndarray
            The other columns, in the units of the files, shape (n, m)
    """

    parts = [np.loadtxt(file, ndmin=2) for file in files]
    if not parts:
        raise ValueError("no files")
    table = np.concatenate([part for part in parts if part.size])
    step, first = np.unique(table[:, 0], return_index=True)
    gaps = np.diff(step)
    if len(gaps) and np.any(gaps != gaps[0]):
        raise ValueError(f"steps are missing after step {step[np.argmax(gaps != gaps[0])]:.0f}")
    return step.astype(int), table[first, 1:]


def correlate(current, num_lags: int) -> np.ndarray:

    """
    Auto-correlation <J(0) J(t)> of each column at the lags 0 to num_lags - 1, each averaged over all pairs that are that far
    apart. The mean of J is not taken off, because it is zero in equilibrium

    :arg
        current: np.ndarray
            Evenly spaced values [any unit], shape (n, m)
        num_lags: int
            Up to n
    :returns
        acf: np.ndarray
            [unit of the current, squared], shape (num_lags, m)
    """

    current = np.asarray(current, dtype=float)
    n = len(current)
    if not 0 < num_lags <= n:
        raise ValueError(f"num_lags must be between 1 and {n}, not {num_lags}")
    size = next_fast_len(n + num_lags, real=True)  # Zeros at the end, or late values would meet early ones
    spectrum = rfft(current, size, axis=0)
    return irfft(np.abs(spectrum)**2, size, axis=0)[:num_lags]/(n - np.arange(num_lags))[:, None]


@dataclass
class CurrentCorrelation:

    """
    Mean over all segments of all runs. "_se" is the standard error from the scatter of the segments

    time: correlation time [s], shape (n,)
    acf, acf_se: A(t) for the current averaged over one step of "time" [W/(m K s)], shape (n, m)
    kappa, kappa_se: integral of A from 0 to "time", without that average [W/(m K)], shape (n, m)
    num_segments: number of segments
    """

    time: np.ndarray
    acf: np.ndarray
    acf_se: np.ndarray
    kappa: np.ndarray
    kappa_se: np.ndarray
    num_segments: int


def heat_current_acf(runs, sampling: float, volume: float, temperature: float, max_time: float, step: float,
                     segment: float | None = None, unit: float = EV_ANGSTROM_PER_PS) -> CurrentCorrelation:

    """
    HCACF and conductivity from the heat current of one or more equilibrium runs of the same system

    :arg
        runs: list of np.ndarray
            J*V, the current times the volume, one array per run, evenly spaced in time [unit], shapes (n_i, m). Each column is
            correlated with itself
        sampling: float
            Time between two values of J*V [s]
        volume: float
            Volume that the conductivity refers to [m^3]. For the conductivity per volume of solid, which the ray tracing
            gives, this is the volume without the pores
        temperature: float
            [K]
        max_time: float
            Longest correlation time [s]
        step: float
            Distance of the points of the auto-correlation, a multiple of "sampling" [s]. The current is averaged over it
        segment: float
            Each run is cut into pieces of this length, which count as independent [s]. Default: 10 max_time, or the shortest
            run if that is less
        unit: float
            Unit of J*V [W m]. Default: eV*angstrom/ps, the metal units of LAMMPS
    :returns
        result: CurrentCorrelation
    """

    runs = [np.asarray(run, dtype=float) for run in runs]
    every, num = round(step/sampling), round(max_time/step)
    if every < 1 or not np.isclose(every*sampling, step):
        raise ValueError("step must be a multiple of sampling")
    lags = (num + 1)*every
    size = min(min(len(run) for run in runs), round((10*max_time if segment is None else segment)/sampling))
    if size <= lags:
        raise ValueError(f"runs and segments must be longer than max_time + step, {(num + 1)*step:.3g} s")

    # The auto-correlation of a running mean over "every" values is that of the values, averaged with a triangular window
    offset = np.arange(1 - every, every)
    window = (every - np.abs(offset))/every**2
    points = np.arange(num + 1)*every
    scale = unit**2/(volume*k*temperature**2)

    acf, kappa = [], []
    for run in runs:
        for start in range(0, len(run) - size + 1, size):
            fine = scale*correlate(run[start:start + size], lags)
            acf.append(np.einsum("j,ijk->ik", window, fine[np.abs(points[:, None] + offset)]))
            integral = np.zeros_like(fine)
            integral[1:] = np.cumsum(fine[1:] + fine[:-1], axis=0)*sampling/2
            kappa.append(integral[points])

    def mean_and_error(values):
        values = np.array(values)
        error = values.std(axis=0, ddof=1)/np.sqrt(len(values)) if len(values) > 1 else np.full(values.shape[1:], np.nan)
        return values.mean(axis=0), error

    return CurrentCorrelation(points*sampling, *mean_and_error(acf), *mean_and_error(kappa), num_segments=len(acf))
