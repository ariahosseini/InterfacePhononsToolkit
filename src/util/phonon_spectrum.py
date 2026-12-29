"""
Conductivity and heat current auto-correlation of a full phonon spectrum between rows of scatterers

The "multi-gray" model of P3 section 5: every phonon mode is a gray gas of its own, and the modes are summed. A gray gas
between rows a distance d apart depends only on its Knudsen number Kn = v*tau/d once time is measured in lifetimes, so
the Monte Carlo ray tracing runs once per Knudsen number and not once per mode (suppression_table). Each mode is then
looked up in that table (multigray_conductivity, multigray_acf).

What the model contains: the lifetimes. A phonon-phonon scattering event ends the life of a phonon, so three-phonon (or
higher) scattering is included to the extent that the lifetimes include it. What it leaves out: correlations across such
an event (this is the relaxation time approximation, so normal scattering resists the heat flow like Umklapp scattering),
any effect of the pores on the lifetimes, and anisotropy: a mode travels in all directions at its speed |v|, as in P3.

The volume of the pores is not included either. The mean-field rows have none. For pores with the volume fraction phi,
multiply the results by (1 - phi): that is S_V in P3 Eq. 11. P3 Eq. 10 prints phi in its place, which contradicts Eq. 11
and Fig. 7(b), where the suppression at small Kn is close to 1.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.

Units: SI throughout, frequencies excepted where the name says THz.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from .phonon_ensemble import simulate_ensemble

BOLTZMANN = 1.380649e-23  # [J/K]
ELECTRONVOLT = 1.602176634e-19  # [J]


@dataclass
class PhononSpectrum:

    """
    One entry per phonon mode, arrays of the same shape (n,)

    heat_capacity: contribution of the mode to the volumetric heat capacity [J/(m^3 K)]. It includes the weight of the
        mode, so the sum is the heat capacity of the crystal
    speed: magnitude of the group velocity [m/s]
    lifetime: mean lifetime [s]. Zero for modes that carry no heat
    """

    heat_capacity: np.ndarray
    speed: np.ndarray
    lifetime: np.ndarray

    def __post_init__(self):
        arrays = [np.asarray(values, dtype=float).ravel() for values in (self.heat_capacity, self.speed, self.lifetime)]
        if len({len(values) for values in arrays}) != 1:
            raise ValueError(f"the arrays have different lengths: {[len(values) for values in arrays]}")
        if not all(np.all(np.isfinite(values)) and np.all(values >= 0) for values in arrays):
            raise ValueError("heat capacities, speeds and lifetimes must be finite and not negative")
        self.heat_capacity, self.speed, self.lifetime = arrays

    @property
    def mean_free_path(self) -> np.ndarray:
        """v*tau of each mode [m], shape (n,)"""
        return self.speed*self.lifetime

    @property
    def kappa(self) -> np.ndarray:
        """Bulk conductivity of each mode, C v^2 tau / 3 [W/(m K)], shape (n,)"""
        return self.heat_capacity*self.speed**2*self.lifetime/3


def load_phono3py(path, temperature: float, classical: bool = False) -> PhononSpectrum:

    """
    Read the spectrum from the kappa-m*.hdf5 file that phono3py writes. Needs h5py, but not phono3py

    phono3py gives the linewidth gamma in THz, not angular, and tau = 1/(2 * 2 pi gamma). If the file has a linewidth for
    isotope scattering, it is added. Any other scattering that phono3py was asked for, such as boundary scattering, is
    not. For a file from phono3py's direct solution the result is still that of the relaxation time approximation. The
    sum of PhononSpectrum.kappa is the mean of the xx, yy and zz components in the file.

    :arg
        path: str or path
            The hdf5 file
        temperature: float
            One of the temperatures in the file [K]
        classical: bool
            Give every mode the heat capacity k_B, as in classical molecular dynamics (P3 below Eq. 9). The lifetimes
            remain those in the file
    :returns
        spectrum: PhononSpectrum
    """

    import h5py

    with h5py.File(path, "r") as file:
        temperatures = file["temperature"][:]
        index = int(np.argmin(np.abs(temperatures - temperature)))
        if abs(temperatures[index] - temperature) > 1e-3:
            raise ValueError(f"{path} has no temperature {temperature} K, only {temperatures}")
        gamma = file["gamma"][index]  # [THz], shape (q, band)
        if "gamma_isotope" in file:
            gamma = gamma + file["gamma_isotope"][:]
        capacity = file["heat_capacity"][index]  # [eV/K] per mode
        velocity = file["group_velocity"][:]  # [THz angstrom] = [100 m/s], shape (q, band, 3)
        weight = file["weight"][:]
        # The factor is (THz angstrom)^2 eV / (2 pi THz) / volume in SI units, which gives the volume of the unit cell
        volume = (1e12*1e-10)**2*ELECTRONVOLT/(2*np.pi*1e12)/file["kappa_unit_conversion"][()]  # [m^3]

    if gamma.shape != capacity.shape:
        raise ValueError(f"gamma has the shape {gamma.shape}, expected {capacity.shape} (grid points, bands)")

    if classical:
        capacity = np.full_like(capacity, BOLTZMANN/ELECTRONVOLT)
    capacity = capacity*ELECTRONVOLT*weight[:, None]/(weight.sum()*volume)
    lifetime = np.divide(1e-12, 4*np.pi*gamma, out=np.zeros_like(gamma), where=gamma > 0)
    return PhononSpectrum(capacity, np.linalg.norm(velocity, axis=-1)*100, lifetime)


@dataclass
class SuppressionTable:

    """
    Result of the ray tracing for one row of scatterers, against the Knudsen number

    kn: Knudsen numbers, ascending [unit-less], shape (m,)
    suppression, suppression_se: S(Kn) = kappa_x/kappa_bulk of a gray gas (P3 Eq. 10 without the volume factor) and its
        standard error [unit-less], shape (m,). At small alpha*Kn only a handful of phonons meet a scatterer. The
        suppression is then close to 1, and its standard error is a rough estimate
    lag: correlation times over the mean lifetime, each row with its own [unit-less], shape (m, n)
    acf, acf_se: auto-correlation of the flux along x over the bulk value at time 0 (A of P3 Eq. 9) and its standard
        error [unit-less], shape (m, n)
    """

    kn: np.ndarray
    suppression: np.ndarray
    suppression_se: np.ndarray
    lag: np.ndarray
    acf: np.ndarray
    acf_se: np.ndarray


def suppression_table(mode: str, alpha: float, kn=None, num_phonons: int = 20000, emission: str = "uniform",
                      rng=None, correlation: bool = True, time_step: float = 0.04,
                      max_lag: float = 8.0) -> SuppressionTable:

    """
    Run the ray tracing of phonon_ensemble.simulate_ensemble over a range of Knudsen numbers

    There are two runs for each Knudsen number: one for the suppression, which needs no time grid, and one for the
    auto-correlation. At large Knudsen numbers the auto-correlation falls within a small part of a lifetime, so the time
    grid gets finer. To keep the cost the same, that run then has fewer phonons, num_phonons*10/Kn above Kn = 10. They
    meet many rows each.

    :arg
        mode, alpha, num_phonons, emission: see simulate_ensemble. num_phonons is for each Knudsen number
        kn: array_like
            Knudsen numbers [unit-less]. Default: 41 values from 0.01 to 1000, evenly spaced on a logarithmic scale
        rng: None, int or np.random.Generator
            Generator or its seed. All runs get independent random numbers
        correlation: bool
            False leaves out the auto-correlation, which takes most of the time. The table then has no lags
        time_step: float
            Time resolution of the auto-correlation, over the time d/v that a phonon needs from row to row [unit-less].
            It is never coarser than 0.01 mean lifetimes
        max_lag: float
            Longest correlation time over the mean lifetime [unit-less]
    :returns
        table: SuppressionTable
    """

    kn = np.logspace(-2, 3, 41) if kn is None else np.unique(np.asarray(kn, dtype=float))
    if kn.size == 0 or not kn[0] > 0:
        raise ValueError("Knudsen numbers must be positive")
    rng = np.random.default_rng(rng)

    rows = []
    for value in kn:
        run = simulate_ensemble(mode, 1.0, 1.0, 1/value, alpha, num_phonons, emission, rng, time_step=0.5)
        rows.append([3*run.kappa_cv[0], 3*run.kappa_cv_se[0], np.empty(0), np.empty(0), np.empty(0)])
        if not correlation:
            continue
        step = min(time_step/value, 0.01)
        few = max(int(num_phonons*min(1, 10/value)), 10)
        run = simulate_ensemble(mode, 1.0, 1.0, 1/value, alpha, few, emission, rng, time_step=step,
                                max_lag=max_lag, chunk=max(int(4e6*step/20), 1))
        keep = _thin(len(run.time))
        rows[-1][2:] = run.time[keep], 3*run.acf[keep], 3*run.acf_se[keep]

    # The number of lags differs between the rows. Repeating the last one fills them up and changes nothing
    length = max(len(row[2]) for row in rows)
    lag, acf, acf_se = (np.array([np.pad(row[i], (0, length - len(row[i])), mode="edge") if correlation else row[i]
                                  for row in rows]) for i in (2, 3, 4))
    suppression = np.array([row[0] for row in rows])
    if not np.all(suppression > 0):
        raise ValueError("too few phonons for a positive suppression at every Knudsen number")
    return SuppressionTable(kn, suppression, np.array([row[1] for row in rows]), lag, acf, acf_se)


def _thin(num: int) -> np.ndarray:

    """
    Indices of the lags to keep out of "num": the first 500, then steps that grow in proportion to the lag, by 1 %
    """

    if num <= 500:
        return np.arange(num)
    later = np.geomspace(500, num - 1, int(np.ceil(np.log((num - 1)/500)/0.01)) + 1)
    return np.unique(np.append(np.arange(500), np.round(later).astype(int)))


def _bracket(table: SuppressionTable, kn: np.ndarray):

    """
    Rows of the table below and above each Knudsen number, and the weight of the upper one, linear in log(Kn). Outside
    the table both are the row at the end
    """

    if len(table.kn) == 1:
        zero = np.zeros(len(kn), dtype=int)
        return zero, zero, np.zeros(len(kn))
    inside = np.clip(kn, table.kn[0], table.kn[-1])
    upper = np.clip(np.searchsorted(table.kn, inside), 1, len(table.kn) - 1)
    lower = upper - 1
    weight = np.log(inside/table.kn[lower])/np.log(table.kn[upper]/table.kn[lower])
    return lower, upper, weight


def _suppression(table: SuppressionTable, kn: np.ndarray):

    """
    S at each Knudsen number, shape (n,), and its derivative by each row of the table, as (rows, derivatives) pairs

    The scattering strength C of P2 Eq. 1, 1/S = 1 + C Kn, changes slowly with Kn and is interpolated in its place. A
    constant C beyond the ends of the table gives the right limits, S -> 1 and S ~ 1/Kn.
    """

    lower, upper, weight = _bracket(table, kn)
    strength = (1/table.suppression - 1)/table.kn
    value = 1/(1 + kn*((1 - weight)*strength[lower] + weight*strength[upper]))

    def derivative(rows, share):
        return share*value**2*kn/(table.kn[rows]*table.suppression[rows]**2)

    return value, ((lower, derivative(lower, 1 - weight)), (upper, derivative(upper, weight)))


def _mode_knudsen(spectrum: PhononSpectrum, spacing: float):

    """
    Indices of the modes that carry heat, and their Knudsen numbers for rows "spacing" [m] apart
    """

    if not spacing > 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    carries = np.flatnonzero((spectrum.mean_free_path > 0) & (spectrum.heat_capacity > 0))
    return carries, spectrum.mean_free_path[carries]/spacing


def mode_suppression(spectrum: PhononSpectrum, table: SuppressionTable, spacing: float) -> np.ndarray:

    """
    Suppression S(Kn) of each mode, the quantity of P3 Fig. 7(e, f) without the volume factor [unit-less], shape (n,)

    Modes that carry no heat have the value 1.

    :arg
        spacing: float
            Distance d between the rows of scatterers [m]
    """

    carries, kn = _mode_knudsen(spectrum, spacing)
    values = np.ones(len(spectrum.speed))
    values[carries] = _suppression(table, kn)[0]
    return values


def multigray_conductivity(spectrum: PhononSpectrum, table: SuppressionTable, spacing: float):

    """
    Conductivity along x, across the rows of scatterers: the sum of C v^2 tau S(v tau/d) / 3 over the modes

    The standard error is that of the Monte Carlo table. It does not include the interpolation between Knudsen numbers,
    which is off by about 0.1 % with the default ones, and up to 1 % where walls reflect everything (alpha = 1).

    :arg
        spacing: float
            Distance d between the rows of scatterers [m]
    :returns
        kappa, kappa_se: float
            Conductivity and its standard error [W/(m K)]
    """

    carries, kn = _mode_knudsen(spectrum, spacing)
    bulk = spectrum.kappa[carries]
    value, derivatives = _suppression(table, kn)
    by_row = sum(np.bincount(rows, bulk*slope, minlength=len(table.kn)) for rows, slope in derivatives)
    return float(np.sum(bulk*value)), float(np.sqrt(np.sum((by_row*table.suppression_se)**2)))


def multigray_acf(spectrum: PhononSpectrum, table: SuppressionTable, spacing: float, time):

    """
    Heat current auto-correlation along x of the whole spectrum: P3 Eq. 9 without its prefactor k_B T^2/V

    Its integral over the time is the conductivity [W/(m K)], with more noise than multigray_conductivity.

    Between two rows of the table, the auto-correlation without the decay exp(-time/lifetime) is interpolated at the same
    distance of travel, v*time/d. For rows that keep the gas isotropic this decayless part does not depend on Kn at all.
    Modes beyond the ends of the table: below, the row at the end is read at the same time/lifetime. Above, the mode is
    given the longest mean free path in the table. After the longest lag in the table, the auto-correlation counts as 0.

    :arg
        spacing: float
            Distance d between the rows of scatterers [m]
        time: array_like
            Correlation times [s], shape (n,)
    :returns
        acf, acf_se: np.ndarray
            Auto-correlation and an upper limit to its standard error [W/(m K s)], shape (n,)
    """

    if table.lag.shape[1] == 0:
        raise ValueError("this table was made without the auto-correlation")
    time = np.atleast_1d(np.asarray(time, dtype=float))
    carries, kn = _mode_knudsen(spectrum, spacing)
    amplitude = spectrum.heat_capacity[carries]*spectrum.speed[carries]**2/3
    lower, upper, weight = _bracket(table, kn)
    kn_used = np.minimum(kn, table.kn[-1])
    lifetime = kn_used*spacing/spectrum.speed[carries]

    acf, variance = np.zeros(len(time)), np.zeros(len(time))
    for row, kn_row in enumerate(table.kn):
        total, error = np.zeros(len(time)), np.zeros(len(time))
        for rows, share in ((lower, 1 - weight), (upper, weight)):
            members = np.flatnonzero((rows == row) & (share > 0))
            for part in np.array_split(members, len(members)//2000 + 1):
                scaled = time[:, None]/lifetime[part]
                # Lag of the row at the same v*time/d, or at the same time/lifetime below the table
                lag = scaled*np.where(kn_used[part] < table.kn[0], 1, kn_used[part]/kn_row)
                factor = amplitude[part]*share[part]*np.exp(lag - scaled)*(lag <= table.lag[row, -1])
                total += np.sum(factor*np.interp(lag, table.lag[row], table.acf[row]), axis=1)
                error += np.sum(factor*np.interp(lag, table.lag[row], table.acf_se[row]), axis=1)
        acf += total
        variance += error**2
    return acf, np.sqrt(variance)


def cumulative_conductivity(spectrum: PhononSpectrum, table: SuppressionTable = None, spacing: float = None):

    """
    Conductivity carried by modes up to a given bulk mean free path (P3 Fig. 7(d))

    :arg
        table, spacing:
            Scatterers and the distance between their rows [m]. Without them the result is that of the bulk
    :returns
        mean_free_path: np.ndarray
            Bulk mean free paths, ascending [m], shape (n,)
        kappa: np.ndarray
            Cumulative conductivity along x [W/(m K)], shape (n,). Divide by sum(spectrum.kappa) for P3 Fig. 7(d)
    """

    kappa = spectrum.kappa
    if table is not None:
        kappa = kappa*mode_suppression(spectrum, table, spacing)
    order = np.argsort(spectrum.mean_free_path)
    return spectrum.mean_free_path[order], np.cumsum(kappa[order])


def matthiessen_suppression(kn, beta_d: float, beta_b: float = None, kn_x: float = None):

    """
    Suppression by Matthiessen's rule, S = beta/(Kn + beta): P3 Eq. 11 without the factor S_V = 1 - phi

    With beta_b and kn_x, beta crosses over from beta_d in the diffusive to beta_b in the ballistic regime (P3 Eq. 12):

        beta(Kn) = (kn_x beta_d + Kn beta_b)/(kn_x + Kn)

    :arg
        kn: array_like
            Knudsen number [unit-less]
        beta_d, beta_b: float
            Mean free path for scattering at the pores, over the distance d between their rows [unit-less]
        kn_x: float
            Knudsen number of the crossover, K_X [unit-less]
    """

    if (beta_b is None) != (kn_x is None):
        raise ValueError("beta_b and kn_x go together")
    kn = np.asarray(kn, dtype=float)
    beta = beta_d if kn_x is None else (kn_x*beta_d + kn*beta_b)/(kn_x + kn)
    return beta/(kn + beta)


def fit_matthiessen(table: SuppressionTable, crossover: bool = False):

    """
    Fit of matthiessen_suppression to a table, every point with the same weight

    :arg
        crossover: bool
            False: one constant beta (P3 Eq. 11). True: beta_d, beta_b and kn_x (P3 Eq. 12)
    :returns
        parameters, errors: np.ndarray
            (beta,) or (beta_d, beta_b, kn_x) and their standard errors from the scatter about the fit [unit-less]
        rms: float
            Root mean square residual [unit-less]. Compare it with table.suppression_se to see whether the form fits
    """

    start = [0.5, 0.5, 1.0] if crossover else [0.5]

    def model(kn, *log_parameters):
        return matthiessen_suppression(kn, *np.exp(log_parameters))

    fit, covariance = curve_fit(model, table.kn, table.suppression, p0=np.log(start))
    parameters = np.exp(fit)
    residual = model(table.kn, *fit) - table.suppression
    return parameters, parameters*np.sqrt(np.diag(covariance)), float(np.sqrt(np.mean(residual**2)))
