"""
Phonon spectra from phono3py, and their conductivity and heat current auto-correlation between rows of scatterers

phonon_transport.transport is the short way through this module: it makes the table, and gives the conductivity and how the
pores redistribute the heat over the spectrum. load_silicon and load_phono3py give the spectrum.

A gray gas between rows a distance d apart depends only on its Knudsen number Kn = v*tau/d once time is measured in
lifetimes, so the Monte Carlo ray tracing runs once per Knudsen number and not once per mode (suppression_table). Each mode
is then looked up in that table. There are two models:

    re_emission=True (default): where a phonon scatters inside the crystal, its energy is emitted again at the same place,
        in the mode i with a probability in proportion to C_i/tau_i. The modes exchange energy and share one temperature
        field, see temperature_field.py. The conductivity follows from the table (multigray_conductivity), and the
        auto-correlation from paths through the modes (spectrum_acf).
    re_emission=False: the "multi-gray" model of P3 section 5. The path of a phonon ends there, and every mode is a gray gas
        of its own, so conductivities and auto-correlations add up (multigray_conductivity, multigray_acf). This lets too
        much heat through where a dense row lies across the heat flow.

Both contain the lifetimes. A phonon-phonon scattering event ends the flight of a phonon, so three-phonon (or higher)
scattering is included to the extent that the lifetimes include it. Both are relaxation time approximations: the direction
is random after each event, so normal scattering resists the heat flow like Umklapp scattering. normal_scattering.py is an
option that conserves the momentum in normal scattering. They leave out any effect of the pores on the lifetimes, and
anisotropy: a mode travels in all directions at its speed |v|, as in P3.

The volume of the pores is not included either. The mean-field rows have none. For pores with the volume fraction phi,
multiply the results by (1 - phi): that is S_V in P3 Eq. 11. P3 Eq. 10 prints phi in its place, which contradicts Eq. 11
and Fig. 7(b), where the suppression at small Kn is close to 1.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.

Units: SI throughout, except the frequency of the modes, which is in THz and not angular.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from .endless_paths import Gas, flux_correlation
from .phonon_ensemble import _trace_endless, check_scatterers, field_moments, field_shape, simulate_ensemble
from .rough_surface import check_k_eta, mean_specularity
from .temperature_field import carried, conductivity, displacement_only, solve

BOLTZMANN = 1.380649e-23  # [J/K]
ELECTRONVOLT = 1.602176634e-19  # [J]
SILICON = Path(__file__).parent/"data"/"silicon-kappa-m313131.hdf5"  # See load_silicon
SILICON_CELL = 2.71678*np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])  # Vectors of its primitive cell in rows [angstrom]
K_ETA = (0, 0.1, 0.2, 0.3, 0.4, 0.55, 0.75, 1, 1.5, 2.5, 5, np.inf)  # Of a RoughnessTable [unit-less]


@dataclass
class PhononSpectrum:

    """
    One entry per phonon mode, arrays of the same shape (n,)

    heat_capacity: contribution of the mode to the volumetric heat capacity [J/(m^3 K)]. It includes the weight of the
        mode, so the sum is the heat capacity of the crystal
    speed: magnitude of the group velocity [m/s]
    lifetime: mean lifetime [s]. Zero for modes that carry no heat
    frequency: not angular [THz], or None if it is not known. Only "distribution" needs it
    wave_number: length of the wave vector in the first Brillouin zone, 2 pi over the wavelength [rad/m], or None if it is
        not known. Only rough surfaces and interfaces need it
    band: number of the band at each wave vector, from 0 in the order of the frequency, or None if it is not known. Only
        interface_crossing.py uses it
    """

    heat_capacity: np.ndarray
    speed: np.ndarray
    lifetime: np.ndarray
    frequency: np.ndarray | None = field(default=None, kw_only=True)
    wave_number: np.ndarray | None = field(default=None, kw_only=True)
    band: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self):
        arrays = [np.asarray(values, dtype=float).ravel() for values in (self.heat_capacity, self.speed, self.lifetime)]
        if len({len(values) for values in arrays}) != 1:
            raise ValueError(f"the arrays have different lengths: {[len(values) for values in arrays]}")
        if not all(np.all(np.isfinite(values)) and np.all(values >= 0) for values in arrays):
            raise ValueError("heat capacities, speeds and lifetimes must be finite and not negative")
        self.heat_capacity, self.speed, self.lifetime = arrays
        if self.frequency is not None:
            self.frequency = np.asarray(self.frequency, dtype=float).ravel()
            if len(self.frequency) != len(self.speed) or not np.all(np.isfinite(self.frequency)):
                raise ValueError("frequency must be finite and have one entry per mode")
        if self.wave_number is not None:
            self.wave_number = np.asarray(self.wave_number, dtype=float).ravel()
            if len(self.wave_number) != len(self.speed) or not np.all(np.isfinite(self.wave_number) & (self.wave_number >= 0)):
                raise ValueError("wave_number must be finite, not negative, and have one entry per mode")
        if self.band is not None:
            self.band = np.asarray(self.band, dtype=int).ravel()
            if len(self.band) != len(self.speed):
                raise ValueError("band must have one entry per mode")

    @property
    def mean_free_path(self) -> np.ndarray:
        """v*tau of each mode [m], shape (n,)"""
        return self.speed*self.lifetime

    @property
    def kappa(self) -> np.ndarray:
        """Bulk conductivity of each mode, C v^2 tau / 3 [W/(m K)], shape (n,)"""
        return self.heat_capacity*self.speed**2*self.lifetime/3

    def gray(self, mean_free_path: float | None = None) -> "PhononSpectrum":

        """
        One mode in place of all: the option of a single mean free path. It has the bulk conductivity of this spectrum and the
        mean speed v of its modes, weighted by their heat capacity

        :arg
            mean_free_path: float
                For all phonons [m]. Default: 3 kappa/(C v), the kinetic theory with the whole heat capacity C. With a longer
                one the mode has less heat capacity, that of the phonons that carry the heat. No single value gives the right
                conductivity for pores of every size
        """

        kappa, speed = self.kappa.sum(), np.average(self.speed, weights=self.heat_capacity)
        if not kappa > 0:
            raise ValueError("this spectrum carries no heat")
        if mean_free_path is None:
            mean_free_path = 3*kappa/(self.heat_capacity.sum()*speed)
        if not mean_free_path > 0:
            raise ValueError(f"mean_free_path must be positive, not {mean_free_path}")
        return PhononSpectrum([3*kappa/(speed*mean_free_path)], [speed], [mean_free_path/speed])


def wave_vectors(reduced, cell) -> np.ndarray:

    """
    The shortest of the equivalent wave vectors, the one in the first Brillouin zone [rad/m], shape (n, 3)

    :arg
        reduced: array_like
            Wave vectors in units of the reciprocal lattice, "qpoint" of phono3py [unit-less], shape (n, 3)
        cell: array_like
            Vectors of the primitive cell in its rows, as "primitive_cell" in phono3py.yaml [angstrom], shape (3, 3)
    """

    reciprocal = 2e10*np.pi*np.linalg.inv(np.asarray(cell, dtype=float)).T  # Rows [rad/m]
    shifts = np.stack(np.meshgrid(*[range(-2, 3)]*3, indexing="ij"), axis=-1).reshape(-1, 3)
    images = (np.asarray(reduced)[:, None] + shifts) @ reciprocal
    return images[np.arange(len(images)), np.argmin(np.sum(images**2, axis=-1), axis=1)]


def load_phono3py(path, temperature: float, classical: bool = False, isotopes: bool = True, cell=None) -> PhononSpectrum:

    """
    Read the spectrum from the kappa-m*.hdf5 file that phono3py writes. phono3py itself is not needed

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
        isotopes: bool
            False leaves out the scattering by isotopes, as in molecular dynamics with one mass for each element
        cell: array_like
            Vectors of the primitive cell in its rows, as "primitive_cell" in phono3py.yaml [angstrom], shape (3, 3). The
            hdf5 file does not have them. They give the wave numbers, which only rough surfaces and interfaces need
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
        if isotopes and "gamma_isotope" in file:
            gamma = gamma + file["gamma_isotope"][:]
        capacity = file["heat_capacity"][index]  # [eV/K] per mode
        velocity = file["group_velocity"][:]  # [THz angstrom] = [100 m/s], shape (q, band, 3)
        frequency = file["frequency"][:]  # [THz], shape (q, band)
        weight = file["weight"][:]
        reduced = file["qpoint"][:] if cell is not None else None
        # The factor is (THz angstrom)^2 eV / (2 pi THz) / volume in SI units, which gives the volume of the unit cell
        volume = (1e12*1e-10)**2*ELECTRONVOLT/(2*np.pi*1e12)/file["kappa_unit_conversion"][()]  # [m^3]

    if gamma.shape != capacity.shape:
        raise ValueError(f"gamma has the shape {gamma.shape}, expected {capacity.shape} (grid points, bands)")
    wave_number = None
    if cell is not None:
        size = abs(np.linalg.det(cell))*1e-30
        if abs(size/volume - 1) > 0.01:
            raise ValueError(f"the cell has {1e30*size:.4g} cubic angstrom, that of {path} {1e30*volume:.4g}")
        wave_number = np.repeat(np.linalg.norm(wave_vectors(reduced, cell), axis=1), gamma.shape[1])

    if classical:
        capacity = np.full_like(capacity, BOLTZMANN/ELECTRONVOLT)
    capacity = capacity*ELECTRONVOLT*weight[:, None]/(weight.sum()*volume)
    lifetime = np.divide(1e-12, 4*np.pi*gamma, out=np.zeros_like(gamma), where=gamma > 0)
    return PhononSpectrum(capacity, np.linalg.norm(velocity, axis=-1)*100, lifetime, frequency=frequency,
                          wave_number=wave_number, band=np.tile(np.arange(gamma.shape[1]), len(gamma)))


def load_silicon(temperature: float = 300, classical: bool = False, isotopes: bool = True) -> PhononSpectrum:

    """
    Spectrum of silicon with natural isotopes from first principles, at 100, 200, 300, 400, 500 or 600 K

    It comes with the toolkit, in data/silicon-kappa-m313131.hdf5: phono3py 4.16 with the force constants of its example
    Si-PBEsol, on a grid of 31 x 31 x 31 wave vectors, in the relaxation time approximation. The sum of its conductivity is
    124 W/(m K) at 300 K. The measured value is about 148 W/(m K).

    :arg
        temperature, classical, isotopes: see load_phono3py
    """

    return load_phono3py(SILICON, temperature, classical, isotopes, SILICON_CELL)


@dataclass
class SuppressionTable:

    """
    Result of the ray tracing for one row of scatterers, against the Knudsen number

    kn: Knudsen numbers, ascending [unit-less], shape (m,)
    suppression, suppression_se: S(Kn) = kappa_x/kappa_bulk of a gray gas (P3 Eq. 10 without the volume factor) and its
        standard error [unit-less], shape (m,). At small alpha*Kn only a handful of phonons meet a scatterer. The
        suppression is then close to 1, and its standard error is a rough estimate
    lag: correlation times over the mean lifetime, each row with its own [unit-less], shape (m, n). None (n = 0) with
        re_emission
    acf, acf_se: auto-correlation of the flux along x over the bulk value at time 0 (A of P3 Eq. 9) and its standard
        error [unit-less], shape (m, n)
    moments: only with re_emission: averages over flights from which the conductivity of any spectrum follows, see
        temperature_field.py [unit-less], shape (m, blocks of phonons, size)
    jumps: only with re_emission: part of moments[0] that grows as 1/Kn towards smaller Kn [unit-less], shape (blocks, size)
    fields: only with re_emission: number of odd and even functions of the place in "moments"
    """

    kn: np.ndarray
    suppression: np.ndarray
    suppression_se: np.ndarray
    lag: np.ndarray
    acf: np.ndarray
    acf_se: np.ndarray
    moments: np.ndarray | None = None
    jumps: np.ndarray | None = None
    fields: tuple | None = None


@dataclass
class RoughnessTable:

    """
    Suppression tables for surfaces of different roughness, see rough_surface.py

    A mode with the wave number k sees a surface with the rms roughness eta through the product k*eta, so one RoughnessTable
    serves every roughness, and also every spectrum and every size of the same shape.

    k_eta: wave number times roughness, ascending [unit-less], shape (m,). 0 is a mirror and np.inf diffuse
    tables: one SuppressionTable for each, with re_emission
    """

    k_eta: np.ndarray
    tables: list

    @property
    def kn(self) -> np.ndarray:
        """Knudsen numbers [unit-less]"""
        return self.tables[0].kn


def roughness_table(make, k_eta=K_ETA) -> RoughnessTable:

    """
    Table for a spectrum of phonons between rough pores

        table = roughness_table(lambda k_eta: pore_suppression_table(lattice, kn, rng=rng, k_eta=k_eta))
        kappa, kappa_se = multigray_conductivity(silicon, table, lattice.spacing, roughness=0.3e-9)

    :arg
        make: callable
            make(k_eta) gives the SuppressionTable for one value. Use the same generator of random numbers for all of them
        k_eta: array_like
            Wave number times roughness, ascending [unit-less]. Modes beyond the ends are treated like the ends. Between them
            the averages over flights are interpolated linearly in rough_surface.mean_specularity
    """

    k_eta = np.asarray(k_eta, dtype=float)
    check_k_eta(k_eta)
    if k_eta.ndim != 1 or not len(k_eta) or np.any(k_eta[1:] <= k_eta[:-1]):
        raise ValueError("k_eta must ascend")
    tables = [make(value) for value in k_eta]
    if any(table.moments is None for table in tables):
        raise ValueError("a RoughnessTable needs tables with re_emission")
    return RoughnessTable(k_eta, tables)


def spectrum_k_eta(spectrum: PhononSpectrum, roughness: float) -> np.ndarray:

    """
    Wave number times "roughness" [m] for the modes of the Gas in correlation_of_spectrum [unit-less]
    """

    return _wave_numbers(spectrum, roughness)[_live(spectrum)]*roughness


def _wave_numbers(spectrum: PhononSpectrum, roughness) -> np.ndarray:

    """
    Wave numbers of the spectrum [rad/m], after a check that there are any, and that "roughness" [m] is valid
    """

    if roughness is None or not 0 <= roughness < np.inf:
        raise ValueError(f"rough surfaces need a finite roughness that is not negative [m], not {roughness}")
    if spectrum.wave_number is None:
        raise ValueError("this spectrum has no wave numbers. load_silicon has them, and load_phono3py with cell=...")
    return spectrum.wave_number


def _live(spectrum: PhononSpectrum) -> np.ndarray:
    """True for the modes that take part in the exchange of energy, shape (n,)"""
    return (spectrum.heat_capacity > 0) & (spectrum.lifetime > 0)


def _by_roughness(spectrum: PhononSpectrum, table, modes: np.ndarray, roughness):

    """
    The tables to look the modes with the numbers "modes" up in, and the share of each table: list of (SuppressionTable,
    share), share of shape (len(modes),)
    """

    if not isinstance(table, RoughnessTable):
        if roughness is not None:
            raise ValueError("a roughness needs a RoughnessTable, see roughness_table")
        return [(table, np.ones(len(modes)))]
    place = -mean_specularity(_wave_numbers(spectrum, roughness)[modes]*roughness)  # Ascends with the roughness
    return [(one, np.interp(place, -mean_specularity(table.k_eta), unit))
            for one, unit in zip(table.tables, np.eye(len(table.tables)))]


def field_table(kn, rows, fields) -> SuppressionTable:

    """
    Table with re_emission from the averages over flights of each Knudsen number

    :arg
        rows: list of tuples
            Results of phonon_ensemble.field_moments for each Knudsen number
        fields: tuple
            Number of odd and even functions of the place
    """

    moments = np.array([row[0] for row in rows])
    values, errors = np.array([conductivity(row, fields) for row in moments]).T
    empty = np.empty((len(kn), 0))
    return SuppressionTable(kn, values, errors, empty, empty, empty, moments, rows[0][1], fields)


def check_correlation(correlation, re_emission: bool) -> bool:

    """
    Whether a table gets the auto-correlation: by default, if it can have one
    """

    if correlation and re_emission:
        raise ValueError("a table with re_emission has no auto-correlation, use spectrum_acf or pore_spectrum_acf")
    return not re_emission if correlation is None else correlation


def knudsen_grid(kn, default) -> np.ndarray:

    """
    The Knudsen numbers of a table, ascending [unit-less]
    """

    kn = default if kn is None else np.unique(np.asarray(kn, dtype=float))
    if kn.size == 0 or not kn[0] > 0:
        raise ValueError("Knudsen numbers must be positive")
    return kn


def suppression_table(mode: str, alpha: float, kn=None, num_phonons: int = 20000, emission: str = "cosine",
                      rng=None, correlation: bool | None = None, time_step: float = 0.04,
                      max_lag: float = 8.0, re_emission: bool = True,
                      second_collision: bool = True, k_eta: float | None = None) -> SuppressionTable:

    """
    Run the ray tracing of phonon_ensemble over a range of Knudsen numbers

    With re_emission only single flights are traced, see temperature_field.py. Without it there are two runs for each
    Knudsen number: one for the suppression, which needs no time grid, and one for the auto-correlation. At large Knudsen
    numbers the auto-correlation falls within a small part of a lifetime, so the time grid gets finer. To keep the cost the
    same, that run then has fewer phonons, num_phonons*10/Kn above Kn = 10. They meet many rows each.

    :arg
        mode, alpha, num_phonons, emission: see simulate_ensemble. num_phonons is for each Knudsen number, and is rounded up
            to an even one with re_emission
        kn: array_like
            Knudsen numbers [unit-less]. Default: 41 values from 0.01 to 1000, evenly spaced on a logarithmic scale
        rng: None, int or np.random.Generator
            Generator or its seed. All runs get independent random numbers
        correlation: bool
            Only without re_emission, and then the default: compute the auto-correlation, which takes most of the time.
            Else the table has no lags
        time_step: float
            Time resolution of the auto-correlation, over the time d/v that a phonon needs from row to row [unit-less].
            It is never coarser than 0.01 mean lifetimes
        max_lag: float
            Longest correlation time over the mean lifetime [unit-less]
        re_emission: bool
            True conserves the energy of phonons that scatter inside the crystal, see above. ray_tracing.PUBLISHED has the
            settings of P2 and P3
        second_collision: bool
            Only for the palisades, see simulate_ensemble
        k_eta: float
            Only for the diffuse modes: wave number times rms roughness, the same for all Knudsen numbers, see
            simulate_ensemble [unit-less]. A spectrum needs a table for several values, see roughness_table
    :returns
        table: SuppressionTable
    """

    kn = knudsen_grid(kn, np.logspace(-2, 3, 41))
    correlation = check_correlation(correlation, re_emission)
    rng = np.random.default_rng(rng)

    if re_emission:
        check_scatterers(mode, alpha, emission, k_eta)
        num = num_phonons + num_phonons % 2
        return field_table(kn, [field_moments(mode, value, alpha, num, emission, rng, second_collision=second_collision,
                                              k_eta=k_eta)
                                for value in kn], field_shape(mode, emission, second_collision))

    rows = []
    for value in kn:
        lag = np.empty(0)
        run = simulate_ensemble(mode, 1.0, 1.0, 1/value, alpha, num_phonons, emission, rng, time_step=0.5,
                                re_emission=False, second_collision=second_collision, k_eta=k_eta)
        rows.append([3*run.kappa_cv[0], 3*run.kappa_cv_se[0], lag, lag, lag])
        if not correlation:
            continue
        step = min(time_step/value, 0.01)
        few = max(int(num_phonons*min(1, 10/value)), 10)
        run = simulate_ensemble(mode, 1.0, 1.0, 1/value, alpha, few, emission, rng, time_step=step,
                                max_lag=max_lag, chunk=max(int(4e6*step/20), 1), re_emission=False,
                                second_collision=second_collision, k_eta=k_eta)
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
    S at each Knudsen number, shape (n,), and its derivative by each row of the table, as (rows, derivatives) pairs, for
    paths that end where a phonon scatters inside the crystal

    The scattering strength C of P2 Eq. 1, 1/S = 1 + C Kn, changes slowly with Kn and is interpolated in its place. A
    constant C beyond the ends of the table gives the right limits, S -> 1 and S ~ 1/Kn.
    """

    lower, upper, weight = _bracket(table, kn)
    known = table.suppression if table.moments is None else table.moments[:, :, 0].mean(axis=1)
    strength = (1/known - 1)/table.kn
    value = 1/(1 + kn*((1 - weight)*strength[lower] + weight*strength[upper]))

    def derivative(rows, share):
        return share*value**2*kn/(table.kn[rows]*known[rows]**2)

    return value, ((lower, derivative(lower, 1 - weight)), (upper, derivative(upper, weight)))


def _mode_knudsen(spectrum: PhononSpectrum, spacing: float):

    """
    Indices of the modes that carry heat, and their Knudsen numbers for rows "spacing" [m] apart
    """

    if not spacing > 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    carries = np.flatnonzero((spectrum.mean_free_path > 0) & (spectrum.heat_capacity > 0))
    return carries, spectrum.mean_free_path[carries]/spacing


def _shares(table: SuppressionTable, kn: np.ndarray):

    """
    How the averages over flights of a mode follow from the rows of the table, all [unit-less]

    The averages over <d^2> follow _suppression. Those that contain the field are close to a + b/Kn in proportion to it, both
    for small and for large Kn, and are interpolated in this way. The part b/Kn comes from flights that pass a row. Below the
    table it grows further, see "_mix". Above the table only b is left.

    :returns
        plain, field: list of (rows, share)
            Row of the table and its part of the averages of each mode, without and with the field, both of shape (n,)
    """

    lower, upper, weight = _bracket(table, kn)
    ended = table.moments[:, :, 0].mean(axis=1)
    value, _ = _suppression(table, kn)
    inverse = 1/table.kn
    with np.errstate(invalid="ignore"):
        inner = (inverse[lower] - 1/np.clip(kn, table.kn[0], table.kn[-1]))/(inverse[lower] - inverse[upper])
    inner = np.where(lower == upper, 0, np.clip(inner, 0, 1))
    beyond = np.minimum(table.kn[-1]/kn, 1)
    return ([(lower, value*(1 - weight)/ended[lower]), (upper, value*weight/ended[upper])],
            [(lower, beyond*value*(1 - inner)/ended[lower]), (upper, beyond*value*inner/ended[upper])])


def _mix(table: SuppressionTable, kn: np.ndarray, weights: np.ndarray) -> np.ndarray:

    """
    Sum of the averages over flights of all modes, in the unit of "weights", their bulk conductivities. Shape (blocks, size)
    """

    plain, field = (np.tensordot(sum(np.bincount(rows, weights*share, minlength=len(table.kn)) for rows, share in shares),
                                 table.moments, 1) for shares in _shares(table, kn))
    below = np.sum(weights*np.maximum(table.kn[0]/kn - 1, 0))
    return np.where(displacement_only(table.fields), plain, field + below*table.jumps)


def mode_suppression(spectrum: PhononSpectrum, table: SuppressionTable | RoughnessTable, spacing: float,
                     roughness: float | None = None) -> np.ndarray:

    """
    Suppression of each mode, the quantity of P3 Fig. 7(e, f) without the volume factor [unit-less], shape (n,)

    The heat that the mode carries over what it carries in the bulk. With re_emission it depends on all modes, because they
    share one temperature field. Modes that carry no heat have the value 1.

    :arg
        spacing: float
            Distance d between the rows of scatterers [m]
        roughness: float
            Rms roughness of the scatterers, only for a RoughnessTable [m]
    """

    carries, kn = _mode_knudsen(spectrum, spacing)
    values = np.ones(len(spectrum.speed))
    parts = _by_roughness(spectrum, table, carries, roughness)
    if not len(carries):
        return values
    first = parts[0][0]
    if first.moments is None:
        values[carries] = _suppression(first, kn)[0]
        return values

    bulk = spectrum.kappa[carries]
    total, field, density = solve(sum(_mix(one, kn, bulk*part).mean(axis=0) for one, part in parts), first.fields)
    each = np.zeros(len(carries))
    for one, part in parts:
        carry = carried(one.moments.mean(axis=1), one.fields, field, density)  # Alone, and through the field
        each += part*sum(share*value[rows] for value, shares in zip(carry, _shares(one, kn)) for rows, share in shares)
    # Without detailed balance the parts do not add up exactly
    values[carries] = each*total/np.sum(bulk*each)
    return values


def multigray_conductivity(spectrum: PhononSpectrum, table: SuppressionTable | RoughnessTable, spacing: float,
                           roughness: float | None = None):

    """
    Conductivity along x, across the rows of scatterers

    With re_emission, all modes exchange energy and share one temperature field, see temperature_field.py. Without it, the
    result is the sum of C v^2 tau S(v tau/d) / 3 over the modes.

    The standard error is that of the Monte Carlo table. It does not include the interpolation between Knudsen numbers,
    which is off by about 0.1 % with the default ones, and up to 1 % where walls reflect everything (alpha = 1).

    :arg
        spacing: float
            Distance d between the rows of scatterers [m]
        roughness: float
            Rms roughness of the scatterers, only for a RoughnessTable [m]. Each mode then has its own specularity
    :returns
        kappa, kappa_se: float
            Conductivity and its standard error [W/(m K)]
    """

    carries, kn = _mode_knudsen(spectrum, spacing)
    bulk = spectrum.kappa[carries]
    parts = _by_roughness(spectrum, table, carries, roughness)
    if parts[0][0].moments is not None:
        return conductivity(sum(_mix(one, kn, bulk*part) for one, part in parts), parts[0][0].fields)
    value, derivatives = _suppression(table, kn)
    by_row = sum(np.bincount(rows, bulk*slope, minlength=len(table.kn)) for rows, slope in derivatives)
    return float(np.sum(bulk*value)), float(np.sqrt(np.sum((by_row*table.suppression_se)**2)))


def multigray_acf(spectrum: PhononSpectrum, table: SuppressionTable, spacing: float, time):

    """
    Heat current auto-correlation along x of the whole spectrum: P3 Eq. 9 without its prefactor k_B T^2/V. For tables
    without re_emission; spectrum_acf and pore_ray_tracing.pore_spectrum_acf conserve the energy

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
        raise ValueError("this table was made without the auto-correlation. With re_emission use spectrum_acf")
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


def correlation_of_spectrum(spectrum: PhononSpectrum, trace, time, num_phonons: int, chunk: int):

    """
    Auto-correlation along x and its standard error [W/(m K s)] from paths through all modes, shape (n,)

    :arg
        trace: callable
            trace(recorder, num, gas) follows "num" phonons of an endless_paths.Gas in SI units until recorder.done
    """

    live = _live(spectrum)
    capacity = spectrum.heat_capacity[live]
    gas = Gas(capacity, spectrum.speed[live], spectrum.lifetime[live])
    acf, acf_se = flux_correlation(lambda recorder, num: trace(recorder, num, gas), time, num_phonons, chunk)
    return acf[:, 0]*capacity.sum(), acf_se[:, 0]*capacity.sum()


def spectrum_acf(spectrum: PhononSpectrum, mode: str, alpha: float, spacing: float, time, num_phonons: int = 20000,
                 emission: str = "cosine", rng=None, chunk: int = 2000, second_collision: bool = True,
                 roughness: float | None = None):

    """
    Heat current auto-correlation along x of the whole spectrum, with energy that is emitted again in other modes: P3 Eq. 9
    without its prefactor k_B T^2/V

    Its integral over all times is the conductivity [W/(m K)]. In a real crystal a few long flights carry much of the heat,
    so take the conductivity from multigray_conductivity, which has far less noise. Modes with the lifetime 0 are left out.

    :arg
        mode, alpha, emission, chunk, second_collision: see phonon_ensemble.simulate_ensemble
        spacing: float
            Distance d between the rows of scatterers [m]
        time: array_like
            Correlation times, evenly spaced from 0 [s], shape (n,). The flux is averaged over one step
        roughness: float
            Rms roughness of the scatterers, only for the diffuse modes [m]. The spectrum must have wave numbers
    :returns
        acf, acf_se: np.ndarray
            Auto-correlation and its standard error [W/(m K s)], shape (n,)
    """

    k_eta = None if roughness is None else spectrum_k_eta(spectrum, roughness)
    check_scatterers(mode, alpha, emission, k_eta)
    if not spacing > 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    rng = np.random.default_rng(rng)
    return correlation_of_spectrum(
        spectrum, lambda recorder, num, gas: _trace_endless(recorder, num, mode, spacing, alpha, emission, rng, gas,
                                                          second_collision, k_eta), time, num_phonons, chunk)


def cumulative_conductivity(spectrum: PhononSpectrum, table: SuppressionTable | RoughnessTable = None, spacing: float = None,
                            roughness: float | None = None):

    """
    Conductivity carried by modes up to a given bulk mean free path (P3 Fig. 7(d))

    :arg
        table, spacing, roughness:
            Scatterers, the distance between their rows [m] and, for a RoughnessTable, their roughness [m]. Without them
            the result is that of the bulk
    :returns
        mean_free_path: np.ndarray
            Bulk mean free paths, ascending [m], shape (n,)
        kappa: np.ndarray
            Cumulative conductivity along x [W/(m K)], shape (n,). Divide by sum(spectrum.kappa) for P3 Fig. 7(d)
    """

    kappa = spectrum.kappa
    if table is not None:
        kappa = kappa*mode_suppression(spectrum, table, spacing, roughness)
    order = np.argsort(spectrum.mean_free_path)
    return spectrum.mean_free_path[order], np.cumsum(kappa[order])


def distribution(spectrum: PhononSpectrum, over: str = "frequency", edges=None, table: SuppressionTable | RoughnessTable = None,
                 spacing: float = None, roughness: float | None = None):

    """
    How the conductivity is distributed over the frequency or the bulk mean free path of the phonons

    :arg
        over: str
            "frequency" [THz] or "mean_free_path" [m]
        edges: array_like
            Limits of the bins, ascending, shape (n + 1,). Default: 0.5 THz each, or 5 for each factor of 10 in the mean free
            path. The default bins contain all heat
        table, spacing, roughness:
            Scatterers, the distance between their rows [m] and, for a RoughnessTable, their roughness [m]. Without them
            the result is that of the bulk
    :returns
        edges: np.ndarray
            shape (n + 1,)
        kappa: np.ndarray
            Conductivity along x of the modes in each bin [W/(m K)], shape (n,). Divide it by the width of the bins, in THz
            or in log(mean free path), for a density that does not depend on them
    """

    if over not in ("frequency", "mean_free_path"):
        raise ValueError(f'over must be "frequency" or "mean_free_path", not {over!r}')
    place = getattr(spectrum, over)
    if place is None:
        raise ValueError("this spectrum has no frequencies. load_phono3py and load_silicon read them")
    kappa = spectrum.kappa
    if edges is None:
        carried_at = place[kappa > 0]
        if over == "frequency":
            edges = np.arange(0, np.floor(2*carried_at.max()) + 2)/2
        else:
            low, high = np.floor(5*np.log10(carried_at.min())), np.floor(5*np.log10(carried_at.max())) + 1
            edges = 10**(np.arange(low, high + 1)/5)
    if table is not None:
        kappa = kappa*mode_suppression(spectrum, table, spacing, roughness)
    return np.asarray(edges, dtype=float), np.histogram(place, edges, weights=kappa)[0]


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
