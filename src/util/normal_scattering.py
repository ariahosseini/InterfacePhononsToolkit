"""
Normal and Umklapp collisions apart: conductivity and heat current auto-correlation with a drift of the phonon gas

The relaxation time approximation forgets the direction of a phonon in every collision inside the crystal. An Umklapp
collision does that. A normal one (N) conserves the total crystal momentum: it takes the phonons towards a distribution that
drifts along, and does not resist the heat flow by itself. This is the model of J. Callaway, Phys. Rev. 113, 1046 (1959),
here between rows of scatterers or resolved pores. It is an option next to the default model of the toolkit, which it
contains as the limit without normal collisions.

Let theta_i(r, Omega) be the temperature of the phonons of the mode i that fly along Omega, for small deviations:

    d theta_i/dt + v_i Omega.grad theta_i = (T - theta_i)/tau_i + p_i Omega.w/tau_N_i,   1/tau_i = 1/tau_N_i + 1/tau_U_i

tau_U contains everything that destroys momentum, isotopes too. p_i = q/omega is the crystal momentum over the energy of a
phonon [s/m]. T(r) is fixed by the conservation of energy, summed over N and U collisions as in Callaway's paper, and the
drift w(r) (temperature times drift velocity, any scale) by the conservation of momentum in N collisions:

    sum_i C_i/tau_N_i p_i <Omega (theta_i - p_i Omega.w)> = 0

In the bulk this is Callaway's formula, see callaway_conductivity. Every mode is isotropic, as elsewhere in the ray tracing.
The part of q across the group velocity ("aside") then has a random direction about it, which is drawn again when the phonon
meets a surface.

Conductivity from single flights: temperature_field.py gives the field g(r) of T in a unit gradient. With a drift, a flight
from r0 to r1 with the displacement d along x, the first direction Omega_0 and the last one Omega_1 counts

    F = <(d + g(r1) - g(r0) - a (Omega_0.w(r0) + Omega_1.w(r1)))^2>/2 - (a^2 + a p)/3 <w^2>,   a = p tau/tau_N

for modes without a part aside. It is stationary for the true fields, a minimum in g and a maximum in w, and its value there
gives kappa = sum_i (C_i/tau_i) F_i. This follows from detailed balance, which the model needs: specular surfaces, or
diffuse ones with the cosine law, and all collisions within a palisade.

Auto-correlation: the drift adds a sum over a few functions of the place, w(r) = sum_k w_k b_k(r), to the collision term.
Paths without drift (endless_paths.py) give the correlations of the flux J and of phi_k = p_i/tau_N_i Omega.b_k(r), the rate
at which a phonon passes momentum to the function k. Those with drift follow from them by a renewal equation, without
phonons of negative weight:

    C_phi,J(t) = C0_phi,J(t) + int_0^t C0_phi,phi(s) G^-1 C_phi,J(t - s) ds,   G_kl = sum_i C_i p_i^2/tau_N_i <b_k.b_l>/3
    C_J,J(t)   = C0_J,J(t)   + int_0^t C0_J,phi(s) G^-1 C_phi,J(t - s) ds

The equations of this module other than Callaway's were derived for this toolkit.

Units: SI, or any consistent set for spectra that are made up. Results are per volume of solid.
"""

from dataclasses import dataclass

import numpy as np

from . import phonon_ensemble, pore_ray_tracing
from .endless_paths import Gas
from .phonon_spectrum import PhononSpectrum, SuppressionTable, _shares, field_table, knudsen_grid, load_phono3py
from .temperature_field import BLOCKS, FlightAverages

ROW_ORDERS = range(0, 7, 2)  # Legendre polynomials for the drift between two rows


@dataclass
class NormalSpectrum(PhononSpectrum):

    """
    PhononSpectrum with the share of normal collisions and the crystal momentum of each mode, arrays of shape (n,)

    "lifetime" is that of all collisions together. Functions for a PhononSpectrum take this one too and give the result
    of the relaxation time approximation.

    normal: tau/tau_N, share of the collisions that are normal [unit-less], 0 to 1
    momentum: component of q along the group velocity over the angular frequency [s/m]. Negative if they are opposed. 1/v
        without dispersion
    aside: component of q across the group velocity over the angular frequency [s/m], not negative
    """

    normal: np.ndarray = None
    momentum: np.ndarray = None
    aside: np.ndarray = None

    def __post_init__(self):
        super().__post_init__()
        if self.normal is None or self.momentum is None:
            raise ValueError("a NormalSpectrum needs normal and momentum")
        if self.aside is None:
            self.aside = np.zeros(len(self.speed))
        for name in ("normal", "momentum", "aside"):
            values = np.asarray(getattr(self, name), dtype=float).ravel()
            if len(values) != len(self.speed) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite and have one entry per mode")
            setattr(self, name, values)
        if np.any(self.normal < 0) or np.any(self.normal > 1) or np.any(self.aside < 0):
            raise ValueError("normal must be between 0 and 1, and aside not negative")


def load_phono3py_normal(path, temperature: float, cell, classical: bool = False) -> NormalSpectrum:

    """
    Read the spectrum from a kappa-m*.hdf5 file of phono3py that was run with --nu, which splits the linewidth into normal
    and Umklapp parts. Needs h5py. Scattering by isotopes, if it is in the file, does not conserve momentum

    :arg
        path, temperature, classical: see phonon_spectrum.load_phono3py
        cell: array_like
            Vectors of the primitive cell in its rows, as "primitive_cell" in phono3py.yaml [angstrom], shape (3, 3)
    """

    import h5py

    spectrum = load_phono3py(path, temperature, classical)
    with h5py.File(path, "r") as file:
        if "gamma_N" not in file:
            raise ValueError(f"{path} has no gamma_N, run phono3py with --nu")
        index = int(np.argmin(np.abs(file["temperature"][:] - temperature)))
        normal = file["gamma_N"][index].ravel()  # [THz]
        omega = 2e12*np.pi*file["frequency"][:].ravel()  # [rad/s]
        velocity = file["group_velocity"][:]*100  # [m/s], shape (q, band, 3)
        reduced = file["qpoint"][:]

    # The shortest of the equivalent wave vectors, the one in the first Brillouin zone
    reciprocal = 2e10*np.pi*np.linalg.inv(np.asarray(cell, dtype=float)).T  # Rows [rad/m]
    shifts = np.stack(np.meshgrid(*[range(-2, 3)]*3, indexing="ij"), axis=-1).reshape(-1, 3)
    images = (reduced[:, None] + shifts) @ reciprocal
    q = images[np.arange(len(images)), np.argmin(np.sum(images**2, axis=-1), axis=1)]

    live = spectrum.lifetime > 0
    projection = np.einsum("qbi,qi->qb", velocity, q).ravel()
    momentum, aside, share = np.zeros((3, len(live)))
    moves = live & (spectrum.speed > 0)
    momentum[moves] = projection[moves]/spectrum.speed[moves]/omega[moves]
    square = np.repeat(np.sum(q**2, axis=1), velocity.shape[1])
    aside[live] = np.sqrt(np.maximum(square[live]/omega[live]**2 - momentum[live]**2, 0))
    share[live] = np.clip(4e12*np.pi*normal[live]*spectrum.lifetime[live], 0, 1)
    return NormalSpectrum(spectrum.heat_capacity, spectrum.speed, spectrum.lifetime, share, momentum, aside,
                          frequency=spectrum.frequency)


def _rate(spectrum: PhononSpectrum) -> np.ndarray:
    """C/tau of each mode, 0 without a lifetime [J/(m^3 K s)], shape (n,)"""
    return np.divide(spectrum.heat_capacity, spectrum.lifetime, out=np.zeros(len(spectrum.speed)),
                     where=spectrum.lifetime > 0)


def callaway_conductivity(spectrum: NormalSpectrum) -> float:

    """
    Conductivity of the bulk [W/(m K)] by Callaway's formula, Phys. Rev. 113, 1046 (1959), for modes i:

        kappa = sum C v^2 tau/3 + (sum C v p tau/tau_N)^2 / (3 sum C p^2 tau/(tau_N tau_U))

    p^2 is that of the whole momentum, and p in the other sum the component along the velocity. Infinite if all collisions
    are normal. sum(spectrum.kappa) is the first term, the relaxation time approximation.
    """

    driven = np.sum(spectrum.heat_capacity*spectrum.speed*spectrum.momentum*spectrum.normal)
    resisted = np.sum(_rate(spectrum)*(spectrum.momentum**2 + spectrum.aside**2)*spectrum.normal*(1 - spectrum.normal))
    if driven == 0:
        return float(spectrum.kappa.sum())
    with np.errstate(divide="ignore"):
        return float(spectrum.kappa.sum() + np.divide(driven**2, 3*resisted))


class _RowDrift:

    """
    Functions for the drift between two rows: along x, Legendre polynomials that are even about the middle

    axis: component of the drift that each function describes, 0 or 1 for x or y, shape (n,)
    overlap: mean of b_k*b_l over the volume, 0 for different axes [unit-less], shape (n, n)
    """

    def __init__(self, spacing: float):
        self.spacing = spacing
        self.axis = np.zeros(len(ROW_ORDERS), dtype=int)
        self.overlap = np.diag([1/(2*n + 1) for n in ROW_ORDERS])

    def place(self, place):
        """Coordinates in the unit of "spacing" from the "place" that the tracing code records, shape (n, 2)"""
        return np.column_stack([place, np.zeros(len(place))])

    def __call__(self, position):
        """Values at the coordinates "position", shape (m, 2). The result has the shape (m, n) [unit-less]"""
        return phonon_ensemble._legendre(np.clip(position[:, 0]/self.spacing, 0, 1), ROW_ORDERS)


class _PoreDrift:

    """
    The same between pores: linear between the points of a grid that is finer close to the pores. The drift along x is even
    in x and y, that along y is odd in both, seen from the nearest pore of the nearest row
    """

    def __init__(self, lattice: pore_ray_tracing.PoreLattice, cells=(7, 3)):
        self.lattice = lattice
        finest = max(lattice.radius, 0.01*lattice.spacing)
        self.x = finest*np.sinh(np.linspace(0, 1, cells[0] + 1)*np.arcsinh(lattice.spacing/2/finest))
        self.y = np.linspace(0, lattice.pitch/2, cells[1] + 1)
        along_y = (cells[0] - 1)*cells[1]  # Zero in the planes of symmetry
        self.axis = np.repeat([0, 1], [(cells[0] + 1)*(cells[1] + 1), along_y])
        points = [(np.arange(400) + 0.5)/800*length for length in (lattice.spacing, lattice.pitch)]
        points = np.stack(np.meshgrid(*points, indexing="ij"), axis=-1).reshape(-1, 2)
        values = self(points[np.hypot(*points.T) > lattice.radius])
        self.overlap = values.T @ values/len(values)*(self.axis[:, None] == self.axis)

    def place(self, place):
        return np.column_stack([place[:, 0]*self.lattice.spacing + place[:, 1]*self.lattice.shift,
                                place[:, 1]*self.lattice.pitch])

    def __call__(self, position):
        x, y = position.T
        row = np.round(y/self.lattice.pitch)
        y, x = y - row*self.lattice.pitch, x - row*self.lattice.shift
        x = x - self.lattice.spacing*np.round(x/self.lattice.spacing)
        parts = []
        for grid, value in ((self.x, np.abs(x)), (self.y, np.abs(y))):
            cell = np.clip(np.searchsorted(grid, value, side="right") - 1, 0, len(grid) - 2)
            share = (value - grid[cell])/np.diff(grid)[cell]
            hat = np.zeros((len(value), len(grid)))
            hat[np.arange(len(value)), cell] = 1 - share
            hat[np.arange(len(value)), cell + 1] = share
            parts.append(hat)
        even = np.einsum("ni,nj->nij", *parts)
        odd = even[:, 1:-1, 1:]*np.sign(x*y)[:, None, None]
        return np.column_stack([even.reshape(len(x), -1), odd.reshape(len(x), -1)])


@dataclass
class DriftTable:

    """
    Averages over flights for a range of Knudsen numbers, all [unit-less] and per block of phonons. Lengths are in units of
    the spacing, and averages are over kn^2/3, the value of <d^2>/2 in the bulk

    kn: Knudsen numbers, ascending, shape (m,)
    flights: SuppressionTable of the same flights, for the relaxation time approximation
    cross: <u_a S_k>*kn, u = (d, change of the functions of g) and S = Omega_0.b_k(r0) + Omega_1.b_k(r1), shape
        (m, blocks, a, k)
    change: <D_k D_l>/2, D = Omega_1.b_k(r1) - Omega_0.b_k(r0), shape (m, blocks, k, l)
    aside: the same for a direction that has nothing to do with the velocity and is new after each collision
    jumps: parts of "change" and "aside" at kn[0] from flights that meet a scatterer, shape (2, blocks, k, l)
    overlap: see _RowDrift, shape (k, l)
    """

    kn: np.ndarray
    flights: SuppressionTable
    cross: np.ndarray
    change: np.ndarray
    aside: np.ndarray
    jumps: np.ndarray
    overlap: np.ndarray


class _DriftAverages(FlightAverages):

    """
    FlightAverages with the products that contain the drift. See there and DriftTable
    """

    def __init__(self, num, odd, drift):
        super().__init__(num, odd)
        self.drift, size = drift, len(drift.axis)
        self.extra_shapes = [(odd + 1, size), (size, size), (size, size), (size, size), (size, size)]
        self.extra = np.zeros((self.blocks, sum(np.prod(shape) for shape in self.extra_shapes)))
        self.extra_control = np.zeros_like(self.extra)

    def add_drift(self, phonon, u, begin, end, directions, inside, struck, jumps, free):

        """
        Call before "add"

        :arg
            phonon, free: see FlightAverages.add
            u: np.ndarray
                Displacement and change of each function of g [unit-less], shape (m, odd + 1)
            begin, end: np.ndarray
                Places [unit of length of the drift functions], shape (m, 2)
            directions: tuple of np.ndarray
                First and last direction of each flight [unit-less], shape (m, 3)
            inside: tuple of np.ndarray
                True where the flight begins, or ends, inside the crystal and not at a pore, shape (m,)
            struck: np.ndarray
                True if a scatterer has changed the direction, shape (m,)
            jumps: np.ndarray
                True if the direction or the functions can change however short the flight is, shape (m,)
        """

        axis = self.drift.axis
        values = [self.drift(place)*there[:, None] for place, there in zip((begin, end), inside)]
        first, last = (value*direction[:, axis] for value, direction in zip(values, directions))
        total, change = first + last, last - first
        smooth = values[1] - values[0]
        same = (axis[:, None] == axis)/6  # <e_x^2>/2 of a random direction e
        block = self.block[self.done:self.done + len(free)]
        control = free**2/2
        for b in np.unique(block):
            for target, weight in ((self.extra, None), (self.extra_control, control[phonon])):
                parts = [np.zeros(shape) for shape in self.extra_shapes]
                for hit, jump in ((False, False), (False, True), (True, True)):
                    mine = (block[phonon] == b) & (struck == hit) & (jumps == jump)
                    if not mine.any():
                        continue
                    w = np.ones((mine.sum(), 1)) if weight is None else weight[mine, None]
                    parts[0] += (u[mine]*w).T @ total[mine]
                    square = (change[mine]*w).T @ change[mine]/2
                    if hit:
                        loose = sum((value[mine]*w).T @ value[mine] for value in values)*same
                    else:
                        loose = (smooth[mine]*w).T @ smooth[mine]*same
                    if jump:
                        parts[3] += square
                        parts[4] += loose
                    parts[1] += square
                    parts[2] += loose
                target[b] += np.concatenate([part.ravel() for part in parts])

    def drift_moments(self, bulk: float):
        """Over "bulk", as in FlightAverages.moments: arrays of shape (blocks, *shape) for each of extra_shapes"""
        per_block = np.bincount(self.block)[:, None]
        mean, square = self.control.sum(axis=0)/self.num
        covariance = self.extra_control.sum(axis=0)/self.num - mean*self.extra.sum(axis=0)/self.num
        slope = covariance/max(square - mean**2, 1e-300)
        rows = (self.extra/per_block - slope*(self.control[:, :1]/per_block - bulk))/bulk
        parts = np.split(rows, np.cumsum([np.prod(shape) for shape in self.extra_shapes])[:-1], axis=1)
        return [part.reshape(-1, *shape) for part, shape in zip(parts, self.extra_shapes)]


def _table(kn, rows, drift) -> DriftTable:
    """DriftTable from the _DriftAverages of each Knudsen number"""
    flights = field_table(
        kn, [(row.moments(value**2/3), row.jump_moments(value**2/3)) for value, row in zip(kn, rows)], rows[0].shape)
    moments = [row.drift_moments(value**2/3) for value, row in zip(kn, rows)]
    cross, change, aside = (np.array([row[i] for row in moments]) for i in range(3))
    return DriftTable(kn, flights, cross*kn[:, None, None, None], change, aside, np.array(moments[0][3:]), drift.overlap)


def drift_table(mode: str, alpha: float, kn=None, num_phonons: int = 20000, rng=None, chunk: int = 5000) -> DriftTable:

    """
    Run the ray tracing between rows of scatterers over a range of Knudsen numbers, for drift_conductivity

    Diffuse surfaces emit by the cosine law. "flights" of the result is the same as phonon_spectrum.suppression_table.

    :arg
        mode, alpha: see phonon_ensemble.simulate_ensemble
        kn: array_like
            Knudsen numbers [unit-less]. Default: 41 values from 0.01 to 1000
        num_phonons: int
            For each Knudsen number
        rng: None, int or np.random.Generator
            Generator or its seed
        chunk: int
            Number of phonons held in memory together
    """

    phonon_ensemble.check_scatterers(mode, alpha, "cosine")
    kn = knudsen_grid(kn, np.logspace(-2, 3, 41))
    rng = np.random.default_rng(rng)
    drift, odd = _RowDrift(1.0), range(1, 2*phonon_ensemble.field_shape(mode, "cosine")[0], 2)
    rows = []
    for value in kn:
        averages = _DriftAverages(num_phonons, len(odd), drift)
        for start in range(0, num_phonons, chunk):
            num = min(chunk, num_phonons - start)
            _, displacement, _, free, birth, last, struck = phonon_ensemble._trace(
                num, mode, 1/value, alpha, "cosine", rng, 40, 0.5)
            first = free/np.linalg.norm(free, axis=1, keepdims=True)
            flown = value*displacement[:, 0]
            death = birth + flown
            passed = (death < 0) | (death > 1)
            death = np.mod(death, 1)
            begin, end = phonon_ensemble._legendre(birth, odd), phonon_ensemble._legendre(death, odd)
            always = np.ones(num, dtype=bool)
            averages.add_drift(np.arange(num), np.column_stack([flown, end - begin]), drift.place(birth), drift.place(death),
                               (first, last), (always, always), struck, struck | passed, value*free[:, 0])
            averages.add(np.arange(num), flown, value*free[:, 0], begin, end, jumps=passed)
        rows.append(averages)
    return _table(kn, rows, drift)


def pore_drift_table(lattice: pore_ray_tracing.PoreLattice, kn=None, num_phonons: int = 20000, specularity: float = 0.0,
                     thermalization: float = 0.0, rng=None, chunk: int = 5000) -> DriftTable:

    """
    The same between resolved pores. "flights" is the same as pore_ray_tracing.pore_suppression_table

    :arg
        lattice, specularity, thermalization: see pore_ray_tracing.simulate_pores
        kn: array_like
            Knudsen numbers v*tau/lattice.spacing [unit-less]. Default: 41 values from 0.01 to 100
        num_phonons, rng, chunk: see drift_table
    """

    pore_ray_tracing.check_options(specularity, thermalization, "cosine")
    kn = knudsen_grid(kn, np.logspace(-2, 2, 41))
    rng = np.random.default_rng(rng)
    unit = lattice.over(lattice.spacing)
    drift, rows = _PoreDrift(unit), []
    for value in kn:
        scaled, averages = unit.over(value), None
        for start in range(0, num_phonons, chunk):
            num = min(chunk, num_phonons - start)
            birth = pore_ray_tracing._birth_places(num, scaled, rng)
            paths = pore_ray_tracing._trace(birth, phonon_ensemble._isotropic(num, rng), rng.exponential(1.0, num), scaled,
                                            specularity, thermalization, "cosine", rng)
            flight, phonon, _ = pore_ray_tracing._displacement(paths)
            opens = np.flatnonzero(np.diff(paths.segment, prepend=-1))
            closes = np.append(opens[1:], len(paths.segment)) - 1
            order = np.argsort(phonon, kind="stable")  # The flights of one phonon next to each other, in the order of time
            flight, phonon, opens, closes = value*flight[order, :2], phonon[order], opens[order], closes[order]

            first = np.diff(phonon, prepend=-1) > 0
            last = np.append(first[1:], True)
            end = np.cumsum(flight, axis=0)
            end -= (end - flight)[first][phonon]
            end += drift.place(birth)[phonon]
            begin = end - flight
            at_pore = (None, None) if thermalization == 0 else (~first, ~last)
            functions = [pore_ray_tracing._field_functions(*places.T, unit, there)
                         for places, there in zip((begin, end), at_pore)]
            if averages is None:
                averages = _DriftAverages(num_phonons, functions[0].shape[1], drift)
            free, struck = value*paths.free[:, 0], closes - opens > 1
            averages.add_drift(phonon, np.column_stack([flight[:, 0], functions[1] - functions[0]]), begin, end,
                               (paths.step[opens], -paths.step[closes]), (first, last), struck, struck, free)
            averages.add(phonon, flight[:, 0], free, *functions, jumps=~(first & last) if thermalization else None)
        rows.append(averages)
    return _table(kn, rows, drift)


@dataclass
class DriftConductivity:

    """
    Conductivity along x across the scatterers and standard errors [W/(m K)]

    kappa, kappa_se: with normal collisions that conserve momentum
    without, without_se: relaxation time approximation, where they resist like Umklapp collisions. From the same flights
    gain, gain_se: kappa/without - 1 [unit-less]. Its error is smaller than those of the two suggest. NaN if
        "without" is less than 4 standard errors, as between closed walls
    """

    kappa: float
    kappa_se: float
    without: float
    without_se: float
    gain: float
    gain_se: float


def _stationary(constant, linear, quadratic) -> float:
    """Value of constant + 2 linear.z + z.quadratic.z where it is stationary"""
    return float(constant - linear @ np.linalg.lstsq(quadratic, linear, rcond=1e-10)[0])


def drift_conductivity(spectrum: NormalSpectrum, table: DriftTable, spacing: float) -> DriftConductivity:

    """
    Conductivity of a spectrum with normal and Umklapp collisions. A gray gas is a spectrum with one mode

    Without scatterers this is callaway_conductivity. The standard error does not include the interpolation between
    Knudsen numbers. The functions for the drift are few; the error they make is of second order.

    :arg
        spacing: float
            Distance between the rows, or lattice.spacing for pores [m]
    """

    if not spacing > 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    live = (spectrum.heat_capacity > 0) & (spectrum.lifetime > 0)
    size = np.sqrt(np.mean(spectrum.momentum[live]**2 + spectrum.aside[live]**2)) or 1.0  # Scale of the drift
    capacity_rate = _rate(spectrum)*spacing**2/3  # Bulk conductivity over the square of the Knudsen number
    friction = np.sum(capacity_rate*(spectrum.momentum**2 + spectrum.aside**2)*spectrum.normal*(1 - spectrum.normal))/size**2

    moves = live & (spectrum.speed > 0)
    kn, bulk = spectrum.mean_free_path[moves]/spacing, spectrum.kappa[moves]
    along, across = (values[moves]*spectrum.normal[moves]/size for values in (spectrum.momentum, spectrum.aside))
    flights = table.flights
    plain, field = _shares(flights, kn)

    def add_up(shares, weights, values):
        return np.tensordot(sum(np.bincount(rows, weights*share, minlength=len(table.kn)) for rows, share in shares), values, 1)

    first = flights.fields[0] + 1
    energy_plain, energy_field = (add_up(shares, bulk, flights.moments) for shares in (plain, field))
    below = np.maximum(table.kn[0]/kn - 1, 0)
    energy = (energy_field + np.sum(bulk*below)*flights.jumps).reshape(-1, first, first)
    energy[:, 0, 0] = energy_plain.reshape(-1, first, first)[:, 0, 0]
    cross = add_up(field, bulk*along/kn, table.cross)
    cross[:, 0] = add_up(plain, bulk*along/kn, table.cross[:, :, 0])
    loss = (add_up(field, bulk*along**2, table.change) + np.sum(bulk*below*along**2)*table.jumps[0]
            + add_up(field, bulk*across**2, table.aside) + np.sum(bulk*below*across**2)*table.jumps[1])
    resisted = friction*table.overlap

    def solve(energy, cross, loss):
        """Conductivity without and with the drift"""
        linear = np.append(energy[0, 1:], -cross[0]/2)
        quadratic = np.block([[energy[1:, 1:], -cross[1:]/2], [-cross[1:].T/2, -loss - resisted]])
        # One scale for all functions
        scale = np.sqrt(np.abs(np.diag(quadratic)))
        scale = np.where(scale > 1e-9*scale.max(initial=0), scale, np.inf)
        with_drift = _stationary(energy[0, 0], linear/scale, quadratic/scale/scale[:, None])
        return np.array([_stationary(energy[0, 0], energy[0, 1:], energy[1:, 1:]), with_drift])

    if not np.any(along) or not len(kn):
        cross, loss = 0*cross, 0*loss
        friction, resisted = 1.0, table.overlap  # No drift
    parts = energy, cross, loss
    count, totals = len(energy), [part.sum(axis=0) for part in parts]
    # Jackknife, as in temperature_field.conductivity
    whole = solve(*(total/count for total in totals))
    left_out = np.array([solve(*((total - part[i])/(count - 1) for total, part in zip(totals, parts)))
                         for i in range(count)])

    def estimate(value, values):
        mean = values.mean()
        return float(count*value - (count - 1)*mean), float(np.sqrt((count - 1)/count*np.sum((values - mean)**2)))

    kappa, without = estimate(whole[1], left_out[:, 1]), estimate(whole[0], left_out[:, 0])
    gain = (np.nan, np.nan)
    if without[0] > 4*without[1]:
        gain = estimate(whole[1]/whole[0] - 1, left_out[:, 1]/left_out[:, 0] - 1)
    return DriftConductivity(*kappa, *without, *gain)


class _DriftRecorder:

    """
    Records the flux along x and the rates phi_k along paths, averaged over steps of time. For the tracing codes it looks
    like an endless_paths.Recorder

    signals: shape (num, 1 + number of functions, steps)
    """

    def __init__(self, num, step, steps, drift, along, across, rng):
        self.step, self.steps, self.drift, self.rng = step, steps, drift, rng
        self.along, self.across = along, across  # p tau/tau_N/tau of each mode
        self.signals = np.zeros((num, 1 + len(drift.axis), steps))
        self.now = np.zeros(num)
        self.velocity = np.zeros((num, 3))
        self.aside = np.zeros((num, 3))

    def record(self, duration, velocity, free_velocity, hit, place, mode):
        new = np.flatnonzero(np.any(velocity != self.velocity, axis=1))
        self.aside[new] = phonon_ensemble._isotropic(len(new), self.rng)
        self.velocity[new] = velocity[new]

        # Cut the flights where the steps of time end, and take the functions in the middle of each piece
        first = np.minimum(self.now//self.step, self.steps).astype(int)
        last = np.minimum((self.now + duration)//self.step, self.steps - 1).astype(int)
        number = np.maximum(last - first + 1, 0)
        row = np.repeat(np.arange(len(number)), number)
        if row.size:
            column = np.arange(len(row)) - np.repeat(np.cumsum(number) - number, number) + first[row]
            begin = np.maximum(self.now[row], column*self.step)
            end = np.minimum((self.now + duration)[row], (column + 1)*self.step)
            share = np.maximum(end - begin, 0)/self.step
            middle = self.drift.place(place)[row] + velocity[row, :2]*((begin + end)/2 - self.now[row])[:, None]
            speed = np.linalg.norm(velocity, axis=1, keepdims=True)
            unit = np.divide(velocity, speed, out=np.zeros_like(velocity), where=speed > 0)
            rate = (unit*self.along[mode][:, None] + self.aside*self.across[mode][:, None])[row][:, self.drift.axis]
            values = np.column_stack([velocity[row, 0], rate*self.drift(middle)])
            index = row*self.steps + column
            for k in range(values.shape[1]):
                self.signals[:, k] += np.bincount(index, values[:, k]*share,
                                                  minlength=self.signals[:, k].size).reshape(-1, self.steps)
        self.now = self.now + duration

    @property
    def done(self) -> bool:
        return bool(np.all(self.now >= self.steps*self.step))


def _renewal(correlation, inverse, step):

    """
    Auto-correlation of the flux with drift, from the correlations C0 without it, shape (lags, 1 + k, 1 + k), where 0 is J

    The integrals of the module docstring by the trapezoidal rule.
    """

    kernel = correlation[:, 1:, 1:] @ inverse*step
    to_flux = correlation[:, 0, 1:] @ inverse*step
    lags = len(correlation)
    drift = np.zeros((lags, kernel.shape[1]))
    drift[0] = correlation[0, 1:, 0]
    out = correlation[:, 0, 0].copy()
    solve = np.linalg.inv(np.eye(kernel.shape[1]) - kernel[0]/2)
    for n in range(1, lags):
        past = np.einsum("mkl,ml->k", kernel[1:n + 1], np.concatenate([drift[n - 1:0:-1], drift[:1]/2]))
        drift[n] = solve @ (correlation[n, 1:, 0] + past)
        out[n] += to_flux[0] @ drift[n]/2 + np.sum(to_flux[1:n] * drift[n - 1:0:-1]) + to_flux[n] @ drift[0]/2
    return out


@dataclass
class DriftCorrelation:

    """
    Heat current auto-correlation along x and standard errors [W/(m K s)], shape (n,), averaged over one time step

    time: correlation time [s]
    acf, acf_se: with normal collisions that conserve momentum
    without, without_se: relaxation time approximation, from the same paths
    """

    time: np.ndarray
    acf: np.ndarray
    acf_se: np.ndarray
    without: np.ndarray
    without_se: np.ndarray


def _correlate(spectrum, drift, trace, time, num_phonons, chunk, rng) -> DriftCorrelation:

    """
    :arg
        trace: callable
            trace(recorder, num, gas) follows "num" phonons until recorder.done
    """

    time = np.asarray(time, dtype=float)
    if not (time.ndim == 1 and time.size > 1 and time[0] == 0 and time[1] > 0
            and np.allclose(np.diff(time), time[1], rtol=1e-6)):
        raise ValueError("time must be evenly spaced and ascend from 0")
    if num_phonons < BLOCKS:
        raise ValueError(f"at least {BLOCKS} phonons are needed")
    live = (spectrum.heat_capacity > 0) & (spectrum.lifetime > 0)
    capacity, speed, lifetime, normal, momentum, aside = (values[live] for values in (
        spectrum.heat_capacity, spectrum.speed, spectrum.lifetime, spectrum.normal, spectrum.momentum, spectrum.aside))
    # Rates in units of their mean, which drops out of the result
    weight = np.sum(capacity*(momentum**2 + aside**2)*normal/lifetime)/capacity.sum()
    size = np.sqrt(weight/time[1]) or 1.0
    gas = Gas(capacity, speed, lifetime)
    lags, functions = len(time), 1 + len(drift.axis)
    points = 2**int(np.ceil(np.log2(3*lags)))  # Origins and lags do not wrap around

    blocks = np.zeros((BLOCKS, lags, functions, functions))
    ends = np.linspace(0, num_phonons, BLOCKS + 1).astype(int)
    for b in range(BLOCKS):
        total = np.zeros((points//2 + 1, functions, functions), dtype=complex)
        for start in range(ends[b], ends[b + 1], chunk):
            num = min(chunk, ends[b + 1] - start)
            recorder = _DriftRecorder(num, time[1], 2*lags, drift, momentum*normal/lifetime/size,
                                      aside*normal/lifetime/size, np.random.default_rng(rng.integers(2**63)))
            trace(recorder, num, gas)
            origins = np.fft.rfft(recorder.signals[:, :, :lags], points)
            later = np.fft.rfft(recorder.signals, points)
            total += np.conj(origins).transpose(2, 1, 0) @ later.transpose(2, 0, 1)
        blocks[b] = np.fft.irfft(total, points, axis=0)[:lags]/(lags*(ends[b + 1] - ends[b]))
    # Flux and rates change sign with the direction of time, so C_ab(t) = C_ba(t)
    blocks = (blocks + blocks.transpose(0, 1, 3, 2))/2*capacity.sum()

    if weight > 0:
        inverse = np.linalg.pinv(weight/size**2*capacity.sum()*drift.overlap/3, rcond=1e-8, hermitian=True)
    else:
        inverse = np.zeros_like(drift.overlap)
    share = np.diff(ends)/num_phonons
    mean = np.tensordot(share, blocks, 1)
    acf = _renewal(mean, inverse, time[1])
    left_out = np.array([_renewal((mean - s*block)/(1 - s), inverse, time[1]) for s, block in zip(share, blocks)])
    without = blocks[:, :, 0, 0]
    return DriftCorrelation(
        time, acf, np.sqrt((BLOCKS - 1)/BLOCKS*np.sum((left_out - left_out.mean(axis=0))**2, axis=0)),
        mean[:, 0, 0], without.std(axis=0, ddof=1)/np.sqrt(BLOCKS))


def drift_acf(spectrum: NormalSpectrum, mode: str, alpha: float, spacing: float, time, num_phonons: int = 20000, rng=None,
              chunk: int = 500) -> DriftCorrelation:

    """
    Heat current auto-correlation along x between rows of scatterers, with normal and Umklapp collisions: as
    phonon_spectrum.spectrum_acf, which gives the relaxation time approximation

    Its integral over all times is the conductivity, which drift_conductivity gives with less noise.

    :arg
        mode, alpha: see phonon_ensemble.simulate_ensemble. Diffuse surfaces emit by the cosine law
        spacing: float
            Distance between the rows [m]
        time: array_like
            Correlation times, evenly spaced from 0 [s], shape (n,). The step must be short against the time that phonons
            need from row to row
        num_phonons: int
            Number of paths, each twice as long as the longest correlation time
        rng: None, int or np.random.Generator
            Generator or its seed
        chunk: int
            Number of phonons held in memory together
    """

    phonon_ensemble.check_scatterers(mode, alpha, "cosine")
    if not spacing > 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    rng = np.random.default_rng(rng)
    return _correlate(spectrum, _RowDrift(spacing), lambda recorder, num, gas: phonon_ensemble._trace_endless(
        recorder, num, mode, spacing, alpha, "cosine", rng, gas), time, num_phonons, chunk, rng)


def pore_drift_acf(spectrum: NormalSpectrum, lattice: pore_ray_tracing.PoreLattice, time, num_phonons: int = 20000,
                   specularity: float = 0.0, thermalization: float = 0.0, rng=None, chunk: int = 250) -> DriftCorrelation:

    """
    The same between resolved pores. Without normal collisions it is pore_ray_tracing.pore_spectrum_acf

    :arg
        lattice: PoreLattice
            Arrangement of the pores [m]
        specularity, thermalization: see pore_ray_tracing.simulate_pores
        time, num_phonons, rng, chunk: see drift_acf
    """

    pore_ray_tracing.check_options(specularity, thermalization, "cosine")
    rng = np.random.default_rng(rng)
    return _correlate(spectrum, _PoreDrift(lattice), lambda recorder, num, gas: pore_ray_tracing._trace_endless(
        recorder, num, lattice, specularity, thermalization, "cosine", rng, gas), time, num_phonons, chunk, rng)
