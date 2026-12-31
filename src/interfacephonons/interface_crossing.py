"""
What a phonon does at the interface between two crystals in the ray tracing: pass or return, in which mode and direction

    from interfacephonons.interface_crossing import Crossing
    contact = Crossing.from_table(silicon, germanium, "angles.ge-001-cold.csv.gz")   # Green's function, Example 18
    contact = Crossing.diffuse(silicon, germanium)                                   # diffuse mismatch model
    contact = Crossing.constant(silicon, germanium, 0.5)                             # one probability for all

composite_ray_tracing.py sends phonons through superlattices and nanocomposites with it.

Balance. In equilibrium as much heat must cross in one direction as in the other, at every frequency. Every mode is isotropic
here, as elsewhere in the ray tracing, so the modes i of a crystal bring the heat F_i = C_i v_i/4 to the interface [W/(m^2 K)],
spread evenly over s = sin^2(theta). With the transmission t_i(s) the balance is

    sum_i F_i int_0^1 t_i(s) ds = sum_j F_j int_0^1 t_j(s) ds        i in one crystal, j in the other one, same frequency

The Green's function obeys this for the phonons of its own crystals. The spectra of the ray tracing describe the same
crystals in another way (isotropic modes on a grid, no strain, maybe other forces), so both sides differ a little. They are
set to their geometric mean: each t is multiplied by one factor for each range of frequencies and side, and cut off at 1.
Crossing.unbalanced tells how far apart the sides were.

Refraction. A phonon that passes a flat interface without diffraction keeps its frequency and its wave vector in the plane,
k_i sin(theta). Both sides have the same heat in each piece of the plane of wave vectors, so the phonon is mapped like this:
sort all that can pass on either side by k_i sin(theta), and go from a point to the one with the same heat before it. For two
crystals with one speed of sound each this is Snell's law. The map can be reversed, so it keeps the balance. "keep" is the
share of the phonons that do this. The others leave in any mode of the same frequency that can come from the other side, with
the probabilities of the balance, and a new direction about the normal. If they do not pass, they are scattered back in the
same way.

Units: SI, or any consistent set for spectra that are made up. Angles in degrees, frequencies in THz, not angular.
"""

import numpy as np

from .phonon_ensemble import _isotropic
from .phonon_spectrum import PhononSpectrum

WIDTH = 0.5  # Range of frequencies in which phonons can change places at an interface [THz]


def _carries(spectrum: PhononSpectrum) -> np.ndarray:
    """True for modes that can arrive at an interface, shape (n,)"""
    return (spectrum.heat_capacity > 0) & (spectrum.lifetime > 0) & (spectrum.speed > 0)


def _split(spectrum: PhononSpectrum, copies: int) -> PhononSpectrum:
    """The same crystal with every mode split into equal parts, one after the other"""
    def repeat(values):
        return None if values is None else np.repeat(values, copies)
    return PhononSpectrum(repeat(spectrum.heat_capacity)/copies, repeat(spectrum.speed), repeat(spectrum.lifetime),
                          frequency=repeat(spectrum.frequency), wave_number=repeat(spectrum.wave_number),
                          band=repeat(spectrum.band))


def frequency_groups(first: PhononSpectrum, second: PhononSpectrum, width: float = WIDTH, fewest: int = 8):

    """
    Ranges of frequencies in which phonons of two crystals count as having the same one

    They are "width" [THz] wide, or wider where one of the crystals has fewer than "fewest" modes in it, as at low
    frequencies. Above the highest frequency of one of the crystals there is one more range, from which nothing passes.
    Without frequencies all modes are in one range.

    :returns
        groups: tuple of np.ndarray
            Number of the range of each mode of the two crystals, from 0
    """

    if first.frequency is None or second.frequency is None:
        return np.zeros(len(first.speed), dtype=int), np.zeros(len(second.speed), dtype=int)
    live = [crystal.frequency[_carries(crystal)] for crystal in (first, second)]
    if not all(len(values) for values in live):
        raise ValueError("both crystals need modes that carry heat")
    top = min(values.max() for values in live)*(1 + 1e-12)
    edges = [0.0]
    for edge in np.arange(1, np.ceil(top/width))*width:
        if min(np.sum((values >= edges[-1]) & (values < edge)) for values in live) >= fewest:
            edges.append(edge)
    return tuple(np.digitize(crystal.frequency, [*edges[1:], top]) for crystal in (first, second))


def _beyond(values, passes, group, side):
    """Mean over the modes of the same group on the other side, weighted by the heat that passes. See Crossing.beyond"""
    count = group.max() + 1
    place = side*count + group
    total, heat = (np.bincount(place, weight, minlength=2*count) for weight in (passes*values, passes))
    mean = np.divide(total, heat, out=np.zeros(2*count), where=heat > 0)
    return mean[(1 - side)*count + group]


class Crossing:

    """
    Interface between two crystals. "Side" 0 is the first one and 1 the second one

    :arg
        first, second: PhononSpectrum
            With wave numbers, if "keep" is not 0 and there are several modes at a frequency
        transmission: pair of array_like
            Probability that a phonon passes, for the modes of the first and of the second crystal, shape (modes, angles)
            each [unit-less]. It is changed as little as the balance needs, see above
        angles: array_like
            Limits of the intervals of the angle to the normal, from 0 to 90 [degrees], shape (angles + 1,)
        groups: pair of np.ndarray
            See frequency_groups
        keep: float or array_like
            Share of the phonons that keep their wave vector in the plane: they are refracted or reflected as by a mirror. One
            number, or one for each group [unit-less]

    Modes have numbers in one list for both crystals, those of the second one after those of the first one.
    """

    def __init__(self, first: PhononSpectrum, second: PhononSpectrum, transmission, angles=(0, 90), groups=None, keep=1.0):

        self.spectra = first, second
        groups = frequency_groups(first, second) if groups is None else groups
        edges = np.sin(np.radians(np.asarray(angles, dtype=float)))**2
        if not (edges.ndim == 1 and len(edges) > 1 and abs(edges[0]) < 1e-12 and abs(edges[-1] - 1) < 1e-12
                and np.all(np.diff(edges) > 0)):
            raise ValueError("angles must ascend from 0 to 90 degrees")
        width = np.diff(edges)
        parts = [np.asarray(part, dtype=float) for part in transmission]
        for part, crystal in zip(parts, self.spectra):
            if part.shape != (len(crystal.speed), len(width)):
                raise ValueError(f"transmission has the shape {part.shape}, expected {(len(crystal.speed), len(width))}")
            if not np.all((part >= 0) & (part <= 1)):
                raise ValueError("transmission must be between 0 and 1")
        sizes = [len(crystal.speed) for crystal in self.spectra]
        self.side = np.repeat([0, 1], sizes)
        self.capacity, self.speed, self.lifetime = (np.concatenate([getattr(crystal, name) for crystal in self.spectra])
                                                    for name in ("heat_capacity", "speed", "lifetime"))
        numbers = [crystal.frequency for crystal in self.spectra]
        self.frequency = None if any(values is None for values in numbers) else np.concatenate(numbers)
        self.group = np.concatenate(groups)
        self.edges, self.width, count = edges, width, self.group.max() + 1
        self.keep = np.broadcast_to(np.asarray(keep, dtype=float), (count,))
        if not np.all((self.keep >= 0) & (self.keep <= 1)):
            raise ValueError("keep must be between 0 and 1")

        self.flux = np.concatenate([crystal.heat_capacity*crystal.speed*_carries(crystal)/4 for crystal in self.spectra])
        if not all(np.any(self.flux[self.side == side] > 0) for side in (0, 1)):
            raise ValueError("both crystals need modes that carry heat")
        place = self.side*count + self.group  # One number for each side and group
        self._place, self._count = place, count
        heat = self.flux[:, None]*width
        self.transmission, self.unbalanced = self._balance(np.concatenate(parts), heat, place, count)

        order = self._order(place)
        through, back = heat*self.transmission, heat*(1 - self.transmission)
        self._through, self._back = (_Cells(cells, order, place, 2*count) for cells in (through, back))

    @staticmethod
    def _balance(transmission, heat, place, count):

        """
        The transmission after both sides of each group have been set to the geometric mean of the heat that passes, and
        that heat before, shape (2, count)
        """

        def passes(values):
            return np.bincount(place, np.sum(heat*values, axis=1), minlength=2*count)

        before = passes(transmission).reshape(2, count)
        most = passes(transmission > 0).reshape(2, count)
        goal = np.minimum(np.sqrt(before[0]*before[1]), most.min(axis=0))
        goal = np.where(np.abs(before[0] - before[1]) <= 1e-12*before[0], before[0], goal)
        goal = np.tile(goal, 2)
        if np.any(np.abs(before.ravel() - goal) > 1e-12*goal):
            low, high = np.full(2*count, -30.0), np.full(2*count, 30.0)  # Logarithm of the factor
            for _ in range(60):
                middle = (low + high)/2
                less = passes(np.minimum(np.exp(middle)[place][:, None]*transmission, 1)) < goal
                low, high = np.where(less, middle, low), np.where(less, high, middle)
            transmission = np.minimum(np.exp(high)[place][:, None]*transmission, 1)
        return np.where((goal > 0)[place][:, None], transmission, 0), before

    def _order(self, place):
        """Cells (mode, interval of angles) sorted by side, group and wave vector in the plane"""
        number = [crystal.wave_number for crystal in self.spectra]
        if any(values is None for values in number):
            several = np.bincount(place[self.flux > 0]) > 1
            if np.any(several & (np.tile(self.keep, 2)[:len(several)] > 0)):
                raise ValueError("refraction needs wave numbers. load_phono3py gives them with cell=... . Or use keep=0")
            number = [np.ones(len(crystal.speed)) for crystal in self.spectra]
        plane = np.concatenate(number)[:, None]*np.sqrt((self.edges[1:] + self.edges[:-1])/2)
        return np.lexsort((plane.ravel(), np.repeat(place, len(self.width))))

    @classmethod
    def constant(cls, first: PhononSpectrum, second: PhononSpectrum, transmission: float, keep: float = 1.0) -> "Crossing":

        """
        The same probability for all phonons of the first crystal. That of the second one follows from the balance. Where the
        second crystal has too few phonons for it, the probability is lower
        """

        if not 0 <= transmission <= 1:
            raise ValueError(f"transmission must be between 0 and 1, not {transmission}")
        return cls._by_group(first, second, lambda one, two: (np.minimum(one*transmission, two)), keep)

    @classmethod
    def diffuse(cls, first: PhononSpectrum, second: PhononSpectrum) -> "Crossing":

        """
        Diffuse mismatch model: a phonon forgets where it came from, and leaves in any mode of its frequency on either side
        with a probability in proportion to C v cos(theta). Needs no table, and no fit
        """

        return cls._by_group(first, second, lambda one, two: one*two/np.maximum(one + two, 1e-300), 0.0)

    @classmethod
    def _by_group(cls, first, second, passes, keep):
        """One probability for each group and side. passes(F_1, F_2) is the heat that passes, for the heat that arrives"""
        groups = frequency_groups(first, second)
        count = max(group.max() for group in groups) + 1
        flux = [np.bincount(group, crystal.heat_capacity*crystal.speed*_carries(crystal)/4, minlength=count)
                for group, crystal in zip(groups, (first, second))]
        heat = passes(*flux)
        shares = [np.divide(heat, one, out=np.zeros(count), where=one > 0) for one in flux]
        return cls(first, second, [np.minimum(share[group], 1)[:, None] for share, group in zip(shares, groups)],
                   groups=groups, keep=keep)

    @classmethod
    def from_table(cls, first: PhononSpectrum, second: PhononSpectrum, table, swap: bool = False,
                   keep: float | None = None) -> "Crossing":

        """
        Transmission against frequency and angle from the harmonic Green's function, as in Example 18

        Modes look up their side, frequency and angle, and also their bands (transverse acoustic, longitudinal acoustic or
        optical) if both spectra have them. A table can have several rows for the same cell, as from WaveTable.angles: each
        mode is then split into as many equal parts, one for each row, and Crossing.spectra has all of them. A part belongs to
        a phonon until it scatters inside a crystal or passes the interface. So a phonon that is likely to pass at one
        interface is also likely to pass at the next one, which matters in thin layers.

        Where the table has no phonon, the mean over the angles or the bands is taken. Nothing passes at frequencies that the
        table does not have.

        :arg
            first, second: PhononSpectrum
                The crystals of side 0 and side 1 of the table, with frequencies and wave numbers
            table: path or array_like
                angles.<case>.csv.gz of Example 18 or 21, or its columns side, group, frequency [THz], angle [degrees],
                modes, transmission, refracted, shape (rows, 7)
            swap: bool
                True if the first spectrum is side 1 of the table
            keep: float
                Share of phonons that keep their wave vector in the plane. Default: "refracted" over "transmission" of the
                table, averaged over each group. It is known for phonons that pass and used for the others too
        """

        rows = np.asarray(table, dtype=float) if isinstance(table, (np.ndarray, list)) else \
            np.loadtxt(table, delimiter=",", skiprows=1)
        for crystal in (first, second):
            if crystal.frequency is None:
                raise ValueError("a table needs spectra with frequencies")
        side, band, frequency, angle, modes, value, kept = rows.T
        nu, row = np.unique(frequency, return_inverse=True)
        step = 2*angle.min()
        intervals = int(round(90/step))
        column = np.round(angle/step - 0.5).astype(int)
        side = side.astype(int) ^ int(swap)
        cell = np.ravel_multi_index((side, band.astype(int), row, column), (2, 3, len(nu), intervals))
        order = np.argsort(cell, kind="stable")
        starts = np.flatnonzero(np.diff(cell[order], prepend=-1))
        counts = np.diff(np.append(starts, len(cell)))
        copies = counts[0]
        if np.any(counts != copies):
            raise ValueError("all cells of the table need the same number of rows")
        copy = np.empty(len(cell), dtype=int)
        copy[order] = np.arange(len(cell)) % copies
        heat = np.zeros((3, copies, 2, 3, len(nu), intervals))  # Modes that arrive, pass, and pass with refraction
        np.add.at(heat, (slice(None), copy, side, band.astype(int), row, column), np.array([modes, modes*value, modes*kept]))

        def ratio(top, bottom, fallback):
            return np.divide(top, bottom, out=np.array(np.broadcast_to(fallback, top.shape)), where=bottom > 0)

        arrive, passes, refracted = heat
        by_side = ratio(passes.sum(axis=(2, 4)), arrive.sum(axis=(2, 4)), 0.0)[:, :, :, None]  # (copy, side, frequency, 1)
        by_angle = ratio(passes.sum(axis=2), arrive.sum(axis=2), by_side)  # All bands together
        if first.band is None or second.band is None:
            known = np.repeat(by_angle[:, :, None], 3, axis=2)
        else:
            own = ratio(passes.sum(axis=4), arrive.sum(axis=4), np.nan)[..., None]
            known = ratio(passes, arrive, np.where(np.isnan(own), by_angle[:, :, None], own))
        share = ratio(refracted.sum(axis=(0, 1, 2, 4)), passes.sum(axis=(0, 1, 2, 4)), 0.0)
        if copies > 1:
            first, second = _split(first, copies), _split(second, copies)

        groups = frequency_groups(first, second)
        result, weights, heats = [], [], []
        for number, crystal in enumerate((first, second)):
            nearest = np.argmin(np.abs(crystal.frequency[:, None] - nu), axis=1)
            outside = np.abs(crystal.frequency - nu[nearest]) > np.diff(nu).max()
            kind = np.zeros(len(nearest), dtype=int) if crystal.band is None else np.digitize(crystal.band, [2, 3])
            part = np.clip(known[np.arange(len(kind)) % copies, number, kind, nearest], 0, 1)
            part[outside] = 0
            result.append(part)
            heats.append(crystal.heat_capacity*crystal.speed*_carries(crystal)*part.mean(axis=1))
            weights.append(share[nearest])
        if keep is None:
            index, heat = np.concatenate(groups), np.concatenate(heats)
            total = np.bincount(index, heat)
            keep = np.clip(np.divide(np.bincount(index, heat*np.concatenate(weights)), total, out=np.zeros(len(total)),
                                     where=total > 0), 0, 1)
        return cls(first, second, result, np.linspace(0, 90, intervals + 1), groups, keep)

    def square(self, axis: int) -> np.ndarray:
        """Mean square of the direction of travel of each mode along an axis [unit-less], shape (modes,)"""
        return np.full(len(self.side), 1/3)

    def directions(self, mode: np.ndarray, rng) -> np.ndarray:
        """Random unit vectors, for phonons in the crystal, shape (num, 3)"""
        return _isotropic(len(mode), rng)

    def beyond(self, values: np.ndarray) -> np.ndarray:
        """Mean of "values" (one for each mode) over the modes that phonons of the same group have on the other side, (modes,)"""
        return _beyond(values, self.flux*(self.transmission @ self.width), self.group, self.side)

    @property
    def conductance(self) -> float:
        """Heat that passes over the difference of the temperatures of the phonons that arrive, sum F t [W/(m^2 K)]"""
        return float(np.sum(self._through.total[:self._count]))

    @property
    def resistance(self) -> float:

        """
        Resistance of the interface alone [m^2 K/W], from equilibrium temperatures on both sides, as interface_resistance in
        interfacephonons.interface_conductance: 1/h - (1/h_1 + 1/h_2)/2 with h_1 = sum F over the first crystal. 0 between equal crystals
        with t = 1. It is meant for crystals much thicker than the mean free paths, and close to the ray tracing there, but not
        exact, because phonons do not arrive with one temperature
        """

        own = np.bincount(self.side, self.flux)
        return 1/self.conductance - (1/own).sum()/2 if self.conductance > 0 else np.inf

    def cross(self, mode: np.ndarray, direction: np.ndarray, normal: np.ndarray, rng):

        """
        Phonons that meet the interface

        :arg
            mode: np.ndarray
                Numbers of their modes, shape (n,). The mode tells the side
            direction: np.ndarray
                Unit vectors along the velocity, shape (n, 3)
            normal: np.ndarray
                Unit normals of the interface that point to the other side, shape (n, 3)
        :returns
            mode, direction: np.ndarray
                After the interface
            passed: np.ndarray
                True for those on the other side, shape (n,)
        """

        up = np.clip(np.sum(direction*normal, axis=1), 0, 1)
        sine = np.clip(1 - up**2, 0, 1)
        column = np.clip(np.searchsorted(self.edges, sine, side="right") - 1, 0, len(self.width) - 1)
        passed = rng.random(len(mode)) < self.transmission[mode, column]
        keeps = rng.random(len(mode)) < self.keep[self.group[mode]]

        new_mode, new_sine = mode.copy(), sine.copy()
        plane = direction - up[:, None]*normal
        length = np.linalg.norm(plane, axis=1)
        aside = ~keeps | (length < 1e-9)
        if aside.any():  # A random direction about the normal
            number = aside.sum()
            away = rng.normal(size=(number, 3))
            away -= np.sum(away*normal[aside], axis=1, keepdims=True)*normal[aside]
            plane[aside], length[aside] = away, np.linalg.norm(away, axis=1)
        plane /= length[:, None]

        here = self._place[mode]
        there = (here + self._count) % (2*self._count)
        part = np.clip((sine - self.edges[column])/self.width[column], 0, 1)
        for cells, chosen, target, kept in ((self._through, passed & keeps, there, True),
                                            (self._through, passed & ~keeps, there, False),
                                            (self._back, ~passed & ~keeps, here, False)):
            index = np.flatnonzero(chosen)
            if not index.size:
                continue
            share = cells.share(mode[index], column[index], part[index], here[index]) if kept else rng.random(len(index))
            new_mode[index], to, inside = cells.find(share, target[index])
            new_sine[index] = self.edges[to] + inside*self.width[to]
        sign = np.where(passed, 1.0, -1.0)
        result = (sign*np.sqrt(np.clip(1 - new_sine, 0, 1)))[:, None]*normal + np.sqrt(new_sine)[:, None]*plane
        return new_mode, result, passed


class _Cells:

    """
    Heat in the cells (mode, interval of angles), sorted by "order" within each place (side and group)

    :arg
        heat: np.ndarray
            Shape (modes, angles)
        order: np.ndarray
            Numbers of the cells, place after place
    """

    def __init__(self, heat, order, place, places):
        self.angles = heat.shape[1]
        self.order, sorted_heat = order, heat.ravel()[order]
        self.end = np.cumsum(sorted_heat)
        self.rank = np.empty(len(order), dtype=int)
        self.rank[order] = np.arange(len(order))
        last = np.cumsum(np.bincount(place, minlength=places))*self.angles
        ends = np.concatenate([[0.0], self.end])
        self.first, self.last = np.concatenate([[0], last[:-1]]), last
        self.start = ends[self.first]
        self.total = ends[last] - self.start
        self.begin = ends[:-1]

    def share(self, mode, column, part, place):
        """Share of the heat of a place that comes before a point in a cell, from 0 to 1"""
        rank = self.rank[mode*self.angles + column]
        point = self.begin[rank] + part*(self.end[rank] - self.begin[rank])
        return (point - self.start[place])/self.total[place]

    def find(self, share, place):
        """The inverse of "share": mode, interval of angles and position in the cell"""
        point = self.start[place] + share*self.total[place]
        rank = np.clip(np.searchsorted(self.end, point, side="right"), self.first[place], self.last[place] - 1)
        heat = self.end[rank] - self.begin[rank]
        inside = np.divide(point - self.begin[rank], heat, out=np.full(len(rank), 0.5), where=heat > 0)
        cell = self.order[rank]
        return cell//self.angles, cell % self.angles, np.clip(inside, 0, 1)
