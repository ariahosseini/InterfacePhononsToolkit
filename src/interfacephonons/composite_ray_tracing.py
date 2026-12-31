"""
Ray tracing through two crystals: superlattices, and wires or particles of one crystal in another one (nanocomposites)

    from interfacephonons.composite_ray_tracing import Inclusions, Layers, composite_transport
    from interfacephonons.interface_crossing import Crossing

    contact = Crossing.from_table(silicon, germanium, "angles.ge-001-cold.csv.gz")
    run = composite_transport(Layers(10e-9, 10e-9), contact)                       # superlattice, heat across the layers
                                                                                   # (better with wave_crossing.py)
    run = composite_transport(Inclusions.cubic(40e-9, 10e-9), contact)             # germanium spheres in silicon
    print(run.kappa, run.kappa_se, run.kappa_along)                                # W/(m K)
    acf, acf_se = composite_acf(Layers(10e-9, 10e-9), contact, time)               # heat current auto-correlation

A phonon flies straight through one crystal until it scatters there or meets an interface. Inside a crystal its energy is
emitted again at the same place, in the mode i of that crystal with a probability in proportion to C_i/tau_i and in a random
direction, as in endless_paths.py. At an interface, interface_crossing.py decides, or for superlattices wave_crossing.py,
which has the real phonons of both crystals and their S matrix.

Conductivity. This is the Green-Kubo relation at equilibrium for the whole piece of material, not for each crystal. It needs
no temperature jump and no resistance as input. temperature_field.py explains how it follows from single flights: with the
displacement d along x in a flight from r0 to r1, and the shape x + g(r) of the temperature field in a unit gradient,

    kappa = min_g sum over both crystals of  f sum_i C_i/tau_i <(d + g(r1) - g(r0))^2>/2

f is the volume fraction. Here g has functions of its own in each crystal, so it can jump at the interface. The minimum needs
detailed balance, which Crossing has. Few functions give a value that is too high, never too low: composite_acf and
path_conductivity follow long paths instead and need no such functions.

What is left out: the interference of waves that are reflected at several interfaces, which matters for layers thinner than
the length over which phonons are coherent, a change of the lifetimes at the interface, and strain. On a curved interface the
transmission is that of the flat one, at the angle to the local normal.

Units: SI, or any consistent set for spectra that are made up. Heat flows along x.
"""

from dataclasses import dataclass

import numpy as np

from .endless_paths import _control_variate, average, flux_correlation
from .interface_crossing import Crossing
from .temperature_field import FlightAverages, conductivity, solve
from .wave_crossing import WaveCrossing


class Layers:

    """
    Superlattice: layers of the first and of the second crystal by turns, normal to x

    :arg
        first, second: float
            Thickness of the layers [m]
    """

    along = 1  # Axis along which nothing changes

    def __init__(self, first: float, second: float):
        if not (first > 0 and second > 0):
            raise ValueError("layers need a positive thickness")
        self.first, self.second, self.period = float(first), float(second), float(first) + float(second)

    @property
    def fraction(self) -> float:
        """Volume fraction of the second crystal [unit-less]"""
        return self.second/self.period

    @property
    def interface_density(self) -> float:
        """Area of the interfaces per volume [1/m]"""
        return 2/self.period

    # The state of a phonon is its place from the middle of its layer over the thickness, -1/2 to 1/2, and the side
    def start(self, side, rng):
        """Random places in the crystal "side" of each phonon: x [unit-less], shape (n, 1), and nothing else to know"""
        return rng.uniform(-0.5, 0.5, (len(side), 1)), np.zeros(len(side), dtype=int)

    def fly(self, place, inside, direction, side, longest):
        """
        Move the phonons to the end of their layer, or by the distance "longest" if that is shorter

        :returns
            place, inside: the new state
            length: np.ndarray
                Distance [m], shape (n,)
            normal: np.ndarray
                Normal of the interface towards the other crystal, zeros if the phonon has not reached one, shape (n, 3)
        """
        thickness = np.where(side == 0, self.first, self.second)
        sign = np.where(direction[:, 0] > 0, 1.0, -1.0)
        with np.errstate(divide="ignore"):
            length = np.maximum(0.5 - sign*place[:, 0], 0)*thickness/np.abs(direction[:, 0])
        hit = length < longest
        length = np.where(hit, length, longest)
        x = np.where(hit, sign*0.5, np.clip(place[:, 0] + direction[:, 0]*length/thickness, -0.5, 0.5))
        normal = np.zeros((len(side), 3))
        normal[hit, 0] = sign[hit]
        return x[:, None], inside, length, normal

    def enter(self, place, inside, side):
        """The state after a phonon at an interface has entered the crystal "side" (from there on)"""
        return -place, inside

    size = 12

    def functions(self, place, inside, side):
        """Functions of the place that describe the temperature, shape (n, size): 6 odd Legendre polynomials in each layer"""
        odd = np.polynomial.legendre.legvander(2*place[:, 0], 11)[:, 1::2]
        return np.column_stack([odd*(side == 0)[:, None], odd*(side == 1)[:, None]])


class Inclusions:

    """
    Spheres, or cylinders along z, of the second crystal in the first one, in a box that repeats

    :arg
        box: array_like
            Edges of the box along x, y and z [m], shape (3,). z has no effect for cylinders
        centers: array_like
            Places of the centers [m], shape (n, 3)
        radius: float
            Radius of all of them [m]. They must not overlap
        shape: str
            "sphere" or "cylinder"
    """

    def __init__(self, box, centers, radius: float, shape: str = "sphere"):
        if shape not in ("sphere", "cylinder"):
            raise ValueError(f'shape must be "sphere" or "cylinder", not {shape!r}')
        self.box = np.asarray(box, dtype=float)
        self.radius, self.shape = float(radius), shape
        self.axes = 3 if shape == "sphere" else 2  # The first two axes count for cylinders
        self.along = None if shape == "sphere" else 2
        if self.box.shape != (3,) or not (np.all(self.box > 0) and radius > 0):
            raise ValueError("the box needs three positive edges and the radius must be positive")
        self.centers = np.mod(np.atleast_2d(np.asarray(centers, dtype=float)), self.box)[:, :self.axes]
        shifts = np.stack(np.meshgrid(*[[0, -1, 1]]*self.axes, indexing="ij"), -1).reshape(-1, self.axes)
        images = self.centers + shifts[:, None]*self.box[:self.axes]
        apart = np.linalg.norm(images[:, None] - self.centers[:, None], axis=-1)  # (shift, center, center)
        apart[0][np.diag_indices(len(self.centers))] = np.inf
        if apart.min() < 2*self.radius:
            raise ValueError("the inclusions overlap")
        images = images.reshape(-1, self.axes)
        # Those that reach into the box
        near = np.linalg.norm(images - np.clip(images, 0, self.box[:self.axes]), axis=1) < self.radius
        self.images, self.owner = images[near], np.tile(np.arange(len(self.centers)), len(shifts))[near]

    @classmethod
    def cubic(cls, spacing: float, radius: float, shape: str = "sphere") -> "Inclusions":
        """One in each cube (sphere) or square (cylinder) with the edge "spacing" [m]"""
        return cls([spacing]*3, [[spacing/2]*3], radius, shape)

    @classmethod
    def random(cls, box, number: int, radius: float, shape: str = "sphere", rng=None, tries: int = 10000) -> "Inclusions":

        """
        "number" of them at random places without overlap, put in one after the other. Works up to a volume fraction of about
        0.3
        """

        rng, box = np.random.default_rng(rng), np.asarray(box, dtype=float)
        axes = 3 if shape == "sphere" else 2
        centers = np.empty((0, 3))
        for _ in range(tries):
            if len(centers) == number:
                return cls(box, centers, radius, shape)
            new = rng.uniform(0, box)
            away = (centers - new)[:, :axes]
            away -= box[:axes]*np.round(away/box[:axes])
            if not len(centers) or np.linalg.norm(away, axis=1).min() > 2*radius:
                centers = np.vstack([centers, new])
        raise ValueError("found no place for all inclusions")

    @property
    def fraction(self) -> float:
        """Volume fraction of the inclusions [unit-less]"""
        one = 4/3*np.pi*self.radius**3 if self.shape == "sphere" else np.pi*self.radius**2
        return len(self.centers)*one/np.prod(self.box[:self.axes])

    @property
    def interface_density(self) -> float:
        """Area of the interfaces per volume [1/m]"""
        return self.fraction*self.axes/self.radius

    # The state of a phonon is its place [m] in the box for the first crystal, and from the center of the inclusion for the
    # second one, with the number of the inclusion
    def start(self, side, rng):
        """Random places in the crystal "side" of each phonon [m], shape (n, axes), and the number of the inclusion"""
        place, inside = np.zeros((len(side), self.axes)), np.zeros(len(side), dtype=int)
        within = np.flatnonzero(side == 1)
        ball = rng.normal(size=(len(within), self.axes))
        ball *= (self.radius*rng.random(len(within))**(1/self.axes)/np.linalg.norm(ball, axis=1))[:, None]
        place[within], inside[within] = ball, rng.integers(len(self.centers), size=len(within))
        left = np.flatnonzero(side == 0)
        while left.size:
            place[left] = rng.uniform(0, self.box[:self.axes], (len(left), self.axes))
            away = np.linalg.norm(place[left, None] - self.images, axis=-1).min(axis=1)
            left = left[away < self.radius]
        return place, inside

    def fly(self, place, inside, direction, side, longest):
        """As in Layers. A flight also ends where the phonon leaves the box, with zeros for the normal"""
        flat = direction[:, :self.axes]
        length, normal = np.array(longest, dtype=float), np.zeros((len(side), 3))
        place, inside = place.copy(), inside.copy()
        square = np.sum(flat**2, axis=1)

        within = np.flatnonzero(side == 1)
        along = np.sum(place[within]*flat[within], axis=1)
        gap = np.sum(place[within]**2, axis=1) - self.radius**2
        root = np.sqrt(np.maximum(along**2 - square[within]*gap, 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            chord = np.where(square[within] > 0, (root - along)/square[within], np.inf)
        ends = chord < length[within]
        out = within[ends]
        length[out] = np.maximum(chord[ends], 0)
        place[within] += flat[within]*length[within, None]
        place[out] *= self.radius/np.linalg.norm(place[out], axis=1, keepdims=True)
        normal[out, :self.axes] = place[out]/self.radius

        outside = np.flatnonzero(side == 0)
        size = self.box[:self.axes]
        there, move = place[outside], flat[outside]
        with np.errstate(divide="ignore", invalid="ignore"):
            to_wall = np.where(move > 0, (size - there)/move, np.where(move < 0, -there/move, np.inf))
        wall = np.argmin(to_wall, axis=1)
        first = np.maximum(to_wall[np.arange(len(wall)), wall], 0)
        away = there[:, None] - self.images
        along = np.einsum("nia,na->ni", away, move)
        inner = along**2 - square[outside, None]*(np.sum(away**2, axis=2) - self.radius**2)
        meets = (along < 0) & (inner > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.where(meets, (-along - np.sqrt(np.maximum(inner, 0)))/square[outside, None], np.inf)
        image = np.argmin(reach, axis=1)
        reach = np.maximum(reach[np.arange(len(image)), image], 0)
        limit = length[outside]
        hit = (reach < limit) & (reach <= first)
        crosses = ~hit & (first < limit)
        length[outside] = np.where(hit, reach, np.where(crosses, first, limit))
        there = there + move*length[outside, None]
        index = np.flatnonzero(crosses)  # To the other side of the box
        there[index, wall[index]] = np.where(move[index, wall[index]] > 0, 0, size[wall[index]])
        center = self.images[image[hit]]
        inward = center - there[hit]
        inward /= np.linalg.norm(inward, axis=1, keepdims=True)
        there[hit] = center - self.radius*inward
        place[outside] = there
        normal[outside[hit], :self.axes] = inward
        inside[outside[hit]] = self.owner[image[hit]]
        return place, inside, length, normal

    def enter(self, place, inside, side):
        """The state after a phonon at an interface has entered the crystal "side" (from there on)"""
        size, center = self.box[:self.axes], self.centers[inside]
        relative = place - center
        relative = relative - size*np.round(relative/size)
        relative *= self.radius/np.linalg.norm(relative, axis=1, keepdims=True)
        return np.where((side == 1)[:, None], relative, np.mod(center + place, size)), inside

    @property
    def size(self) -> int:
        """Number of functions for the temperature"""
        number = len(self.centers)
        return 15 if number == 1 else 8*number + 14

    def functions(self, place, inside, side):

        """
        Functions of the place that describe the temperature [unit-less], shape (n, size)

        In each inclusion: the first terms of a power series that is odd in x, and a constant if there are several inclusions.
        In the matrix: the field of a dipole at the center of each inclusion and of three similar ones that fall off in
        another way, all made periodic. Then eight products of them with cosines of the period of the box, summed over the
        inclusions, for neighbours that are close to each other, and for several inclusions waves with the period of the box.
        """

        number, size = len(self.centers), self.box[:self.axes]
        many = number > 1
        within = side == 1
        r = place[within]/self.radius
        x, square = r[:, 0], np.sum(r**2, axis=1)
        series = [x, x*square, x**3] + ([np.ones(len(x))] if many else [])
        own = np.zeros((len(place), number, len(series)))
        own[np.flatnonzero(within), inside[within]] = np.column_stack(series)

        outside = np.flatnonzero(~within)
        phase = 2*np.pi*(place[outside, None] - self.centers)/size
        x = np.sin(phase[..., 0])*size[0]/(2*np.pi*self.radius)
        distance = np.sum((size/np.pi*np.sin(phase/2)/self.radius)**2, axis=2)  # Squared, over the radius
        dipole, sharp = x*distance**(-self.axes/2), x*distance**(-self.axes)
        ahead, across = np.cos(phase[..., 0]), np.cos(phase[..., 1:]).sum(axis=2)
        around = np.zeros((len(place), number, 4))
        around[outside] = np.stack([x, x*distance**-0.5, dipole, dipole/distance], axis=2)
        between = np.zeros((len(place), 8))
        between[outside] = np.stack([x*ahead, x*across, x*ahead*across, dipole*ahead, dipole*across, sharp, sharp*ahead,
                                     sharp*across], axis=2).sum(axis=1)
        parts = [own.reshape(len(place), -1), around.reshape(len(place), -1), between]
        if many:
            waves = np.zeros((len(place), 6))
            angle = 2*np.pi*place[outside]/size
            waves[outside] = np.column_stack([call(value) for value in (angle[:, 0], 2*angle[:, 0], angle[:, 1])
                                              for call in (np.sin, np.cos)])
            parts.append(waves)
        return np.column_stack(parts)


class _Mixture:

    """
    The modes of both crystals of a composite, in the numbers of Crossing, and probabilities to start in them

    rate: f C/tau of each mode, how much heat is emitted [W/(m^3 K)], shape (modes,)
    capacity: f C [J/(m^3 K)]
    kappa: f C v_x^2 tau of each mode [W/(m K)]
    bulk, bulk_along: sum of it, for the axes x and geometry.along [W/(m K)]
    """

    def __init__(self, geometry, crossing: Crossing | WaveCrossing):
        if getattr(crossing, "layers_only", False) and not isinstance(geometry, Layers):
            raise ValueError("a WaveCrossing is only known for flat layers. Use Crossing.from_table with WaveTable.angles")
        live = (crossing.capacity > 0) & (crossing.lifetime > 0)
        self.side, self.speed = crossing.side, crossing.speed
        self.lifetime = np.where(live, crossing.lifetime, 1.0)
        self.free_path = self.speed*self.lifetime
        self.capacity = np.array([1 - geometry.fraction, geometry.fraction])[self.side]*live*crossing.capacity
        self.rate = self.capacity/self.lifetime
        self._beyond = self.rate*crossing.beyond(self.free_path**2)
        conducts = self.capacity*self.speed*self.free_path
        self.kappa = conducts*crossing.square(0)
        self.bulk = float(self.kappa.sum())
        self.bulk_along = None if geometry.along is None else float(np.sum(conducts*crossing.square(geometry.along)))
        self._emitted = [np.cumsum(np.where(self.side == side, self.rate, 0)) for side in (0, 1)]

    def start(self, num, rng):
        """
        Modes of flights and their weights [W/(m^3 K)], shape (num,). Few emitted phonons carry much heat, so the flights start
        with a quarter of the probability in proportion to the conductivity, the heat flux and the rate each, and to the rate
        times the square of the mean free path that the phonon can have in the other crystal
        """
        parts = [values/values.sum() for values in (self.kappa, self.capacity*self.speed, self.rate, self._beyond) if values.any()]
        chance = sum(parts)/len(parts)
        mode = _draw(np.cumsum(chance), num, rng)
        return mode, self.rate[mode]/chance[mode]

    def emit(self, side, rng):
        """Modes in which heat is emitted inside the crystal "side" of each phonon"""
        mode = np.empty(len(side), dtype=int)
        for one in (0, 1):
            here = side == one
            mode[here] = _draw(self._emitted[one], here.sum(), rng)
        return mode


def _draw(cumulative, num, rng):
    return np.minimum(np.searchsorted(cumulative, rng.uniform(0, cumulative[-1], num), side="right"), len(cumulative) - 1)


def _flights(geometry, crossing: Crossing | WaveCrossing, mixture: _Mixture, mode, rng):

    """
    Follow phonons from where they are emitted to where they scatter inside a crystal

    :returns
        displacement, free: np.ndarray
            Of each phonon, and without interfaces [m], shape (num, 3)
        begin, end: np.ndarray
            Functions of the temperature at both ends, shape (num, geometry.size)
    """

    num = len(mode)
    direction, left = crossing.directions(mode, rng), rng.exponential(1.0, num)  # In mean free paths
    place, inside = geometry.start(mixture.side[mode], rng)
    begin, end = geometry.functions(place, inside, mixture.side[mode]), np.empty((num, geometry.size))
    free = direction*(left*mixture.free_path[mode])[:, None]
    displacement = np.zeros((num, 3))
    alive = np.arange(num)
    while alive.size:
        path, side = mixture.free_path[mode], mixture.side[mode]
        longest = left*path
        place, inside, length, normal = geometry.fly(place, inside, direction, side, longest)
        displacement[alive] += direction*length[:, None]
        ended = length >= longest
        if ended.any():
            end[alive[ended]] = geometry.functions(place[ended], inside[ended], side[ended])
            going = ~ended
            alive, mode, place, inside, direction, normal, left, path, length = (
                values[going] for values in (alive, mode, place, inside, direction, normal, left, path, length))
        with np.errstate(divide="ignore", invalid="ignore"):
            left = left - length/path
        left = np.maximum(left, 0)
        _meet(geometry, crossing, place, inside, mode, direction, normal, rng)
    return displacement, free, begin, end


def _meet(geometry, crossing, place, inside, mode, direction, normal, rng):
    """Phonons with a normal that is not zero meet the interface. Changes the arrays"""
    hit = np.flatnonzero(np.any(normal != 0, axis=1))
    if hit.size:
        mode[hit], direction[hit], passed = crossing.cross(mode[hit], direction[hit], normal[hit], rng)
        hit = hit[passed]
        place[hit], inside[hit] = geometry.enter(place[hit], inside[hit], crossing.side[mode[hit]])


@dataclass
class CompositeResult:

    """
    Conductivity of a composite

    kappa, kappa_se: along x and its standard error [W/(m K)]
    kappa_along, kappa_along_se: along the layers (y) or the cylinders (z) [W/(m K)]. None for spheres
    bulk: mean along x of the two crystals weighted by volume, an upper limit [W/(m K)]
    field: coefficients of the functions in the temperature x + g [m], shape (geometry.size,)
    mode, heat: number of the mode in which each flight starts, and its part of "kappa" [W/(m K)], shape (num_phonons,)
    """

    geometry: Layers | Inclusions
    crossing: Crossing | WaveCrossing
    kappa: float
    kappa_se: float
    kappa_along: float | None
    kappa_along_se: float | None
    bulk: float
    field: np.ndarray
    mode: np.ndarray
    heat: np.ndarray

    def temperature(self, place, side, inside=None) -> np.ndarray:

        """
        The part g of the temperature x + g in a unit gradient [m], shape (n,)

        :arg
            place: array_like
                For Layers: from the middle of the layer over its thickness, -1/2 to 1/2, shape (n, 1). For Inclusions: in
                the box, or from the center of the inclusion if side is 1 [m], shape (n, 2 or 3)
            side: array_like
                0 or 1, shape (n,)
            inside: array_like
                Numbers of the inclusions, shape (n,)
        """

        side = np.asarray(side)
        inside = np.zeros(len(side), dtype=int) if inside is None else np.asarray(inside)
        return self.geometry.functions(np.asarray(place, dtype=float), inside, side) @ self.field

    def distribution(self, edges):

        """
        How "kappa" is distributed over the frequency

        :arg
            edges: array_like
                Limits of the bins [THz], shape (n + 1,)
        :returns
            kappa, bulk: np.ndarray
                Conductivity in each bin, and the same without interfaces, from both crystals [W/(m K)], shape (n,)
        """

        frequency = self.crossing.frequency
        if frequency is None:
            raise ValueError("these spectra have no frequencies")
        mixture = _Mixture(self.geometry, self.crossing)
        return (np.histogram(frequency[self.mode], edges, weights=self.heat)[0],
                np.histogram(frequency, edges, weights=mixture.kappa)[0])


def composite_transport(geometry, crossing: Crossing | WaveCrossing, num_phonons: int = 40000, rng=None,
                        chunk: int = 10000) -> CompositeResult:

    """
    Conductivity of two crystals with interfaces between them

    :arg
        geometry: Layers or Inclusions
            Side 0 of the crossing is the first layer, or the crystal around the inclusions
        crossing: Crossing or WaveCrossing
            The interface, with the phonons of both crystals. WaveCrossing is for Layers alone
        num_phonons: int
            Number of flights
        rng: None, int or np.random.Generator
            Generator or its seed
        chunk: int
            Number of phonons held in memory together
    """

    rng, mixture = np.random.default_rng(rng), _Mixture(geometry, crossing)
    averages = FlightAverages(num_phonons, geometry.size)
    parts, along = [], []
    unit = getattr(geometry, "period", None) or geometry.radius
    for first in range(0, num_phonons, chunk):
        num = min(chunk, num_phonons - first)
        mode, weight = mixture.start(num, rng)
        displacement, free, begin, end = _flights(geometry, crossing, mixture, mode.copy(), rng)
        scale = np.sqrt(weight)
        change = (end - begin)*scale[:, None]
        averages.add(np.arange(num), displacement[:, 0]/unit*scale, free[:, 0]/unit*scale, np.zeros_like(change), change)
        parts.append((mode, displacement[:, 0]*scale, change*unit))
        if geometry.along is not None:
            along.append(np.column_stack([displacement[:, geometry.along], free[:, geometry.along]])**2*weight[:, None]/2)
    moments = averages.moments(mixture.bulk/unit**2)
    kappa, kappa_se = (value*mixture.bulk for value in conductivity(moments, averages.shape))
    field = solve(moments.mean(axis=0), averages.shape)[1][1:]
    mode, moved, change = (np.concatenate(values) for values in zip(*parts))
    heat = moved*(moved + change @ field)/2/num_phonons
    result = CompositeResult(geometry, crossing, kappa, kappa_se, None, None, mixture.bulk, field*unit, mode, heat)
    if along:
        along = np.concatenate(along)
        mean, error = _control_variate(along[:, :1], along[:, 1:], expected=mixture.bulk_along)
        result.kappa_along, result.kappa_along_se = float(mean[0]), float(error[0])
    return result


def _trace_endless(recorder, num: int, geometry, crossing: Crossing | WaveCrossing, mixture: _Mixture, rng):

    """
    Follow "num" phonons that are emitted again where they scatter inside a crystal, until the endless_paths.Recorder is full
    """

    mode = _draw(np.cumsum(mixture.capacity), num, rng)
    direction, left = crossing.directions(mode, rng), rng.exponential(1.0, num)  # In mean lifetimes
    place, inside = geometry.start(mixture.side[mode], rng)
    while not recorder.done:
        speed, lifetime = mixture.speed[mode], mixture.lifetime[mode]
        longest = left*lifetime*speed
        place, inside, length, normal = geometry.fly(place, inside, direction, mixture.side[mode], longest)
        ended = length >= longest
        with np.errstate(divide="ignore", invalid="ignore"):
            duration = np.where(ended, left*lifetime, length/speed)
        velocity = direction*speed[:, None]
        recorder.record(duration, velocity, velocity, ~ended & np.any(normal != 0, axis=1))
        left = np.maximum(left - duration/lifetime, 0)
        normal[ended] = 0
        _meet(geometry, crossing, place, inside, mode, direction, normal, rng)
        number = int(ended.sum())
        mode[ended] = mixture.emit(mixture.side[mode[ended]], rng)
        direction[ended], left[ended] = crossing.directions(mode[ended], rng), rng.exponential(1.0, number)


def composite_acf(geometry, crossing: Crossing | WaveCrossing, time, num_phonons: int = 10000, rng=None, chunk: int = 2000):

    """
    Heat current auto-correlation of a composite along x, y and z

    The heat current is that of the whole piece of material. The integral over all times is the conductivity, but "kappa" of
    composite_transport has far less noise.

    :arg
        geometry, crossing, num_phonons, rng, chunk: see composite_transport
        time: array_like
            Correlation times, evenly spaced from 0 [s], shape (n,). The flux is averaged over one step
    :returns
        acf, acf_se: np.ndarray
            Auto-correlation and its standard error [W/(m K s)], shape (n, 3)
    """

    rng, mixture = np.random.default_rng(rng), _Mixture(geometry, crossing)
    acf, acf_se = flux_correlation(lambda recorder, num: _trace_endless(recorder, num, geometry, crossing, mixture, rng),
                                   time, num_phonons, chunk)
    return acf*mixture.capacity.sum(), acf_se*mixture.capacity.sum()


def path_conductivity(geometry, crossing: Crossing | WaveCrossing, window: float, num_phonons: int = 10000, rng=None,
                      chunk: int = 5000):

    """
    Conductivity along x, y and z from the displacement along long paths, to check composite_transport

    :arg
        geometry, crossing, num_phonons, rng, chunk: see composite_transport
        window: float
            Time after which the flux has forgotten its past [s], see endless_paths.default_window. A path lasts 5 windows
    :returns
        kappa, kappa_se: np.ndarray
            Conductivity and its standard error [W/(m K)], shape (3,)
    """

    rng, mixture = np.random.default_rng(rng), _Mixture(geometry, crossing)
    mean, error = average(lambda recorder, num: _trace_endless(recorder, num, geometry, crossing, mixture, rng),
                          num_phonons, chunk, window, 0.0, 0).kappa
    return mean*mixture.capacity.sum(), error*mixture.capacity.sum()
