"""
Pores at any place and of any size, and membranes: the geometry for the ray tracing of pore_ray_tracing.py

    from interfacephonons.phonon_spectrum import load_silicon
    from interfacephonons.phonon_transport import transport
    from interfacephonons.pore_cell import PoreCell, random_pores

    radii = 20e-9*rng.lognormal(0, 0.3, 24)                               # [m], any distribution
    pores = random_pores(radii, porosity=0.2, thickness=100e-9, rng=1)    # holes through a membrane of 100 nm
    run = transport(pores, load_silicon(300), rng=1)

A PoreCell is a rectangle that repeats along x and y, with cylindrical pores along z. Without a thickness it is a crystal
without end along z. With one it is a membrane with a surface at z = -thickness/2 and one at thickness/2, and the pores go
through it. Heat flows along x, in the plane of the membrane. "turned" swaps x and y.

simulate_pores, pore_suppression_table, pore_spectrum_acf and transport take a PoreCell in place of a PoreLattice, which
remains for the regular layouts of the papers. Results are per volume of solid. Multiply them by 1 - porosity for the
conductivity of the porous material.

How it works: the cell is divided into boxes, each with a list of the pores that reach into it. A phonon flies from box to
box and only looks at the pores of its box, so the time for a flight does not grow with the number of pores.

Units: any consistent set for lengths, as in pore_ray_tracing.py.
"""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

NODES = 100  # Most points of the mesh for the temperature field, see PoreCell.field_functions


@dataclass(frozen=True, eq=False)
class PoreCell:

    """
    Rectangle that repeats along x and y, with cylindrical pores along z

    length, width: size of the cell along x and y [length]
    pores: x, y and radius of each pore [length], shape (n, 3). They must not overlap, also not with their copies in the
        neighbouring cells. An empty list is a crystal or film without pores
    thickness: of the membrane, along z [length]. None: no surfaces
    surface_specularity: probability that the membrane surfaces reflect like a mirror [unit-less]. None: the surfaces are
        like those of the pores, whatever those are
    """

    length: float
    width: float
    pores: np.ndarray = ()
    thickness: float | None = None
    surface_specularity: float | None = None
    _shared: dict = field(default_factory=dict, repr=False)  # What does not change with the unit of length, see "over"

    def __post_init__(self):
        pores = np.array(self.pores, dtype=float).reshape(-1, 3)
        pores[:, :2] -= np.floor(pores[:, :2]/(self.length, self.width))*(self.length, self.width)
        object.__setattr__(self, "pores", pores)
        if not (self.length > 0 and self.width > 0 and (self.thickness is None or self.thickness > 0)):
            raise ValueError("length, width and thickness must be positive")
        if self.thickness is None and not len(pores):
            raise ValueError("a cell needs pores or a thickness")
        if self.surface_specularity is not None:
            if self.thickness is None:
                raise ValueError("surface_specularity needs a thickness")
            if not 0 <= self.surface_specularity <= 1:
                raise ValueError(f"surface_specularity must be between 0 and 1, not {self.surface_specularity}")
        if not np.all(np.isfinite(pores)) or np.any(pores[:, 2] <= 0):
            raise ValueError("pores need finite places and positive radii")
        if self.neck <= 0:
            raise ValueError(f"pores overlap by {-self.neck}")

    @classmethod
    def from_lattice(cls, lattice, thickness: float | None = None, surface_specularity: float | None = None) -> "PoreCell":
        """The pores of a pore_ray_tracing.PoreLattice, also as holes through a membrane"""
        rows = 1 if lattice.shift == 0 else 2
        pores = [(row*lattice.shift, row*lattice.pitch, lattice.radius) for row in range(rows) if lattice.radius > 0]
        return cls(lattice.spacing, rows*lattice.pitch, pores, thickness, surface_specularity)

    @property
    def spacing(self) -> float:
        """
        Unit of length of the Knudsen number: the mean distance of the pores, sqrt(length*width/number of pores), or the
        thickness of a film without pores [length]
        """
        return np.sqrt(self.length*self.width/len(self.pores)) if len(self.pores) else self.thickness

    @property
    def extent(self) -> float:
        """Distance over which the temperature can vary, half of the cell but at least "spacing" [length]"""
        return max(self.length/2, self.width/2, self.spacing) if len(self.pores) else self.spacing

    @property
    def porosity(self) -> float:
        """Volume fraction of the pores [unit-less]"""
        return float(np.pi*np.sum(self.pores[:, 2]**2)/(self.length*self.width))

    @property
    def surface_to_volume(self) -> float:
        """Surface of the pores and the membrane per volume of solid [1/length]"""
        walls = 2*np.pi*np.sum(self.pores[:, 2])/(self.length*self.width*(1 - self.porosity))
        return float(walls + (2/self.thickness if self.thickness else 0))

    @cached_property
    def neck(self) -> float:
        """Smallest distance between two pores [length]. Infinite without pores"""
        smallest = np.inf
        for i, (x, y, radius) in enumerate(self.pores):
            dx, dy = self.pores[i:, 0] - x, self.pores[i:, 1] - y
            dx, dy = dx - self.length*np.round(dx/self.length), dy - self.width*np.round(dy/self.width)
            gap = np.hypot(dx, dy) - self.pores[i:, 2] - radius
            gap[0] = min(self.length, self.width) - 2*radius  # To its own copies
            smallest = min(smallest, gap.min())
        return float(smallest)

    def over(self, length: float) -> "PoreCell":
        """The same cell with all lengths over "length" """
        return replace(self, length=self.length/length, width=self.width/length, pores=self.pores/length,
                       thickness=self.thickness and self.thickness/length)

    def turned(self) -> "PoreCell":
        """The same cell with x and y swapped, for the heat flow along y"""
        return replace(self, length=self.width, width=self.length, pores=self.pores[:, [1, 0, 2]],
                       _shared={})

    @cached_property
    def _boxes(self):

        """
        Numbers of boxes along x and y, their sizes [length], and the pores that reach into each box: place seen from the
        center of the box [length] and radius squared [length^2], shape (boxes along x, boxes along y, most pores in a box, 3).
        Free slots have the radius squared -inf
        """

        size = np.array([self.length, self.width])
        count = np.maximum(np.round(size/(0.8*self.spacing)), 1).astype(int) if len(self.pores) else np.array([1, 1])
        box = size/count
        shifts = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1).reshape(-1, 2)*size
        x, y = (self.pores[:, None, :2] + shifts).reshape(-1, 2).T
        radius = np.repeat(self.pores[:, 2], len(shifts))
        lists = []
        for i in range(count[0]):
            for j in range(count[1]):
                dx, dy = x - (i + 0.5)*box[0], y - (j + 0.5)*box[1]
                outside = np.hypot(np.maximum(np.abs(dx) - box[0]/2, 0), np.maximum(np.abs(dy) - box[1]/2, 0))
                near = outside <= radius*(1 + 1e-9)
                lists.append(np.column_stack([dx[near], dy[near], radius[near]**2]))
        table = np.full((len(lists), max(len(one) for one in lists), 3), (0, 0, -np.inf))
        for row, one in zip(table, lists):
            row[:len(one)] = one
        return count, box, table.reshape(*count, -1, 3)

    # The functions below stand for those of the same name in pore_ray_tracing.py. A place has the columns x and y in the
    # box over its size, from -1/2 to 1/2, z [length], and the numbers of the box along x and y

    def birth_places(self, num: int, rng) -> np.ndarray:

        """
        "num" places, uniform over the solid, shape (num, 5)
        """

        count, box, table = self._boxes
        places = np.empty((0, 5))
        while len(places) < num:
            new = np.column_stack([rng.uniform(-0.5, 0.5, (num, 3)), rng.integers(0, count, (num, 2))])
            pores = table[new[:, 3].astype(int), new[:, 4].astype(int)]
            distance = np.sum((new[:, None, :2]*box - pores[..., :2])**2, axis=2)
            places = np.concatenate([places, new[np.all(distance > pores[..., 2], axis=1)]])
        places[:, 2] *= self.thickness or 0
        return places[:num]

    def next_event(self, place, direction):

        """
        As pore_ray_tracing._next_event, with "side" the number of the pore in the box, or -1 for a surface of the
        membrane, where is_hit is True
        """

        _, box, table = self._boxes
        num = np.arange(len(place))
        speed = np.zeros(place.shape)
        speed[:, :2], speed[:, 2] = direction[:, :2]/box, direction[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            flights = np.maximum((0.5 - np.sign(speed[:, :2])*place[:, :2])/np.abs(speed[:, :2]), 0)
        flights[speed[:, :2] == 0] = np.inf
        side = np.argmin(flights, axis=1)
        flight = flights[num, side]
        is_hit = np.zeros(len(flight), dtype=bool)

        if table.shape[2]:
            # As for one pore. A pore can reach out of the box, so only what happens before the side of the box counts
            pores = table[place[:, 3].astype(int), place[:, 4].astype(int)]
            away = place[:, None, :2]*box - pores[..., :2]
            a = (direction[:, 0]**2 + direction[:, 1]**2)[:, None]
            b = np.sum(away*direction[:, None, :2], axis=2)
            root = b**2 - a*(np.sum(away**2, axis=2) - pores[..., 2])
            with np.errstate(divide="ignore", invalid="ignore"):
                reach = np.where((b < 0) & (root > 0), np.maximum((-b - np.sqrt(np.maximum(root, 0)))/a, 0), np.inf)
            nearest = np.argmin(reach, axis=1)
            reach = reach[num, nearest]
            is_hit = reach <= flight
            flight, side = np.where(is_hit, reach, flight), np.where(is_hit, nearest, side)

        if self.thickness:
            with np.errstate(divide="ignore", invalid="ignore"):
                rise = np.maximum((self.thickness/2 - np.sign(speed[:, 2])*place[:, 2])/np.abs(speed[:, 2]), 0)
            first = (rise < flight) & (speed[:, 2] != 0)
            flight, side, is_hit = np.where(first, rise, flight), np.where(first, -1, side), is_hit | first
        return flight, is_hit, side, speed

    def touch(self, place, direction, flight, side):

        """
        Places on the surfaces after the flights of next_event, shape (n, 5), and the normals there that point into the solid
        [unit-less], shape (n, 3)
        """

        _, box, table = self._boxes
        new, normal = place.copy(), np.zeros((len(place), 3))
        new[:, :2] += direction[:, :2]*flight[:, None]/box
        new[:, 2] += direction[:, 2]*flight*bool(self.thickness)
        flat = side < 0
        up = np.sign(direction[flat, 2])
        new[flat, 2], normal[flat, 2] = up*(self.thickness or 0)/2, -up
        pore = np.flatnonzero(~flat)
        if pore.size:
            center = table[new[pore, 3].astype(int), new[pore, 4].astype(int), side[pore]]
            out = new[pore, :2]*box - center[:, :2]
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            normal[pore, :2] = out
            new[pore, :2] = (center[:, :2] + out*np.sqrt(center[:, 2:]))/box
        return new, normal

    def cross(self, place, speed, flight, side) -> np.ndarray:

        """
        Places after flights to the side of the box, seen from the next box, shape (n, 5)
        """

        new, rows = place + speed*flight[:, None]*(1, 1, bool(self.thickness), 0, 0), np.arange(len(place))
        ahead = np.sign(speed[rows, side])
        new[rows, side] = -0.5*ahead
        new[rows, 3 + side] = (new[rows, 3 + side] + ahead) % self._boxes[0][side]
        return new

    def positions(self, place) -> np.ndarray:
        """x and y in the cell [length], shape (n, 2)"""
        return (place[:, :2] + place[:, 3:] + 0.5)*self._boxes[1]

    @cached_property
    def _mesh(self) -> np.ndarray:
        """Number of points of the mesh of field_functions along x and y"""
        if not len(self.pores):
            return np.array([1, 1])
        size = np.array([self.length, self.width])
        step = max(self.spacing/12, np.sqrt(size.prod()/NODES))
        return np.maximum(np.round(size/step), 4).astype(int)

    @property
    def _fourier(self) -> np.ndarray:

        """
        Change of the temperature by the pores in a unit gradient along x over "spacing", for Fourier's law [unit-less]

        Finite volumes on a fine grid of points, in which the pores conduct 1e-6 times as well as the solid. Shape (nx, ny)
        """

        if "fourier" in self._shared:
            return self._shared["fourier"]
        size = np.array([self.length, self.width])
        smallest = self.pores[:, 2].min()
        fine = np.clip(np.sqrt(size.prod()/40000), None, smallest/4)
        count = np.clip(np.round(size/fine), 16, 600).astype(int)
        step = size/count
        x, y = np.meshgrid(*[np.arange(n)*h for n, h in zip(count, step)], indexing="ij")
        solid = np.ones(count)
        for px, py, radius in self.pores:
            dx, dy = x - px, y - py
            dx, dy = dx - self.length*np.round(dx/self.length), dy - self.width*np.round(dy/self.width)
            solid[np.hypot(dx, dy) < radius] = 1e-6
        number = np.arange(count.prod()).reshape(count)
        rows, columns, values, source = [], [], [], np.zeros(count.prod())
        for axis in (0, 1):
            other = np.roll(number, -1, axis)
            between = (2/(1/solid + 1/np.roll(solid, -1, axis))*step[1 - axis]/step[axis]).ravel()
            i, j = number.ravel(), other.ravel()
            rows += [i, j, i, j]
            columns += [i, j, j, i]
            values += [between, between, -between, -between]
            if axis == 0:  # The flux k*(step + g_j - g_i) must have no divergence
                source += np.bincount(i, between*step[0], len(source)) - np.bincount(j, between*step[0], len(source))
        matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns)))).tocsr()
        change = np.zeros(count.prod())
        change[1:] = spsolve(matrix[1:, 1:], source[1:])  # The first point fixes the constant
        self._shared["fourier"] = (change - change.mean()).reshape(count)/self.spacing
        return self._shared["fourier"]

    def field_functions(self, x, y, at_surface=None) -> np.ndarray:

        """
        Functions of the place for temperature_field.py, shape (n, number of functions)

        They are linear between the points of a mesh that repeats with the cell, with at most about NODES points. The last one
        is the solution of Fourier's law, which has the fine details for short mean free paths. The temperature is taken as
        constant through the thickness of a membrane. "at_surface" marks places on surfaces that thermalize phonons, which
        have a temperature of their own.
        """

        if not len(self.pores):  # Exact: the temperature falls evenly along a film
            return np.zeros((len(x), 1))
        size = np.array([self.length, self.width])

        def corners(count):
            place = np.column_stack([x, y])/size*count
            low = np.floor(place)
            part, low = place - low, low.astype(int)
            for i, share_x in ((0, 1 - part[:, 0]), (1, part[:, 0])):
                for j, share_y in ((0, 1 - part[:, 1]), (1, part[:, 1])):
                    yield (low[:, 0] + i) % count[0], (low[:, 1] + j) % count[1], share_x*share_y

        values = np.zeros((len(x), self._mesh.prod() + 1))
        for i, j, share in corners(self._mesh):
            values[np.arange(len(x)), i*self._mesh[1] + j] += share
        for i, j, share in corners(np.array(self._fourier.shape)):
            values[:, -1] += self._fourier[i, j]*share
        if at_surface is None:
            return values
        return np.column_stack([values*~at_surface[:, None], values*at_surface[:, None]])


def random_pores(radii, porosity: float, thickness: float | None = None, gap: float = 0.0, aspect: float = 1.0,
                 surface_specularity: float | None = None, rng=None, attempts: int = 20000) -> PoreCell:

    """
    Pores at random places that do not overlap

    The pores are placed one after the other, the largest first, each at a random place where it fits (random sequential
    addition). For equal pores this works up to a porosity of about 0.5, or less with a gap. A cell with few pores is one
    sample of a random material: average over several, and compare cells of different size.

    :arg
        radii: array_like
            Radius of each pore, equal or from any distribution [length], shape (n,)
        porosity: float
            Volume fraction of the pores [unit-less]. It sets the size of the cell
        thickness, surface_specularity: see PoreCell
        gap: float
            Smallest distance between two pores [length]
        aspect: float
            Length over width of the cell [unit-less]
        rng: None, int or np.random.Generator
            Generator or its seed
        attempts: int
            Places to try for each pore before giving up
    :returns
        cell: PoreCell
    """

    radii = np.sort(np.asarray(radii, dtype=float).ravel())[::-1]
    if not (len(radii) and np.all(np.isfinite(radii)) and radii[-1] > 0):
        raise ValueError("radii must be positive")
    if not (0 < porosity < 1 and gap >= 0 and aspect > 0):
        raise ValueError("porosity must be between 0 and 1, gap not negative and aspect positive")
    rng = np.random.default_rng(rng)
    width = np.sqrt(np.pi*np.sum(radii**2)/(porosity*aspect))
    size = np.array([aspect*width, width])
    if 2*radii[0] + gap >= size.min():
        raise ValueError("the largest pore does not fit into the cell. Use more pores")
    pores = np.empty((0, 3))
    for radius in radii:
        for start in range(0, attempts, 1000):
            new = rng.uniform(0, size, (min(1000, attempts - start), 2))
            away = new[:, None] - pores[:, :2]
            away -= size*np.round(away/size)
            fits = np.flatnonzero(np.all(np.hypot(*np.moveaxis(away, 2, 0)) > pores[:, 2] + radius + gap, axis=1))
            if fits.size:
                pores = np.vstack([pores, (*new[fits[0]], radius)])
                break
        else:
            raise ValueError(f"no place left after {len(pores)} of {len(radii)} pores. Try a lower porosity or gap")
    return PoreCell(size[0], size[1], pores, thickness, surface_specularity)
