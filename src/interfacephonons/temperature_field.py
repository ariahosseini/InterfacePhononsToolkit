"""
Conductivity with energy that is emitted again, from short paths and a temperature field. For one mean free path or many

endless_paths.py follows phonons through many scattering events inside the crystal. This module needs only the flights from
one event to the next. Let d be the displacement along x in such a flight, from r0 to r1. Where the next flight starts
depends on r1, and so does the mean displacement that is still to come, g(r1). Energy conservation fixes g:

    g(r0) = < d + g(r1) >  for flights that start at r0

g is periodic, and x + g(r) is the shape of the temperature field in a unit gradient. The sum d + g(r1) - g(r0) then has
the mean zero wherever the flight starts, so flights add up without correlations and the conductivity over the volumetric
heat capacity is

    kappa = < (d + g(r1) - g(r0))^2 > / (2 tau_mean)

With g = 0 this is the model in which paths end, as in P2 and P3. If every flight can go backwards just as well (detailed
balance), g is the field that makes kappa smallest. An error in g then only matters in second order, and a few functions of
the place are enough to describe it.

Many modes: a phonon scatters into the mode i with a probability in proportion to C_i/tau_i, whatever mode it had before, as
in Peraud and Hadjiconstantinou, Appl. Phys. Lett. 101, 153114 (2012), arXiv:1206.3316, Eq. 2. All modes therefore share
one field g. The averages above are sums over the modes with the weights C_i/tau_i, and g follows from the sums. This is why
the conductivity of a spectrum is not a sum of gray conductivities.

The place where flights start is taken as evenly distributed if there is detailed balance. Uniform emission and palisades
with a single collision do not have it. There the distribution is computed too, from the condition that it does not change from one flight
to the next, and g from its definition and not from the minimum.

P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.
P3 is Greaney et al., Nanomaterials 14, 795 (2024), doi:10.3390/nano14090795.
"""

import numpy as np

BLOCKS = 20  # Groups of phonons whose scatter gives the standard error


class FlightAverages:

    """
    Collects the averages over flights that "conductivity" needs. They add up over modes

    The averages are stored in one row of numbers for each block of phonons:

        energy  <w_k(r0) u_a u_b>/2, shape (even + 1, odd + 1, odd + 1). u = (d, change of each odd function), and w = (1,
                even functions)
        first   <f_a(r0) u_b> for the odd functions f, shape (odd, odd + 1). Only if even > 0
        drift   <w_k(r0) (change of each even function)>, shape (even + 1, even). Only if even > 0

    "Odd" and "even" are functions of the place that change sign, or do not, when x does. The field g is odd.

    :arg
        num: int
            Number of phonons that will be added
        odd, even: int
            Number of functions. even=0 is for models with detailed balance
        group: int
            Number of phonons, one after the other, that depend on each other. "num" must be a multiple of it
    """

    def __init__(self, num: int, odd: int, even: int = 0, group: int = 1):
        if num < 10*(odd + even):
            raise ValueError(f"{num} phonons are too few for a temperature field with {odd + even} functions")
        self.num, self.shape = num, (odd, even)
        self.blocks = min(BLOCKS, num//group)
        self.block = np.arange(num)//group*self.blocks//(num//group)  # Of each phonon
        size = (even + 1)*(odd + 1)**2 + (odd*(odd + 1) + (even + 1)*even if even else 0)
        self.sums = np.zeros((self.blocks, size))
        self.jump_sums = np.zeros((self.blocks, size))
        self.times_control = np.zeros((self.blocks, size))
        self.control = np.zeros((self.blocks, 2))
        self.done = 0

    def _sum(self, u, start_odd, start_even, change_even, weight):
        """Sum of the products over flights, each with a weight"""
        w = np.column_stack([np.ones(len(u)), start_even])
        parts = [((w[:, k]*weight)[:, None]*u).T @ u/2 for k in range(w.shape[1])]
        if self.shape[1]:
            weight = weight[:, None]
            parts += [(start_odd*weight).T @ u, (w*weight).T @ change_even]
        return np.concatenate([part.ravel() for part in parts])

    def add(self, phonon, displacement, free, start_odd, end_odd, start_even=None, end_even=None,
            jumps=None):

        """
        Flights of len(free) more phonons. Lengths in any unit

        :arg
            phonon: np.ndarray
                Number of the phonon that each flight belongs to, from 0, shape (m,)
            displacement: np.ndarray
                Along x, for each flight [length], shape (m,)
            free: np.ndarray
                Displacement of each phonon without obstacles, whose mean square is known [length], shape (num,)
            start_odd, end_odd, start_even, end_even: np.ndarray
                Functions at the start and the end of each flight [unit-less], shape (m, odd) or (m, even)
            jumps: np.ndarray
                True for flights in which the functions can jump however short the flight is, shape (m,). See "jump_moments"
        """

        if start_even is None:
            start_even = end_even = np.zeros((len(phonon), 0))
        u = np.column_stack([displacement, end_odd - start_odd])
        block = self.block[self.done:self.done + len(free)]
        control = free**2/2
        for b in np.unique(block):
            mine = block[phonon] == b
            data = [values[mine] for values in (u, start_odd, start_even, end_even - start_even)]
            self.sums[b] += self._sum(*data, np.ones(mine.sum()))
            if jumps is not None:
                self.jump_sums[b] += self._sum(*data, jumps[mine].astype(float))
            self.times_control[b] += self._sum(*data, control[phonon[mine]])
            self.control[b] += control[block == b].sum(), (control[block == b]**2).sum()
        self.done += len(free)

    def moments(self, bulk: float) -> np.ndarray:

        """
        The averages over "bulk", the exact mean of free^2/2 [length^2], shape (blocks, size)

        free^2/2 is the control variate for each of them, as in endless_paths._control_variate.
        """

        per_block = np.bincount(self.block)[:, None]
        mean, square = self.control.sum(axis=0)/self.num
        covariance = self.times_control.sum(axis=0)/self.num - mean*self.sums.sum(axis=0)/self.num
        slope = covariance/max(square - mean**2, 1e-300)
        return (self.sums/per_block - slope*(self.control[:, :1]/per_block - bulk))/bulk


    def jump_moments(self, bulk: float) -> np.ndarray:

        """
        Part of "moments" that grows as 1/Kn for small Kn, shape (blocks, size)

        It comes from flights that pass a row, or start or end at a pore with a temperature of its own. They get rare as Kn,
        but their change of the field stays, while the conductivity is measured in Kn^2.
        """

        moments = self.jump_sums/np.bincount(self.block)[:, None]/bulk
        return np.where(field_only(self.shape), moments, 0)


def _unpack(moments, shape):

    """
    energy, first and drift of FlightAverages from one row of moments, or from the rows of many, shape (..., size)
    """

    odd, even = shape
    ends = np.cumsum([(even + 1)*(odd + 1)**2, odd*(odd + 1) if even else 0])
    energy, first, drift = np.split(moments, ends, axis=-1)
    lead = moments.shape[:-1]
    if not even:
        return energy.reshape(*lead, 1, odd + 1, odd + 1), None, None
    return (energy.reshape(*lead, even + 1, odd + 1, odd + 1), first.reshape(*lead, odd, odd + 1),
            drift.reshape(*lead, even + 1, even))


def displacement_only(shape) -> np.ndarray:

    """
    True for the moments <w_k d^2>/2, which do not contain the field, shape (size,)
    """

    odd, even = shape
    mask = np.zeros((even + 1)*(odd + 1)**2 + (odd*(odd + 1) + (even + 1)*even if even else 0), dtype=bool)
    mask[np.arange(even + 1)*(odd + 1)**2] = True
    return mask


def field_only(shape) -> np.ndarray:

    """
    True for the moments that contain the change of an odd function and no displacement, shape (size,)
    """

    odd, even = shape
    energy = np.ones((even + 1, odd + 1, odd + 1), dtype=bool)
    energy[:, 0] = energy[:, :, 0] = False
    first = np.ones((odd, odd + 1), dtype=bool)
    first[:, 0] = False
    rest = [first.ravel(), np.zeros((even + 1)*even, dtype=bool)] if even else []
    return np.concatenate([energy.ravel(), *rest])


def solve(moments, shape):

    """
    Conductivity and the field behind it from the averages of FlightAverages, or from a sum of them over modes

    :returns
        kappa: float
            In the unit of the moments
        field: np.ndarray
            1, and the coefficients of the odd functions in g, shape (odd + 1,)
        density: np.ndarray
            1, and the coefficients of the even functions in the distribution of the places where flights start, shape
            (even + 1,)
    """

    energy, first, drift = _unpack(moments, shape)
    if first is None:
        # The smallest value of the quadratic form. Functions that are zero wherever phonons go drop out of lstsq
        system, density = energy[0, 1:], np.ones(1)
        try:
            change = np.linalg.lstsq(system[:, 1:], -system[:, 0], rcond=1e-10)[0]
        except np.linalg.LinAlgError:  # Happens with many such functions. The matrix is symmetric, which is safer to invert
            change = -np.linalg.pinv(system[:, 1:], rcond=1e-10, hermitian=True) @ system[:, 0]
    else:
        system = first
        density = np.append(1, np.linalg.lstsq(drift[1:].T, -drift[0], rcond=1e-10)[0])
        change = np.linalg.lstsq(system[:, 1:], -system[:, 0], rcond=1e-10)[0]
    field = np.append(1, change)
    return float(density @ (energy @ field @ field)), field, density


def conductivity(moments, shape):

    """
    Conductivity and its standard error in the unit of "moments", which has one row for each block of phonons

    The field is fitted to the same phonons, which makes kappa slightly too small, by about the number of functions over
    the number of phonons. Leaving out one block after the other (jackknife) removes that and gives the error.
    """

    count, total = len(moments), moments.sum(axis=0)
    if count < 2:
        raise ValueError("a standard error needs at least 2 phonons")
    kappa = solve(total/count, shape)[0]
    without = np.array([solve((total - one)/(count - 1), shape)[0] for one in moments])
    mean = without.mean()
    return count*kappa - (count - 1)*mean, float(np.sqrt((count - 1)/count*np.sum((without - mean)**2)))


def carried(moments, shape, field, density):

    """
    Part of the conductivity that some modes carry, given the field that all modes share. Without the part that comes from
    the field, and that part, both in the unit of "moments", shape (...) for moments of shape (..., size)
    """

    energy, *_ = _unpack(moments, shape)
    row = np.einsum("k,...kb->...b", density, energy[..., 0, :])
    return row[..., 0], row[..., 1:] @ field[1:]
