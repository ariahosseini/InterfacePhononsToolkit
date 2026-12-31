"""
Wavepackets in a crystal at a finite temperature

A packet in a warm crystal is hidden by the thermal motion, and it decays because phonons collide. It is still well defined, as
the mean change that it causes. Take many snapshots of the crystal in equilibrium, and run each one three times: as it is, with
the packet added to the displacements and velocities, and with the packet subtracted. Most of the thermal motion is the same in
the three runs and cancels:

    odd  = (plus - minus)/2             the wave: displacements and velocities, first order in the size of the packet
    even = (plus + minus)/2 - rest      the energy that the packet brought along, second order in its size

The mean of "odd" over the snapshots is the part of the packet that is still a wave with a fixed phase. Its energy decays with
the lifetimes of the phonons. The mean of "even" of the energy counts all of it, also what collisions have given to other
phonons. The difference of the two is the scattered energy.

Why this is the right question to ask: for a small packet, linear response theory (Kubo) gives the mean of "odd" from the
equilibrium. With the displacements a and the velocities b of the packet at time 0, any quantity A with mean 0 follows

    <A(t)> = <A(t) sum_i (m_i b_i . v_i(0) - a_i . F_i(0))>_eq/(k_B T)

with the forces F. So a warm packet and the Green-Kubo method see the same collisions, and the packet shows them for one phonon
and in space.

The two limits of the method are the size of the packet, which has to be small enough that twice the size changes nothing but
the scale, and chaos: the three runs drift apart, in silicon at 600 K after about 14 ps (Zheng et al., below). Molecular dynamics
is classical, so compare with classical lifetimes.

Sources: packets in thermalized silicon, with the mean over runs: Beardo et al., Phys. Rev. B 110, 195438 (2024),
arXiv:2406.04097. In Si/Ge: Rohskopf et al., arXiv:2108.04795. The difference of twin runs for one normal mode: Zheng et al.,
Phys. Rev. E 102, 053311 (2020); as a method: Ciccotti and Jacucci (1975), see arXiv:2410.00212. The packet itself is Eq. 2 of
P1 (Phys. Rev. B 102, 205405 (2020)), from interfacephonons.transmission, interfacephonons.wavepacket_3d or interfacephonons.dynam.

Units: any, if they are consistent. Times and lifetimes in ps in the example.
"""

import numpy as np


def odd_part(plus: np.ndarray, minus: np.ndarray) -> np.ndarray:

    """
    First-order response, for displacements and velocities. The packet and its mirror image -packet are in the two runs

    :arg
        plus, minus: np.ndarray
            The same quantity in the runs with +packet and -packet, any unit and shape
    :returns
        odd: np.ndarray
            Same unit and shape
    """

    return (np.asarray(plus) - minus)/2


def even_part(plus: np.ndarray, minus: np.ndarray, rest: np.ndarray) -> np.ndarray:

    """
    Second-order response, for energies. The part of first order, which is noise, cancels between +packet and -packet

    :arg
        plus, minus, rest: np.ndarray
            The same quantity in the runs with +packet, with -packet and without a packet, any unit and shape
    :returns
        even: np.ndarray
            Same unit and shape
    """

    return (np.asarray(plus) + minus)/2 - rest


def snapshot_mean(values: np.ndarray):

    """
    Mean over independent snapshots, and its standard error

    :arg
        values: np.ndarray
            One entry for each snapshot along the first axis, at least 2
    :returns
        mean, mean_se: np.ndarray
            Same unit, without the first axis
    """

    values = np.asarray(values)
    if len(values) < 2:
        raise ValueError("a standard error needs at least 2 snapshots")
    return values.mean(axis=0), values.std(axis=0, ddof=1)/np.sqrt(len(values))


def coherent_energy(states: np.ndarray, energy):

    """
    Energy of the mean wave, without the bias from noise

    The energy of a mean over N snapshots holds 1/N of the energy of the noise. Because the energy is quadratic, the energies
    of the single snapshots tell how much that is: (N E(mean) - mean of E)/(N - 1) is right on average for any N. So values
    slightly below 0 are possible.

    :arg
        states: np.ndarray
            Odd part of the motion in each snapshot, shape (num_snapshots, ...), at least 3 snapshots
        energy: callable
            Takes one entry of states and returns its energy, a number or an array. It has to be quadratic, like the energy of
            a harmonic mode
    :returns
        value, value_se: float or np.ndarray
            Energy of the mean wave and its standard error (jackknife), in the unit of "energy". Where noise dominates, the
            error is a little too large: by 30 % for 6 snapshots, 10 % for 16
    """

    states = np.asarray(states)
    number = len(states)
    if number < 3:
        raise ValueError("the energy of the mean wave and its standard error need at least 3 snapshots")
    single = np.array([energy(state) for state in states])

    def unbiased(mean, singles):
        count = len(singles)
        return (count*np.asarray(energy(mean)) - singles.mean(axis=0))/(count - 1)

    total = states.sum(axis=0)
    left_out = np.array([unbiased((total - states[n])/(number - 1), np.delete(single, n, axis=0)) for n in range(number)])
    value_se = np.sqrt((number - 1)/number*np.sum((left_out - left_out.mean(axis=0))**2, axis=0))
    return unbiased(total/number, single), value_se


def fit_lifetime(time: np.ndarray, energy: np.ndarray) -> float:

    """
    Lifetime from the exponential decay of the energy of the wave, exp(-t/lifetime), by a straight line through its logarithm

    :arg
        time: np.ndarray
            Shape (m,), at least 2
        energy: np.ndarray
            Positive, any unit, shape (m,)
    :returns
        lifetime: float
            Unit of time. The amplitude of the wave decays with twice this time
    """

    energy = np.asarray(energy, dtype=float)
    if np.any(energy <= 0):
        raise ValueError("the energy has to be positive. Leave out times at which the wave is lost in the noise")
    return float(-1/np.polyfit(time, np.log(energy), 1)[0])


def surviving_share(share: np.ndarray, time: float, arrival: float, lifetime_in: float, lifetime_out: np.ndarray) -> np.ndarray:

    """
    What the simplest model expects: the packet scatters at the interface or pore as at 0 K, and decays before and after

    :arg
        share: np.ndarray
            Share of the energy that leaves in each outgoing wave at 0 K, from an S matrix or a packet [unit-less], shape (n,)
        time: float
            Since the start, not before the arrival [ps]
        arrival: float
            Time at which the center of the packet meets the scatterer [ps]
        lifetime_in: float
            Of the incoming phonons [ps]
        lifetime_out: np.ndarray
            Of the phonons of each outgoing wave [ps], shape (n,)
    :returns
        share: np.ndarray
            Share of the initial energy that is still in each wave [unit-less], shape (n,)
    """

    if not 0 <= arrival <= time:
        raise ValueError(f"the packet arrives after {arrival} ps, so this does not hold after {time} ps")
    return np.asarray(share)*np.exp(-arrival/lifetime_in - (time - arrival)/np.asarray(lifetime_out))


def classical_lifetime(lifetime: np.ndarray, temperature: float, target: float) -> np.ndarray:

    """
    Lifetimes for classical phonons, as in molecular dynamics, from quantum ones at a very high temperature

    With occupations k_B T/(hbar omega) the rate of three-phonon collisions is proportional to T. A code for quantum phonons,
    such as phono3py, gives the same rate where k_B T is far above all hbar omega. For silicon (16 THz) 30,000 K is enough: the
    next term of the occupation is (hbar omega/k_B T)^2/12 = 5e-5.

    :arg
        lifetime: np.ndarray
            Computed at "temperature", from three-phonon collisions only [ps]
        temperature: float
            The high temperature [K]. The force constants have to be those that hold at "target"
        target: float
            Temperature of the classical crystal [K]
    :returns
        lifetime: np.ndarray
            [ps], same shape
    """

    return np.asarray(lifetime)*temperature/target
