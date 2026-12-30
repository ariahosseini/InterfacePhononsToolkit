"""
A Monte Carlo ray tracing model that simulate the auto-correlation heat current process
 in materials with nanoscale porosity

Units: every function works in any consistent set of units. With time in ps and length in nm, group velocities
are in nm/ps (= km/s), auto-correlations of the flux are in velocity^2 * time and their integrals in
velocity^2 * time^2. Angles are in radians.

This is the model of P2, stepped along a time grid, one phonon at a time: the path ends where the phonon scatters inside the
crystal. phonon_ensemble.py is faster, has no time-step error, and conserves the energy at that point.

References: P2 is Hosseini et al., Materials Today Physics 27, 100719 (2022), arXiv:2110.11566v2.

Random numbers: every sampling function takes "rng", which is one of
    None                 : NumPy's global random state, the one that np.random.seed controls
    int                  : the seed of a new np.random.Generator
    np.random.Generator  : used as is (np.random.RandomState also works)
"""

import numpy as np
from scipy import integrate

from .autocorrelation_func import acf, acf_fft

EMISSION_LAWS = ("uniform", "cosine")  # How a diffuse surface re-emits, see random_half_space_direction

# The ray tracing model of P2 and P3 (Greaney et al., Nanomaterials 14, 795 (2024)). Pass it to simulate_ensemble,
# simulate_pores, suppression_table or pore_suppression_table as **PUBLISHED
PUBLISHED = {"emission": "uniform", "re_emission": False}


def time_index(time: float, max_time: float, time_steps: int) -> int:

    """
    Index of the time-grid point closest to "time". "time" and "max_time" are in the same unit of time.
    """

    return int(round((time_steps-1)*time/max_time))


def _random_generator(rng):

    """
    Turn the "rng" argument (None, seed or generator, see the module docstring) into an object that draws numbers.
    """

    if rng is None:
        return np.random
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(rng)
    return rng


def random_direction(rng=None):

    """
    Pick a random direction for phonon propagation, uniform over the sphere. Returns theta and phi [rad]
    """

    rng = _random_generator(rng)
    theta = np.arccos(1 - (2*rng.uniform(0, 1)))  # theta is the angle with x in Cartesian coordinates
    phi = rng.uniform(-np.pi, np.pi)              # phi is the angle with z in Cartesian coordinates

    return theta, phi


def random_half_space_direction(normal, emission: str = "cosine", rng=None) -> np.ndarray:

    """
    Direction in which a diffuse surface re-emits a phonon: a random unit vector n with n.normal >= 0

    P2 section 3.2.2 and SI D say "a new random direction is then selected for the phonon in the half-space defined by
    this normal vector" and do not name the distribution over the half-space. The published curves match "uniform".

    :arg
        normal: array_like
            Unit normal of the surface, pointing to the side the phonon leaves to [unit-less], shape (3,)
        emission: str
            "uniform" : uniform over the solid angle, the density of cos(angle to the normal) is 1. The mean of
                        cos(angle) is 1/2. It does not keep an isotropic phonon gas isotropic.
            "cosine"  : Lambert's law, the density of cos(angle to the normal) is 2 cos(angle). The mean of
                        cos(angle) is 2/3. It balances the flux of an isotropic gas on the surface (detailed balance),
                        as equilibrium requires. This is the default
        rng: None, int or np.random.Generator
            Source of random numbers, see the module docstring
    :returns
        direction: np.ndarray
            Unit vector [unit-less], shape (3,)
    """

    check_emission(emission)
    rng = _random_generator(rng)
    normal = np.asarray(normal, dtype=float)

    # Uniform over the sphere
    theta, phi = random_direction(rng)
    direction = np.array([np.cos(theta), np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi)])

    if emission == "cosine":
        # A point uniform on the unit sphere that touches the surface, seen from the point of contact, is cosine-weighted
        direction = direction + normal
        return direction/np.linalg.norm(direction)

    projection = np.dot(direction, normal)
    if projection < 0:  # Mirror the wrong half of the sphere
        direction = direction - 2*projection*normal
    return direction


def check_emission(emission: str) -> None:

    """
    Raise ValueError unless "emission" is one of EMISSION_LAWS
    """

    if emission not in EMISSION_LAWS:
        raise ValueError(f"emission must be one of {EMISSION_LAWS}, not {emission!r}")


def get_random_phonon_spec_wall(tau_max: float, time_intervals: int,
                                v_g: float, tau_mean: float, L: float, P_reflection: float, rng=None):

    """
    Compute auto-correlation for phonons between walls with spectral scattering

    :arg
        tau_max: float
            Maximum correlation time to compute the ACF out to [time]
        time_intervals: int
            Number of points of the time grid
        v_g: float
            Phonon group velocity (magnitude) [length/time]
        tau_mean: float
            Phonon's average lifetime [time]
        L: float
            Spacing between walls [length]
        P_reflection: float
            The probability of reflection [unit-less]
        rng: None, int or np.random.Generator
            Source of random numbers, see the module docstring
    :returns
        acf_func: np.ndarray
            Auto-correlation [velocity^2 * time], shape (3, time_intervals)
        Int: np.ndarray
            Intensity, running time integral of the auto-correlation [velocity^2 * time^2]
    """

    rng = _random_generator(rng)
    J = np.zeros([3, time_intervals])  # Initiate heat flux vector
    time = np.linspace(0, tau_max, time_intervals)  # Time
    theta, phi = random_direction(rng)  # Get random direction

    # Phonon group velocity vector
    nv = np.array([np.cos(theta), np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi)])
    v = v_g * nv

    direction = float(np.sign(v[0]))  # Find the direction along x
    x = rng.uniform(0, L)  # Get random starting position
    tau_hit = (L * 0.5 * (1 + direction) - x) / v[0]  # Time of flight to the wall
    hit_index = time_index(tau_hit, tau_max, time_intervals)  # Time index of the phonon flight to the wall
    delta_tau = L/np.abs(v[0])  # Time of flight between walls

    # Generate random lifetime
    r_tau = rng.random()  # Random number between 0 and 1
    tau_o = -tau_mean * np.log(1 - r_tau)  # Phonon annihilation time

    # Find annihilation time index
    die_index = min(time_index(tau_o, tau_max, time_intervals), time_intervals)

    now_index = 0
    hit_count = 0  # counters

    while hit_index < die_index:

        row = np.ones(hit_index-now_index)
        J[:, now_index:hit_index] = np.array([v[i]*row for i in range(3)])
        hit_count += 1

        dice = rng.random()
        if dice < P_reflection:
            direction *= -1.0
            v[0] *= -1.0

        tau_hit += delta_tau
        now_index = hit_index

        hit_index = time_index(tau_hit, tau_max, time_intervals)

    row = np.ones(die_index-now_index)
    J[:, now_index:die_index] = np.array([v[i]*row for i in range(3)])  # Heat flux
    acf_func = acf(time, J)  # Auto-correlation
    Int = np.array([integrate.cumulative_trapezoid(acf_func[i], time, initial = 0) for i in range(3)])  # Intensity
    return acf_func, Int


def get_random_phonon_spec_wall_fft(tau_max: float, time_intervals: int,
                                    v_g: float, tau_mean: float, L: float, P_reflection: float, rng=None):

    """
    Compute auto-correlation for phonons between walls with spectral scattering using discrete fourier method

    :arg
        tau_max: float
            Maximum correlation time to compute the ACF out to [time]
        time_intervals: int
            Number of points of the time grid
        v_g: float
            Phonon group velocity (magnitude) [length/time]
        tau_mean: float
            Phonon's average lifetime [time]
        L: float
            Spacing between walls [length]
        P_reflection: float
            The probability of reflection [unit-less]
        rng: None, int or np.random.Generator
            Source of random numbers, see the module docstring
    :returns
        acf_fft: np.ndarray
            Auto-correlation [velocity^2 * time], shape (3, time_intervals)
        Int_fft: np.ndarray
            Intensity, running time integral of the auto-correlation [velocity^2 * time^2]
    """

    rng = _random_generator(rng)
    J = np.zeros([3, time_intervals])  # Initiate heat flux vector
    time = np.linspace(0, tau_max, time_intervals)  # Time
    theta, phi = random_direction(rng)  # Get random direction

    # Phonon group velocity vector
    nv = np.array([np.cos(theta), np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi)])
    v = v_g * nv
    direction = float(np.sign(v[0]))  # Find the direction along x

    # Get random starting position and time of flight to the wall
    x = rng.uniform(0, L)  # Get random starting position

    tau_hit = (L * 0.5 *(1 + direction) - x) / v[0]
    hit_index = time_index(tau_hit, tau_max, time_intervals)  # Time index of the phonon flight to the wall

    delta_tau = L/np.abs(v[0])  # Time of flight between walls

    r_tau = rng.random()  # Random number between 0 and 1
    tau_o = -tau_mean * np.log(1 - r_tau)  # Phonon annihilation time
    # Find annihilation time index
    die_index = min(time_index(tau_o, tau_max, time_intervals), time_intervals)

    now_index = 0
    hit_count = 0

    while hit_index < die_index:

        row = np.ones(hit_index-now_index)
        J[:, now_index:hit_index] = np.array([v[i]*row for i in range(3)])
        hit_count += 1

        dice = rng.random()
        if dice < P_reflection:

            direction *= -1.0
            v[0] *= -1.0

        tau_hit += delta_tau
        now_index = hit_index

        hit_index = time_index(tau_hit, tau_max, time_intervals)

    row = np.ones(die_index-now_index)
    J[:, now_index:die_index] = np.array([v[i]*row for i in range(3)])  # Heat flux
    acf_fft_func = acf_fft(time, J)  # Auto-correlation
    time_ind = 1 + (time_intervals - 1) // 2
    # Intensity
    Int_fft = np.array([integrate.cumulative_trapezoid(acf_fft_func[i, :time_ind], time[:time_ind], initial = 0) for i in range(3)])
    return acf_fft_func, Int_fft


def get_random_phonon_diff_wall(tau_max: float, time_intervals: int,
                                    v_g: float, tau_mean: float, L: float, P_reflection: float, rng=None,
                                    emission: str = "cosine"):

    """
    compute auto-correlation for phonons between walls with diffusive scatting (P2 section 3.2.2)

    :arg
        tau_max: float
            Maximum correlation time to compute the ACF out to [time]
        time_intervals: int
            Number of points of the time grid
        v_g: float
            Phonon group velocity (magnitude) [length/time]
        tau_mean: float
            Phonon's average lifetime [time]
        L: float
            Spacing between walls [length]
        P_reflection: float
            The probability of reflection [unit-less]
        rng: None, int or np.random.Generator
            Source of random numbers, see the module docstring
        emission: str
            Law for the direction after a diffuse reflection, "uniform" or "cosine", see random_half_space_direction
    :returns
        acf_func: np.ndarray
            Auto-correlation [velocity^2 * time], shape (3, time_intervals)
        Int: np.ndarray
            Intensity, running time integral of the auto-correlation [velocity^2 * time^2]
    """

    check_emission(emission)
    rng = _random_generator(rng)
    J = np.zeros([3, time_intervals])  # Initiate heat flux vector
    time = np.linspace(0, tau_max, time_intervals)  # Time

    # Get random direction
    theta, phi = random_direction(rng)

    # Phonon group velocity vector
    nv = np.array([np.cos(theta), np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi)])
    v = v_g * nv
    direction = float(np.sign(v[0]))  # Find the direction along x

    x = rng.uniform(0, L)  # Get random starting position and time of flight to the wall
    tau_hit = (L * 0.5 *(1 + direction) - x) / v[0]  # Time of flight to the wall
    delta_tau = L/np.abs(v[0])  # Time of flight between walls

    r_tau = rng.random()  # Random number between 0 and 1
    tau_o = -tau_mean * np.log(1 - r_tau)  # Phonon annihilation time

    tau_o_ind = int(round((time_intervals-1)*tau_o/tau_max))
    max_tau_ind = min(tau_o_ind, time_intervals)
    for i in range(max_tau_ind):
        if time[i] >= tau_hit:
            dice = rng.random()
            if dice < P_reflection:
                direction *= -1.0
                v = v_g * random_half_space_direction([direction, 0, 0], emission, rng)
                delta_tau = L/np.abs(v[0])  # Time of flight between walls
            tau_hit += delta_tau
        J[:, i] = v  # Heat flux

    acf_func = acf(time, J)  # Auto-correlation
    # Intensity
    Int = np.array([integrate.cumulative_trapezoid(acf_func[i], time, initial = 0) for i in range(3)])
    return acf_func, Int


def random_beta_angle(beta_min: float, beta_max: float, rng=None):

    """
    Draw the angle of incidence on a cylinder [rad] between "beta_min" and "beta_max" [rad], cosine-weighted
    """

    rng = _random_generator(rng)
    return np.arcsin(rng.random() * (np.sin(beta_max) - np.sin(beta_min))+np.sin(beta_min))


def PT(theta_prime: float, alpha: float):

    """
    Probability of transmission [unit-less] through a row of cylinders for the in-plane angle "theta_prime" [rad] and
    the line-of-sight blocked fraction "alpha" [unit-less]. Negative when the cylinders shadow each other.
    """

    return (np.abs(np.cos(theta_prime)) - alpha)/np.abs(np.cos(theta_prime))


def get_random_phonon_spec_cyli(tau_max: float, time_intervals: int,
                                    v_g: float, tau_mean: float, L: float, alpha: float, rng=None):

    """
    A method to compute auto-correlation for phonons between cylindrical pores with spectral scattering

    :arg
        tau_max: float
            Maximum correlation time to compute the ACF out to [time]
        time_intervals: int
            Number of points of the time grid
        v_g: float
            Phonon group velocity (magnitude) [length/time]
        tau_mean: float
            Phonon's average lifetime [time]
        L: float
            Spacing between walls [length]
        alpha: float
            The probability of reflection [unit-less]
        rng: None, int or np.random.Generator
            Source of random numbers, see the module docstring
    :returns
        acf_func: np.ndarray
            Auto-correlation [velocity^2 * time], shape (3, time_intervals)
        Int: np.ndarray
            Intensity, running time integral of the auto-correlation [velocity^2 * time^2]
    """

    rng = _random_generator(rng)
    J = np.zeros([3, time_intervals])  # Initiate heat flux vector
    time = np.linspace(0, tau_max, time_intervals)  # Time

    theta, phi = random_direction(rng)  # Get random direction

    # Phonon group velocity vector
    nv = np.array([np.cos(theta), np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi)])
    v = v_g * nv

    direction = float(np.sign(v[0]))  # Find the direction along x
    vxz = np.sqrt((v[0])**2 + (v[2])**2)  # Phonon group velocity vector
    theta_prime = np.arctan2(v[2], v[0])  # Phonon group velocity vector angel

    # Get random starting position and time of flight to the wall
    x = rng.uniform(0, L)  # Get random starting position
    tau_hit = (L * 0.5 *(1 + direction) - x) / v[0]  # Time of flight to the wall

    # Get random lifetime
    r_tau = rng.random()  # Random number between 0 and 1
    tau_o = -tau_mean * np.log(1 - r_tau)  # Phonon annihilation time

    reflection = 0
    transmitted = 0
    tau_o_ind = int(round((time_intervals-1)*tau_o/tau_max))
    max_tau_ind = min(tau_o_ind, time_intervals)

    for i in range(max_tau_ind):

        if time[i] >= tau_hit:

            T = PT(theta_prime, alpha)
            beta_min = -np.pi/2
            beta_max = np.pi/2
            if T < 0:           # We have shadowing and so need to adjust the limits on the
                # possible incidence angles Beta
                if np.sin(theta_prime) * np.cos(theta_prime) >= 0:
                    beta_min = np.arcsin(1 - (2 * np.abs(np.cos(theta_prime)))/alpha)
                else:
                    beta_max = -np.arcsin(1 - (2 * np.abs(np.cos(theta_prime)))/alpha)
                beta = random_beta_angle(beta_min, beta_max, rng)
                reflection += 1
            else:
                if rng.random() < T: # Transmitted
                    beta = np.pi/2
                    transmitted += 1
                else:  # Scattered
                    beta = random_beta_angle(beta_min, beta_max, rng)
                    reflection += 1
            theta_prime += np.pi - (2*beta)  # New direction of travel in the x-z plane
            v[0] = vxz * np.cos(theta_prime)
            v[2] = vxz * np.sin(theta_prime)
            tau_hit += L/np.abs(v[0])
        J[:, i] = v  # Heat flux

    acf_func = acf(time, J)  # Auto-correlation
    Int = np.array([integrate.cumulative_trapezoid(acf_func[i], time, initial = 0) for i in range(3)])   # Intensity

    return acf_func, Int


def get_random_phonon_diff_cyli(tau_max: float, time_intervals: int,
                                    v_g: float, tau_mean: float, L: float, alpha: float, rng=None,
                                    emission: str = "cosine"):

    """
    compute auto-correlation for phonons between cylindrical pores with diffusive scattering

    P2 section 3.2.2 and SI D. The point where the phonon strikes a cylinder is drawn as in the specular model (Eqs. 36
    to 38). It fixes the surface normal, at the angle chi + pi - beta in the x-z plane, and the phonon leaves in a new
    random direction in the half-space of that normal. The new direction is three-dimensional: the velocity along the
    pores (y) changes too, unlike in the specular model.

    :arg
        tau_max: float
            Maximum correlation time to compute the ACF out to [time]
        time_intervals: int
            Number of points of the time grid
        v_g: float
            Phonon group velocity (magnitude) [length/time]
        tau_mean: float
            Phonon's average lifetime [time]
        L: float
            Spacing between walls [length]
        alpha: float
            The probability of reflection [unit-less]
        rng: None, int or np.random.Generator
            Source of random numbers, see the module docstring
        emission: str
            Law for the direction after a diffuse reflection, "uniform" or "cosine", see random_half_space_direction
    :returns
        acf_func: np.ndarray
            Auto-correlation [velocity^2 * time], shape (3, time_intervals)
        Int: np.ndarray
            Intensity, running time integral of the auto-correlation [velocity^2 * time^2]
    """

    check_emission(emission)
    rng = _random_generator(rng)
    J = np.zeros([3, time_intervals])  # Initiate heat flux vector
    time = np.linspace(0, tau_max, time_intervals)  # Time

    theta, phi = random_direction(rng)  # Get random direction

    # Phonon group velocity vector
    nv = np.array([np.cos(theta), np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi)])
    v = v_g * nv
    direction = float(np.sign(v[0]))  # Find the direction along x
    theta_prime = np.arctan2(v[2], v[0])  # Phonon group velocity vector angel

    # Get random starting position and time of flight to the wall
    x = rng.uniform(0, L)  # Get random starting position
    tau_hit = (L * 0.5 *(1 + direction) - x) / v[0]  # Time of flight to the wall

    # Get random lifetime
    r_tau = rng.random()  # Random number between 0 and 1
    tau_o = -tau_mean * np.log(1 - r_tau) # Phonon annihilation time

    reflection = 0
    transmitted = 0

    # Find annihilation time index
    tau_o_ind = int(round((time_intervals-1)*tau_o/tau_max))
    max_tau_ind = min(tau_o_ind, time_intervals)

    for i in range(max_tau_ind):

        if time[i] >= tau_hit:

            T = PT(theta_prime, alpha)
            beta_min = -np.pi/2
            beta_max = np.pi/2
            if T < 0:       # We have shadowing and so need to adjust the limits on the
                            # possible incidence angles Beta
                if np.sin(theta_prime) * np.cos(theta_prime) >= 0:
                    beta_min = np.arcsin(1 - (2 * np.abs(np.cos(theta_prime)))/alpha)
                else:
                    beta_max = -np.arcsin(1 - (2 * np.abs(np.cos(theta_prime)))/alpha)
                beta = random_beta_angle(beta_min, beta_max, rng)
                reflection += 1
            else:
                if rng.random() < T:  # Transmitted
                    beta = None
                    transmitted += 1
                else:  # Scattered
                    beta = random_beta_angle(beta_min, beta_max, rng)
                    reflection += 1
            if beta is not None:
                normal_angle = theta_prime + np.pi - beta  # Surface normal in the x-z plane, P2 SI D
                normal = [np.cos(normal_angle), 0, np.sin(normal_angle)]
                v = v_g * random_half_space_direction(normal, emission, rng)
                theta_prime = np.arctan2(v[2], v[0])
            tau_hit += L/np.abs(v[0])
        J[:,i] = v  # Heat flux

    acf_func = acf(time, J)  # Auto-correlation
    # Intensity
    Int = np.array([integrate.cumulative_trapezoid(acf_func[i], time, initial = 0) for i in range(3)])

    return acf_func, Int


def average_phonons(num_blocks: int, samples_per_block: int, tau_max: float,
                    time_intervals: int, v_g: float, tau_mean: float, L: float, alpha: float, mode: str, rng=None,
                    emission: str = "cosine"):

    """
    Average over num_blocks of samples_per_block

    :arg
        num_blocks: int
            Number of blocks to average
        samples_per_block: int
            Number of samples in each block
        tau_max: float
            Maximum correlation time to compute the ACF out to [time]
        time_intervals: int
            Number of points of the time grid
        v_g: float
            Phonon group velocity (magnitude) [length/time]
        tau_mean: float
            Phonon's average lifetime [time]
        L: float
            Spacing between walls [length]
        alpha: float
            The probability of reflection [unit-less]
        mode: str
            Scattering type — SpecWall or SpecWall_fft, DiffWall, SpecCyli, DiffCyli
        rng: None, int or np.random.Generator
            Source of random numbers, see the module docstring
        emission: str
            Law for the direction after a diffuse reflection, "uniform" or "cosine", see random_half_space_direction.
            Ignored by the specular modes
    :returns
        ACFm: np.ndarray
            Mean of auto-correlation
        ACFe: np.ndarray
            Standard error of auto-correlation
        km: np.ndarray
            Mean of thermal conductivity
        ke : np.ndarray
            Standard error of thermal conductivity
    """

    rng = _random_generator(rng)
    ACF = np.zeros([3, num_blocks, time_intervals])
    kappa = np.zeros([3, num_blocks, time_intervals])

    for i in range(num_blocks):

        for j in range(samples_per_block):

            if mode == "SpecWall":
                acf_func, Int = get_random_phonon_spec_wall(tau_max, time_intervals, v_g, tau_mean, L, alpha, rng)
            if mode == "SpecWall_fft":
                acf_func, Int = get_random_phonon_spec_wall(tau_max, time_intervals, v_g, tau_mean, L, alpha, rng)
            if mode == "DiffWall":
                acf_func, Int = get_random_phonon_diff_wall(tau_max, time_intervals, v_g, tau_mean, L, alpha, rng,
                                                           emission)
            if mode == "SpecCyli":
                acf_func, Int = get_random_phonon_spec_cyli(tau_max, time_intervals, v_g, tau_mean, L, alpha, rng)
            if mode == "DiffCyli":
                acf_func, Int = get_random_phonon_diff_cyli(tau_max, time_intervals, v_g, tau_mean, L, alpha, rng,
                                                           emission)

            ACF[:, i] += acf_func
            kappa[:, i] += Int

    ACF /= tau_mean*float(samples_per_block)
    kappa /= tau_mean*float(samples_per_block)

    ACFm = ACF.mean(axis=1)  # Mean of auto-correlation
    ACFe = ACF.std(axis=1)/np.sqrt(float(num_blocks-1))  # Standard error of auto-correlation
    km = kappa.mean(axis=1)  # Mean of thermal conductivity
    ke = kappa.std(axis=1)/np.sqrt(float(num_blocks-1))  # Standard error of thermal conductivity

    return ACFm, ACFe, km, ke
