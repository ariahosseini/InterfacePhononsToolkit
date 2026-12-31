"""
Transmission of phonons against their angle of incidence, for all phonons of a crystal beside an interface

incident_waves follows every phonon that arrives with one frequency through the harmonic Green's function of
interfacephonons.interface_conductance, and angle_average sorts them by angle. Phonons that arrive are spread evenly over the in-plane
wave vectors, one for each band, as in the Landauer formula. The number of them at an angle therefore contains the factor
cos(theta) of the heat flux, and averages over angles need no other weight.

elastic_transmission is the limit of long waves: two elastic crystals of any symmetry that are welded together, with
conversion between longitudinal and transverse waves. acoustic_mismatch in interfacephonons.mismatch_models is the scalar form of it.

The interface is normal to z. The angle is that of the group velocity, so of the energy, to the normal. In an anisotropic
crystal the wave vector has another one.

Units: angular frequency in rad/s, wave vectors in 1/angstrom, velocities in angstrom/ps, elastic constants in Pa, density
in kg/m^3, angles in degrees.
"""

from dataclasses import dataclass, fields

import numpy as np

from interfacephonons.interface_conductance import Crystal, Interface

ATOMIC_MASS = 1.66053907e-27  # [kg]


@dataclass
class IncidentWaves:

    """
    Phonons that travel towards an interface with one frequency. All arrays have one entry for each phonon

    :arg
        side: np.ndarray
            0 if it comes from the lower crystal, 1 from the upper one
        band: np.ndarray
            Number of bands of the crystal below it at the same wave vector. 0 and 1 are the transverse acoustic bands and
            2 the longitudinal one, as long as they do not cross
        weight: np.ndarray
            The sum over one side is the number of modes per supercell, averaged over the in-plane wave vectors, and the sum
            of weight * transmission is the transmission in landauer_conductance
        wave_vector: np.ndarray
            [1/angstrom], shape (num, 3)
        velocity: np.ndarray
            Group velocity [angstrom/ps], shape (num, 3)
        longitudinal: np.ndarray
            Share of the motion that is along the wave vector, from 0 (transverse) to 1 (longitudinal)
        transmission: np.ndarray
            Share of the energy that passes the interface
        refracted: np.ndarray
            Share of the energy that passes and keeps the in-plane wave vector, up to a reciprocal lattice vector of one
            of the crystals, as the law of refraction says. The rest is diffracted by the pattern of the misfit
        error: np.ndarray
            How far the energy of all outgoing waves is from that of the incoming one
    """

    side: np.ndarray
    band: np.ndarray
    weight: np.ndarray
    wave_vector: np.ndarray
    velocity: np.ndarray
    longitudinal: np.ndarray
    transmission: np.ndarray
    refracted: np.ndarray
    error: np.ndarray

    @property
    def angle(self) -> np.ndarray:

        """Angle between the group velocity and the normal [degrees], 0 to 90"""

        return np.degrees(np.arctan2(np.hypot(self.velocity[:, 0], self.velocity[:, 1]), np.abs(self.velocity[:, 2])))

    def select(self, mask) -> 'IncidentWaves':

        """The phonons where mask is true"""

        return IncidentWaves(*(getattr(self, field.name)[mask] for field in fields(self)))


def join(parts: list) -> IncidentWaves:

    """Several sets of phonons as one"""

    return IncidentWaves(*(np.concatenate([getattr(part, field.name) for part in parts])
                           for field in fields(IncidentWaves)))


def _in_plane(crystal):
    """Shortest in-plane lattice vectors [angstrom] of a crystal that span its plane, shape (2, 2)"""
    plane = crystal.vectors[crystal.steps == 0][:, :2]
    plane = plane[np.argsort(np.round(np.linalg.norm(plane, axis=1), 6), kind='stable')]
    first = plane[np.linalg.norm(plane, axis=1) > 1e-6][0]
    area = np.abs(plane @ [first[1], -first[0]])
    second = plane[area > 1e-3 * first @ first][0]

    return np.array([first, second])


def wave_vector_range(interface: Interface, omega: np.ndarray, steps: int = 40, points: int = 13) -> np.ndarray:

    """
    Share of the in-plane Brillouin zone, along each axis, outside of which no phonon has the frequency omega

    Long waves fill only a small part of the zone, and a mesh over all of it would miss them.

    :arg
        omega: np.ndarray
            Angular frequencies [rad/s]
        steps, points: int
            Number of sizes that are tried, and of wave vectors along each edge and along z for each of them
    :returns
        share: np.ndarray
            From 1 / steps to 1, same shape as omega
    """

    reciprocal = 2 * np.pi * np.linalg.inv(interface.supercell).T
    along = np.linspace(-0.5, 0.5, points)
    edge = np.concatenate([np.column_stack(pair) for pair in ((along, 0 * along + 0.5), (0 * along + 0.5, along))])
    share = np.arange(1, steps + 1) / steps
    lowest = np.full(steps, np.inf)
    for crystal, folds in zip(interface.crystals, interface.folds):
        up = np.pi / crystal.thickness * np.linspace(0, 2, 2 * points)  # With 0, where long waves are lowest
        plane = (share[:, None, None] * edge @ reciprocal)[:, None] + folds[:, None]
        k = np.empty((*plane.shape[:3], len(up), 3))
        k[..., :2], k[..., 2] = plane[..., None, :], up
        value = np.linalg.eigvalsh(crystal.matrix(k.reshape(-1, 3)))[:, 0].reshape(steps, -1)
        lowest = np.minimum(lowest, np.sqrt(np.clip(value.min(axis=1), 0, None)))
    # One step more than the last size that still has phonons on its edge
    inside = np.asarray(omega)[..., None] >= lowest
    last = np.where(inside.any(axis=-1), steps - 1 - np.argmax(inside[..., ::-1], axis=-1), -1)

    return share[np.minimum(last + 2, steps - 1)]


def _character(crystal, wave_vector, vector, omega):
    """Number of bands below a wave, and the share of its motion along the shortest equivalent wave vector"""
    below = np.linalg.eigvalsh(crystal.matrix(wave_vector))
    band = int(np.sum(below < omega ** 2 * (1 - 1e-4)))
    reciprocal = 2 * np.pi * np.linalg.inv(_primitive(crystal)).T
    around = np.stack(np.meshgrid(*[[0, -1, 1]] * 3, indexing='ij'), -1).reshape(-1, 3)
    images = wave_vector - (np.round(wave_vector @ np.linalg.inv(reciprocal)) + around) @ reciprocal
    unit = images[np.argmin(np.round(np.linalg.norm(images, axis=1), 6))]
    unit = unit / max(np.linalg.norm(unit), 1e-12)

    return band, float(np.sum(np.abs(vector.reshape(-1, 3) @ unit) ** 2))


def _primitive(crystal):
    """Lattice vectors in rows [angstrom]: two in the plane and one that goes up a layer"""
    up = crystal.vectors[crystal.steps == 1]

    return np.vstack([np.pad(_in_plane(crystal), ((0, 0), (0, 1))), up[np.argmin(np.linalg.norm(up, axis=1))]])


def _same_wave(crystals, first, second):
    """If in-plane wave vectors differ by a reciprocal lattice vector of one of the crystals, shape (first, second)"""
    away = second[None, :, :2] - first[:, None, :2]

    return np.any([np.abs(np.exp(1j * away @ _in_plane(crystal).T) - 1).max(axis=-1) < 1e-6
                   for crystal in crystals], axis=0)


def waves_at(interface: Interface, wave_vector: np.ndarray, omega: float, weight: float = 1.0) -> IncidentWaves:

    """
    All phonons that arrive with one in-plane wave vector of the supercell [1/angstrom] and one frequency [rad/s]
    """

    result = interface.scattering(wave_vector, omega)
    number = len(result.side_in)
    character = np.array([_character(interface.crystals[side], k, vector, omega) for side, k, vector in
                          zip(result.side_in, result.wave_vector_in, result.vectors_in)]).reshape(-1, 2)
    for n in range(1, number):  # Bands that touch have the same number below them
        if result.side_in[n] == result.side_in[n - 1] and np.array_equal(*result.wave_vector_in[n - 1:n + 1]):
            character[n, 0] = character[n - 1, 0] + 1
    share = result.probability
    across = result.side_out[:, None] != result.side_in
    same = _same_wave(interface.crystals, result.wave_vector_out, result.wave_vector_in) if number else across

    return IncidentWaves(result.side_in, character[:, 0].astype(int), np.full(number, float(weight)),
                         result.wave_vector_in, result.velocity_in, character[:, 1], (share * across).sum(axis=0),
                         (share * (across & same)).sum(axis=0), np.abs(share.sum(axis=0) - 1))


def incident_waves(interface: Interface, omega: float, mesh: int, share: float = None, rng=None) -> IncidentWaves:

    """
    All phonons that arrive with the frequency omega, on a mesh of in-plane wave vectors

    :arg
        interface: Interface
            See interfacephonons.interface_conductance
        omega: float
            Angular frequency [rad/s]
        mesh: int
            Number of wave vectors along each reciprocal vector of the supercell
        share: float
            Part of the zone that the mesh covers, along each axis. By default that of wave_vector_range
        rng: np.random.Generator or int
            Puts each wave vector at a random place in its cell of the mesh, so that the regular mesh leaves no pattern in a
            map. By default they are in the middle of the cells
    """

    if share is None:
        share = float(wave_vector_range(interface, omega))
    corner = np.stack(np.meshgrid(range(mesh), range(mesh), indexing='ij'), -1).reshape(-1, 2)
    inside = 0.5 if rng is None else np.random.default_rng(rng).random(corner.shape)
    points = share * ((corner + inside) / mesh - 0.5) @ (2 * np.pi * np.linalg.inv(interface.supercell).T)

    return join([waves_at(interface, point, omega, (share / mesh) ** 2) for point in points])


def angle_average(waves: IncidentWaves, edges: np.ndarray, values: np.ndarray = None):

    """
    Average over the phonons in each interval of angles

    :arg
        waves: IncidentWaves
            Phonons of one side, and of one band or of all
        edges: np.ndarray
            Angles between the intervals [degrees], shape (num + 1,)
        values: np.ndarray
            What to average, by default the transmission
    :returns
        average: np.ndarray
            Shape (num,), nan where no phonon arrives
        modes: np.ndarray
            Number of modes per supercell in each interval. sum(average * modes) goes into the Landauer formula
    """

    values = waves.transmission if values is None else values
    modes = np.histogram(waves.angle, edges, weights=waves.weight)[0]
    total = np.histogram(waves.angle, edges, weights=waves.weight * values)[0]

    return np.divide(total, modes, out=np.full(len(modes), np.nan), where=modes > 0), modes


def elastic_constants(crystal: Crystal, masses: np.ndarray, size: float = 5e-3):

    """
    Elastic constants and density of a crystal from its force constants, by the method of long waves

    The sublattices are free to move against each other. A crystal that is strained to fit another one is under a stress
    S_jl in the plane, which acts on waves like the tension of a string. It is found with the constants and added to
    them: C_ijkl + S_jl delta_ik. The crystal has to be relaxed along z, so that no stress acts on the interface.

    :arg
        crystal: Crystal
            Mass weighted force constants
        masses: np.ndarray
            Masses of the sites of a cell [g/mol]
        size: float
            Length of the wave vectors [1/angstrom]
    :returns
        stiffness: np.ndarray
            C_ijkl + S_jl delta_ik [Pa], shape (3, 3, 3, 3). i and k are directions of motion, j and l of the gradient
        density: float
            [kg/m^3]
        stress: np.ndarray
            S_jl [Pa], shape (3, 3)
    """

    volume = abs(np.linalg.det(_primitive(crystal))) * 1e-30
    density = np.sum(masses) * ATOMIC_MASS / volume
    directions = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing='ij'), -1).reshape(-1, 3)[14:]  # One of k and -k
    directions = directions / np.linalg.norm(directions, axis=1)[:, None]
    together = np.kron(np.sqrt(np.asarray(masses) / np.sum(masses))[:, None], np.eye(3))
    # The response to a force on the whole cell holds the motion of the sublattices, C_ijkl n_j n_l / density [m^2/s^2]
    christoffel = np.linalg.inv(together.T @ np.linalg.inv(crystal.matrix(size * directions)) @ together).real
    christoffel = christoffel / size ** 2 * 1e-20

    voigt = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
    pairs = [(a, b) for a in range(6) for b in range(a, 6)]
    basis = np.array([[[[[float(tuple(sorted((voigt[i, j], voigt[k, m]))) == pair) for m in range(3)]
                         for k in range(3)] for j in range(3)] for i in range(3)] for pair in pairs])
    unit = np.eye(3)
    tension = [np.outer(unit[a], unit[b]) for a, b in ((0, 0), (1, 1), (0, 1))]
    tension = np.array([(part + part.T) / 2 for part in tension])
    basis = np.concatenate([basis, np.einsum('pjm,ik->pijkm', tension, unit)])
    design = np.einsum('pijkm,nj,nm->nikp', basis, directions, directions).reshape(-1, len(basis))
    values = np.linalg.lstsq(design, christoffel.ravel(), rcond=None)[0]

    return (density * np.einsum('p,pijkm->ijkm', values, basis), density,
            density * np.einsum('p,pjm->jm', values[len(pairs):], tension))


def _plane_waves(stiffness, density, slowness):
    """The six waves of an elastic crystal with an in-plane slowness [s/m]: slowness along z, displacement and traction"""
    p = np.append(slowness, 0.0)
    plane = np.einsum('ijkm,j,m->ik', stiffness, p, p)
    lateral = np.einsum('ikm,m->ik', stiffness[:, 2], p)
    up = stiffness[:, 2, :, 2]
    # Traction t = (lateral + s_z up) u and motion density u = plane u + s_z lateral.T u + s_z t, both linear in s_z.
    # t is scaled to the size of u
    inverse, unit = np.linalg.inv(up), np.sqrt(density * np.trace(up) / 3)
    matrix = np.block([[-inverse @ lateral, inverse * unit],
                       [(density * np.eye(3) - plane + lateral.T @ inverse @ lateral) / unit, -lateral.T @ inverse]])
    value, vector = np.linalg.eig(matrix)

    return value, vector[:3], vector[3:] * unit


def elastic_transmission(stiffness: list, density: np.ndarray, theta: np.ndarray, phi: float = 0.0, band: int = 2,
                         tolerance: float = 1e-9):

    """
    Transmission of long waves across a flat interface between two elastic crystals

    Displacement and traction are continuous. Each crystal takes up three waves, which travel away or decay.

    :arg
        stiffness: list of np.ndarray
            Of the crystal that the wave comes from and of the other one [Pa], see elastic_constants
        density: np.ndarray
            [kg/m^3], shape (2,)
        theta, phi:
            Angles of the wave vector [degrees]: to the normal, shape (num,), and in the plane from x
        band: int
            0 and 1 transverse, 2 longitudinal, in the order of the speeds
    :returns
        transmission: np.ndarray
            Share of the energy that passes, shape (num,)
        angle: np.ndarray
            Angle of the group velocity to the normal [degrees], shape (num,)
    """

    result = []
    for tilt in np.radians(np.atleast_1d(theta)):
        turn = np.radians(phi)
        n = np.array([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt)])
        squared, vectors = np.linalg.eigh(np.einsum('ijkm,j,m->ik', stiffness[0], n, n) / density[0])
        s, u = n / np.sqrt(squared[band]), vectors[:, band]
        flux = np.einsum('ijkm,i,k,m->j', stiffness[0], u, u, s)  # Along the group velocity
        if flux[2] <= 0:  # The energy travels away from the interface, although the wave vector points to it
            result.append((np.nan, np.nan))
            continue
        push = np.einsum('ikm,m,k->i', stiffness[0][:, 2], s, u)
        columns, passed = [], None
        for side, way in ((0, -1), (1, 1)):
            value, displacement, traction = _plane_waves(stiffness[side], density[side], s[:2])
            power = np.sum(displacement.conj() * traction, axis=0).real
            travels = np.abs(value.imag) < tolerance * np.abs(value).max()
            leaves = np.flatnonzero(np.where(travels, power * way, value.imag * way) > 0)
            columns.append(-way * np.vstack([displacement, traction * 1e-6])[:, leaves])
            passed = displacement[:, leaves], traction[:, leaves]
        # Incoming + reflected - transmitted = 0. The traction is scaled to the size of the displacement
        amplitude = np.linalg.solve(np.hstack(columns), -np.append(u, push * 1e-6).astype(complex))[3:]
        through = np.real((passed[0] @ amplitude).conj() @ (passed[1] @ amplitude))
        result.append((through / flux[2], np.degrees(np.arccos(flux[2] / np.linalg.norm(flux)))))

    return tuple(np.array(part) for part in zip(*result))
