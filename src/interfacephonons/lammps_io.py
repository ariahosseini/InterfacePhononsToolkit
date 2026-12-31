"""
Read LAMMPS dump files and write the data file that starts a wavepacket simulation

Units are the LAMMPS "metal" units: lengths in angstrom, time in ps, velocities in angstrom/ps, masses in g/mol,
energies in eV and temperatures in K.
"""

import numpy as np

BOLTZMANN = 8.617333262e-5  # [eV/K]
MASS_VELOCITY2_TO_EV = 1.0364269656e-4  # (g/mol) (angstrom/ps)^2 -> eV


def read_dump(path):

    """
    Iterate over the frames of a LAMMPS text dump ("dump ... custom")

    :arg
        path: str
            Dump file
    :returns
        frame: dict, one for each frame
            frame['step'] — Time step
            frame['bounds'] — The three rows of "BOX BOUNDS" [angstrom], with the tilt factors for a triclinic box
            frame['columns'] — Names of the columns
            frame['atoms'] — One row for each atom, sorted by id if there is an id column
    """

    with open(path) as file:
        while line := file.readline():
            if not line.startswith('ITEM: TIMESTEP'):
                raise ValueError(f"{path}: expected 'ITEM: TIMESTEP', found {line.strip()!r}")
            step = int(file.readline())
            file.readline()
            num_atoms = int(file.readline())
            file.readline()
            bounds = np.array([file.readline().split() for _ in range(3)], dtype=float)
            columns = file.readline().split()[2:]
            atoms = np.array([file.readline().split() for _ in range(num_atoms)], dtype=float)
            if 'id' in columns:
                atoms = atoms[np.argsort(atoms[:, columns.index('id')])]
            yield dict(step=step, bounds=bounds, columns=columns, atoms=atoms)


def hessian_from_force_dump(path):

    """
    Mass weighted hessian from the dump of in.hessian

    The first frame is the undisplaced crystal. After it come two frames for each coordinate, in the order of the atom
    ids and x, y, z: forces with the atom displaced by +delta, then by -delta. in.hessian has already divided them by
    delta and the masses and converted them to 1/s^2, so half the difference is dF/dx over mass.

    :arg
        path: str
            Dump file with the columns id, Kx, Ky, Kz [1/s^2]
    :returns
        hessian: np.ndarray
            Mass weighted hessian [1/s^2], shape (3 * num_atoms, 3 * num_atoms). Its eigenvalues are -omega^2
    """

    frames = read_dump(path)
    num_rows = 3 * len(next(frames)['atoms'])
    forces = np.array([frame['atoms'][:, 1:4].ravel() for frame in frames])
    if len(forces) != 2 * num_rows:
        raise ValueError(f"{path}: {num_rows} coordinates need {2 * num_rows} displaced frames, found {len(forces)}")

    return (forces[::2] - forces[1::2]) / 2


def box_from_bounds(bounds):

    """
    Box of a LAMMPS data file from the "BOX BOUNDS" of a dump, which hold the bounding box of the tilted cell

    :arg
        bounds: np.ndarray
            The three rows of "BOX BOUNDS" [angstrom], shape (3, 2) or (3, 3)
    :returns
        limits: np.ndarray
            xlo xhi, ylo yhi, zlo zhi [angstrom], shape (3, 2)
        tilt: np.ndarray
            xy, xz, yz [angstrom]
    """

    bounds = np.asarray(bounds, dtype=float)
    tilt = bounds[:, 2] if bounds.shape[1] == 3 else np.zeros(3)
    xy, xz, yz = tilt
    limits = bounds[:, :2].copy()
    limits[0] -= min(0, xy, xz, xy + xz), max(0, xy, xz, xy + xz)
    limits[1] -= min(0, yz), max(0, yz)

    return limits, tilt


def write_data(path, limits, tilt, atom_types, positions, velocities, masses):

    """
    Write a LAMMPS data file (atom style "atomic", units "metal") with positions and velocities

    :arg
        path: str
            File to write
        limits: np.ndarray
            xlo xhi, ylo yhi, zlo zhi [angstrom], shape (3, 2)
        tilt: np.ndarray
            xy, xz, yz [angstrom]
        atom_types: np.ndarray
            Type of each atom, in the order of the ids 1, 2, ...
        positions: np.ndarray
            Positions [angstrom], shape (num_atoms, 3)
        velocities: np.ndarray
            Velocities [angstrom/ps], shape (num_atoms, 3)
        masses: list
            Mass of each atom type [g/mol]
    """

    if not len(atom_types) == len(positions) == len(velocities):
        raise ValueError(f"{len(atom_types)} types, {len(positions)} positions and {len(velocities)} velocities")

    with open(path, 'w') as file:
        file.write(f"Phonon wavepacket, positions [angstrom] and velocities [angstrom/ps]\n\n"
                   f"{len(positions)} atoms\n{len(masses)} atom types\n\n")
        for (low, high), axis in zip(limits, 'xyz'):
            file.write(f"{low:.12g} {high:.12g} {axis}lo {axis}hi\n")
        file.write("{:.12g} {:.12g} {:.12g} xy xz yz\n\nMasses\n\n".format(*tilt))
        for i, mass in enumerate(masses, 1):
            file.write(f"{i} {mass}\n")
        file.write("\nAtoms  # atomic\n\n")
        for i, (kind, xyz) in enumerate(zip(atom_types, positions), 1):
            file.write("{} {} {:.10f} {:.10f} {:.10f}\n".format(i, int(kind), *xyz))
        file.write("\nVelocities\n\n")
        for i, xyz in enumerate(velocities, 1):
            file.write("{} {:.10e} {:.10e} {:.10e}\n".format(i, *xyz))


def kinetic_temperature(velocities, atom_masses):

    """
    Temperature 2 KE / (3 N kB) of a set of velocities, center of mass motion included

    A travelling wavepacket holds as much potential as kinetic energy, so this is also the temperature that the
    crystal reaches once the packet has thermalized (the "~5 K" of Phys. Rev. B 102, 205405, Sec. II).

    :arg
        velocities: np.ndarray
            Velocities [angstrom/ps], shape (num_atoms, 3)
        atom_masses: np.ndarray
            Mass of each atom [g/mol]
    :returns
        temperature: float
            Temperature [K]
    """

    twice_kinetic = MASS_VELOCITY2_TO_EV * np.sum(np.asarray(atom_masses)[:, np.newaxis] * np.square(velocities))

    return twice_kinetic / (3 * len(velocities) * BOLTZMANN)


def layer_average(path, column, atoms_per_layer):

    """
    Average a per-atom quantity over consecutive groups of atoms, for every frame of a dump

    :arg
        path: str
            Dump file with an id column. The ids must run layer by layer
        column: str
            Name of the column to average, for example c_KE [eV]
        atoms_per_layer: int
            Number of atoms in a layer
    :returns
        steps: np.ndarray
            Time step of each frame
        average: np.ndarray
            Layer averages in the unit of the column, shape (num_frames, num_layers)
    """

    steps, average = [], []
    for frame in read_dump(path):
        steps.append(frame['step'])
        values = frame['atoms'][:, frame['columns'].index(column)]
        average.append(values.reshape(-1, atoms_per_layer).mean(axis=1))

    return np.array(steps), np.array(average)
