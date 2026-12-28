"""
Example of building a phonon wavepacket in Si from a mass weighted hessian matrix

Running this file builds the wavepacket in the 160000-atom structure and needs about 8 GB of memory.
Lengths are in angstrom, wave vectors in 1/angstrom and frequencies are angular [rad/s].
"""

from pathlib import Path

from util.dynam import (
    acoustic_phonon,
    atoms_position,
    dynamical_matrix,
    gaussian_distribution,
    single_wave,
    vibrational_density_state,
    wavepacket,
)

DATA = Path(__file__).parent / 'Datafiles'
HESSIAN = DATA / 'Si-hessian-mass-weighted-hessian.d'
HESSIAN_POSITIONS = DATA / 'data.Si-unwrapped'  # Structure of the hessian, 3 x 3 x 3 cells
WAVE_POSITIONS = DATA / 'data.unwrapped'  # Structure that carries the wave, 10 x 10 x 800 cells


def main(replication=(10, 10, 800), num_qpoints=1000, idx_ko=80):

    crystal = dict(num_atoms_unit_cell=2, central_unit_cell=int(3 * 3 * 3 / 2), lattice_parameter=5.4320,
                   BZ_path=[0, 0, 1], num_qpoints=num_qpoints)
    num_wave_atoms = 2 * replication[0] * replication[1] * replication[2]

    # Compute hessian matrix, frequency, phonon density of state for given frequency range,
    # frequency range for the density of state
    hessian_matrix, frq, density_state, omg = vibrational_density_state(path_to_mass_weighted_hessian=HESSIAN,
                                                                        eps_o=3e12, nq=2e4)

    # Read position of atoms from LAMMPS dump file
    position_of_atoms, lattice_points, lattice_points_vectors = atoms_position(
        path_to_atoms_positions=HESSIAN_POSITIONS, num_atoms=3 * 3 * 3 * 2, num_atoms_unit_cell=2,
        reference_unit_cell=int(3 * 3 * 3 / 2), skip_lines=9)

    # Compute dynamical matrix, eigenvectors phonon dispersion and lattice vectors
    eig_vector, frequency, points = dynamical_matrix(
        path_to_mass_weighted_hessian=HESSIAN, path_to_atoms_positions=HESSIAN_POSITIONS, num_atoms=3 * 3 * 3 * 2,
        skip_lines=9, **crystal)

    # Compute dynamical matrix, eigenvectors phonon dispersion and lattice vectors for acoustic modes
    # Optical modes are neglected
    # Degeneracy is handled by projecting eigenvectors along Cartesian x, y directions
    acoustic_frequency, acoustic_eigenvector, kpoints = acoustic_phonon(
        path_to_mass_weighted_hessian=HESSIAN, path_to_atoms_positions=HESSIAN_POSITIONS, num_atoms=3 * 3 * 3 * 2,
        skip_lines=9, **crystal)

    # Generate a Gaussian distribution
    gaussian, points_norm = gaussian_distribution(amplitude=0.0005, sigma=0.005, wave_number_idx=int(0.3 * num_qpoints),
                                                  num_qpoints=num_qpoints, lattice_parameter=5.4320,
                                                  BZ_path=[0, 0, 1])

    wave_settings = dict(path_to_mass_weighted_hessian=HESSIAN,
                         path_to_atoms_positions=[HESSIAN_POSITIONS, WAVE_POSITIONS],
                         num_atoms=[3 * 3 * 3 * 2, num_wave_atoms], frq_mode=2, idx_ko=idx_ko, amplitude=0.0005,
                         sigma=0.005, replication=list(replication), origin_unit_cell=0, skip_lines=[9, 9], **crystal)

    # Model a single wave
    wave = single_wave(**wave_settings)

    # Model a wavepacket
    packet = wavepacket(**wave_settings)

    print('Highest frequency [rad/s] =', frequency.max())
    print('Largest displacement of the single wave [angstrom] =', abs(wave['wave']).max())
    print('Largest displacement of the wavepacket [angstrom] =', abs(packet['wavepacket'].real).max())

    return wave, packet


if __name__ == '__main__':
    main()
