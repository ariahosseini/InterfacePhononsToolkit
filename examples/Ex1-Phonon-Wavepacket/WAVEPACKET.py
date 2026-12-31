"""
Build a longitudinal phonon wavepacket in the Si half of a Si/Ge structure and write it as a LAMMPS data file

usage: WAVEPACKET.py [structure] [output]

"structure" is a LAMMPS dump with the columns id type xu yu zu: the relaxed structure from in.relax or, by default,
Datafiles/data.unwrapped. "output" is the data file that in.Si reads, by default data.wp.
Lengths are in angstrom, wave vectors in 1/angstrom, frequencies are angular [rad/s] and velocities in angstrom/ps.
"""

import sys
from pathlib import Path

import numpy as np

from interfacephonons.dynam import wavepacket
from interfacephonons.lammps_io import box_from_bounds, kinetic_temperature, read_dump, write_data

DATA = Path(__file__).parent / 'Datafiles'
MASSES = np.array([28.08, 72.61])  # Si and Ge [g/mol]
LAYERS = 800  # Unit cells along z. The interface is in the middle


def main(structure=DATA / 'data.unwrapped', output='data.wp', q_center=0.093, sigma=0.005, frq_mode=2, temperature=5,
         origin_layer=200):

    """
    q_center and sigma [1/angstrom] are the center and the width of the packet in reciprocal space. frq_mode is 0 or 1
    for the transverse modes along x and y and 2 for the longitudinal mode. The amplitude is set such that the packet
    raises the temperature of the crystal by "temperature" [K], about 5 K in Phys. Rev. B 102, 205405, Sec. II.
    origin_layer is the layer of unit cells, 0 to 799, at which the packet starts. It travels towards +z.
    """

    frame = next(read_dump(structure))
    limits, tilt = box_from_bounds(frame['bounds'])
    num_atoms = len(frame['atoms'])
    side = round(np.sqrt(num_atoms / (2 * LAYERS)))
    box_length = limits[2, 1] - limits[2, 0]

    packet = wavepacket(path_to_mass_weighted_hessian=DATA / 'Si-hessian-mass-weighted-hessian.d',
                        path_to_atoms_positions=[DATA / 'data.Si-unwrapped', structure], num_atoms=[54, num_atoms],
                        num_atoms_unit_cell=2, central_unit_cell=14, lattice_parameter=5.432, frq_mode=frq_mode,
                        idx_ko=round(q_center * box_length / (2 * np.pi)), amplitude=5e-4, sigma=sigma,
                        replication=[side, side, LAYERS], origin_unit_cell=origin_layer * side ** 2 + 1,
                        skip_lines=[9, 9], box_length=box_length)

    types = packet['atom_position'][:, 1].astype(int)
    velocities = packet['velocity'].T
    scale = np.sqrt(temperature / kinetic_temperature(velocities, MASSES[types - 1]))
    displacements = scale * packet['wavepacket'].T
    velocities = scale * velocities

    write_data(output, limits, tilt, types, packet['atom_position'][:, 2:] + displacements, velocities, MASSES)

    center = round(q_center * box_length / (2 * np.pi))
    print('Center of the packet, q_o [1/angstrom] =', packet['qpoints'][2, center])
    print('Frequency at q_o [THz] =', packet['frequency'][frq_mode, center] / (2e12 * np.pi))
    print('Amplitude A_o =', scale * 5e-4)
    print('Largest displacement [angstrom] =', abs(displacements).max())
    print('Largest velocity [angstrom/ps] =', abs(velocities).max())

    return displacements, velocities


if __name__ == '__main__':
    main(*sys.argv[1:])
