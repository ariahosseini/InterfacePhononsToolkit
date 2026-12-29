"""
Write a Si/Ge or Si/SiC structure with interfaces normal to z as a LAMMPS data file

    python STRUCTURE.py ge|sic data.structure

The box is periodic, so it holds two interfaces: one in the middle and one at the ends. in.relax relaxes the lattice
constants below, which are only a start. Silicon comes first in the order of the atom ids.
"""

import argparse

import numpy as np

SI, DIAMOND = 5.432, np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0], [1, 1, 1], [1, 3, 3], [3, 1, 3], [3, 3, 1]])/4

# side: edge of the cross section [angstrom], gap: extra space at each interface [angstrom], masses [g/mol]
# blocks: conventional cells along x and y, cells along z, lattice constant along z [angstrom], atom types of the basis
SYSTEMS = {
    # Strained to a common lattice constant, close to the mean of Si and Ge
    "ge": dict(side=3*5.544, gap=0.0, masses=(28.08, 72.61), blocks=[(3, 12, 5.33, (1, 1)), (3, 12, 5.75, (2, 2))]),
    # 4 cells of Si on 5 cells of 3C-SiC, which fit within 1 %
    "sic": dict(side=4*SI, gap=0.4, masses=(28.08, 12.011), blocks=[(4, 6, SI, (1, 1)), (5, 8, 4.32, (1, 2))])}


def num_silicon(name):

    """
    Number of atoms on the silicon side, which have the ids 1 to this number
    """

    cells, layers, *_ = SYSTEMS[name]["blocks"][0]

    return 8*cells**2*layers


def build(name):

    """
    Atom types, positions [angstrom] and box edges [angstrom]
    """

    system = SYSTEMS[name]
    types, positions, height = [], [], 0.0
    for cells, layers, a_z, kinds in system["blocks"]:
        a = system["side"]/cells
        corner = np.stack(np.meshgrid(range(layers), range(cells), range(cells), indexing="ij"), -1).reshape(-1, 3)
        sites = (corner[:, None, ::-1] + DIAMOND).reshape(-1, 3)*[a, a, a_z]
        positions.append(sites + [0, 0, height])
        types.append(np.tile(np.repeat(kinds, 4), len(corner)))
        height += layers*a_z + system["gap"]

    return np.concatenate(types), np.concatenate(positions), np.array([system["side"], system["side"], height])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=SYSTEMS)
    parser.add_argument("output")
    args = parser.parse_args()

    types, positions, box = build(args.name)
    with open(args.output, "w") as file:
        file.write(f"{args.name} interface [angstrom]\n\n{len(types)} atoms\n2 atom types\n\n")
        for edge, axis in zip(box, "xyz"):
            file.write(f"0 {edge:.8f} {axis}lo {axis}hi\n")
        file.write("\nMasses\n\n" + "".join(f"{i} {m}\n" for i, m in enumerate(SYSTEMS[args.name]["masses"], 1)))
        file.write("\nAtoms  # atomic\n\n")
        for i, (kind, xyz) in enumerate(zip(types, positions), 1):
            file.write("{} {} {:.8f} {:.8f} {:.8f}\n".format(i, kind, *xyz))


if __name__ == "__main__":
    main()
