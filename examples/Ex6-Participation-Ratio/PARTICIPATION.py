"""
Participation ratio of the modes of the Si/Ge and Si/SiC structures, from the output of in.hessian

    python PARTICIPATION.py     # in the folder with dump.* and hessian.*.bin

Writes two tables for each structure, which PLOT.py draws. Copies are in Datafiles.
    modes.*.csv.gz  one row for each mode: frequency [THz], participation ratio, share of the energy near an interface
    local.*.csv.gz  local participation ratio of layers over its value for uniform motion, mean over frequency bins. The
                    first row has the lower edges of the bins [THz], the first column the centers of the layers
                    [angstrom], with the interface at 0. A bin without modes has nan
"""

import numpy as np
from STRUCTURE import SYSTEMS, num_silicon

from interfacephonons.lammps_io import read_dump
from interfacephonons.participation_ratio import (
    atomic_participation_ratio,
    atomic_share,
    local_sum,
    normal_modes,
    participation_ratio,
)

THZ = 2e12*np.pi  # [rad/s]
NEAR = 5.5  # Atoms closer to an interface than this belong to it [angstrom], one conventional cell of Si on each side
NAMES = dict(ge="Si/Ge", sic="Si/SiC")
TOP = dict(ge=17, sic=35)  # Largest frequency of the maps [THz]
BIN = 0.2  # Width of the frequency bins of the maps [THz]
# Distances over which the Tersoff file switches a bond off, R - D to R + D [angstrom], Si/SiC only
SWITCH = {(1, 1): (2.7, 3.0), (2, 2): (1.8, 2.1), (1, 2): (2.2046, 2.51)}


def load(name):

    """
    Atom types, positions [angstrom] with the first interface at z = 0, box edges [angstrom], and the hessian [1/s^2]
    """

    frame = next(read_dump(f"dump.{name}"))
    types, positions = frame["atoms"][:, 1].astype(int), frame["atoms"][:, 2:5]
    box = frame["bounds"][:, 1] - frame["bounds"][:, 0]
    silicon = num_silicon(name)
    positions[:, 2] -= (positions[:silicon, 2].max() + positions[silicon:, 2].min())/2
    size = 3*len(types)

    return types, positions, box, -1e24*np.fromfile(f"hessian.{name}.bin").reshape(size, size)


def on_switched_bonds(types, positions, box):

    """
    True for atoms with a neighbor at a distance where the Tersoff cutoff function falls from 1 to 0
    """

    delta = positions[:, None] - positions[None]
    distance = np.linalg.norm(delta - box*np.round(delta/box), axis=2)
    pair = np.sort(np.stack(np.broadcast_arrays(types[:, None], types[None]), -1), axis=2)
    switched = np.zeros(distance.shape, dtype=bool)
    for kinds, (low, high) in SWITCH.items():
        switched |= (pair == kinds).all(axis=2) & (distance > low) & (distance < high)

    return switched.any(axis=1)


def main():
    for name, label in NAMES.items():
        types, positions, box, hessian = load(name)
        frequency, vectors = normal_modes(hessian)
        thz = frequency/THZ
        masses = np.array(SYSTEMS[name]["masses"])[types - 1]
        displacement = atomic_share(frequency, vectors, masses)
        energy = atomic_share(frequency, vectors)
        total = participation_ratio(displacement)

        z = positions[:, 2]
        layers = int(box[2]/2.7)
        edges = np.linspace(z.min() - 1e-6, z.max() + 1e-6, layers + 1)
        layer = np.digitize(z, edges) - 1
        local = local_sum(atomic_participation_ratio(displacement), layer, layers)
        local *= len(z)/np.bincount(layer, minlength=layers)[:, None]
        bins = BIN*np.arange(round(TOP[name]/BIN))
        column = np.digitize(thz, bins) - 1
        column[thz >= TOP[name]] = -1
        table = np.full((layers + 1, len(bins) + 1), np.nan)
        table[0, 1:], table[1:, 0] = bins, (edges[1:] + edges[:-1])/2
        for i in np.unique(column[column >= 0]):
            table[1:, i + 1] = local[:, column == i].mean(axis=1)
        np.savetxt(f"local.{name}.csv.gz", table, fmt="%.5g", delimiter=",")

        distance = np.abs(z[:, None] - [0, z[z > 0].max() + 0.7, z[z < 0].min() - 0.7]).min(axis=1)
        near = distance < NEAR
        share = energy[near].sum(axis=0)
        np.savetxt(f"modes.{name}.csv.gz", np.column_stack([thz, total, share]), fmt="%.5f", delimiter=",",
                   header="frequency_THz,participation_ratio,interface_energy_share", comments="")

        print(f"{label}: {len(types)} atoms, box {box.round(3)} angstrom, lowest {thz[0]:.1e} THz, "
              f"highest {thz[-1]:.2f} THz")
        print(f"  {near.mean():.3f} of the atoms are near an interface; {np.sum(share > 0.5)} of {len(thz)} modes have "
              f"more than half of their energy there")
        for i in np.argsort(-share)[:8]:
            print(f"    {thz[i]:.3f} THz: energy at the interfaces {share[i]:.4f}, PR {total[i]:.4f}")
        if name == "sic":
            switched = on_switched_bonds(types, positions, box)
            print(f"  {switched.sum()} atoms have a neighbor within the cutoff range")
            for low, high in ((0, 20), (20, 30), (30, 40), (40, 100)):
                chosen = (thz >= low) & (thz < high)
                print(f"    {chosen.sum()} modes from {low} to {high} THz: mean energy on them "
                      f"{energy[switched][:, chosen].sum(axis=0).mean():.3f}")


if __name__ == "__main__":
    main()
