"""
Keep only what the toolkit reads of a kappa-m*.hdf5 file from phono3py, in single precision

    python TRIM.py kappa-m313131.hdf5 small.hdf5

This is how Datafiles/sw-silicon-kappa-m313131.hdf5 and src/interfacephonons/data/silicon-kappa-m313131.hdf5 were made.
"""

import sys

import h5py
import numpy as np

NAMES = ("temperature", "frequency", "group_velocity", "heat_capacity", "gamma", "gamma_isotope", "weight", "qpoint", "mesh",
         "kappa", "kappa_unit_conversion")


def main(source, target):
    with h5py.File(source, "r") as old, h5py.File(target, "w") as new:
        for name in NAMES:
            if name not in old:
                continue
            values = old[name][()]
            if np.ndim(values) and values.dtype == float:
                new.create_dataset(name, data=values.astype(np.float32), compression="gzip", compression_opts=9, shuffle=True)
            else:
                new[name] = values


if __name__ == "__main__":
    main(*sys.argv[1:])
