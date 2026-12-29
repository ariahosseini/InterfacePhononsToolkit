"""
Thermal conductivity of silicon films and wires at 300 K, from the closed forms and a first-principles spectrum

    python CONDUCTIVITY.py                                        # a few seconds
    python CONDUCTIVITY.py --specularity 0.5
    python CONDUCTIVITY.py --file kappa-m313131.hdf5 --temperature 300   # another crystal, from phono3py

Datafiles/silicon-300K.csv.gz has one row for each phonon mode: heat capacity [J/(m^3 K)], group velocity [m/s] and mean
lifetime [s]. ../README.md says how it was made. Nothing is fitted here.
"""

import argparse
from pathlib import Path

import numpy as np

from util.confined_conductivity import film_cross_plane, film_in_plane, wire_circular, wire_rectangular
from util.phonon_spectrum import PhononSpectrum, load_phono3py

DATA = Path(__file__).parent / "Datafiles" / "silicon-300K.csv.gz"
SIZES = np.array([10, 20, 50, 100, 200, 500, 1000, 2000, 10000])*1e-9  # [m]


def load_silicon() -> PhononSpectrum:
    """The stored spectrum"""
    return PhononSpectrum(*np.loadtxt(DATA, delimiter=",", unpack=True))


def conductivity(spectrum, sizes, specularity=0.0):
    """Conductivity of the shapes [W/(m K)] for each size [m], as {shape: array}"""
    mfp, kappa = spectrum.mean_free_path, spectrum.kappa
    shapes = {
        "film, along": lambda size: film_in_plane(mfp, size, specularity),
        "film, across": lambda size: film_cross_plane(mfp, size),
        "round wire": lambda size: wire_circular(mfp, size, specularity),
        "square wire": lambda size: wire_rectangular(mfp, size, size)}
    if specularity:
        del shapes["square wire"]  # Diffuse surfaces only
    return {name: np.array([np.sum(kappa*shape(size)) for size in sizes]) for name, shape in shapes.items()}


def main(file=None, temperature=300.0, specularity=0.0, sizes=SIZES):
    """Print the table and return the result of "conductivity" """
    spectrum = load_phono3py(file, temperature) if file else load_silicon()
    result = conductivity(spectrum, sizes, specularity)
    print(f"bulk: {spectrum.kappa.sum():.1f} W/(m K)\nsize [nm]" + "".join(f"{name:>14}" for name in result))
    for i, size in enumerate(sizes):
        print(f"{size*1e9:9.0f}" + "".join(f"{values[i]:14.1f}" for values in result.values()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", help="kappa-m*.hdf5 of phono3py, instead of the stored silicon")
    parser.add_argument("--temperature", type=float, default=300.0, help="[K], only with --file")
    parser.add_argument("--specularity", type=float, default=0.0, help="probability of a mirror reflection")
    main(**vars(parser.parse_args()))
