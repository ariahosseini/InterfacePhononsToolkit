"""Phonons of silicon and germanium with the Tersoff potential of Example 8, from phono3py: step 2 of run.sh"""

from pathlib import Path

import numpy as np

from interfacephonons.phonon_spectrum import load_phono3py

DATA = Path(__file__).resolve().parent / 'Datafiles'
LATTICE = {'Si': 5.432, 'Ge': 5.6567}  # Lattice constants of the potential [angstrom], as in CRYSTALS.py of Example 8


def spectra(temperature=300.0, folder=DATA):
    """Spectra of silicon and germanium, with their natural isotopes. Temperatures are 100 to 600 K in steps of 100"""
    return [load_phono3py(Path(folder) / f'{name.lower()}-tersoff-kappa.hdf5', temperature,
                          cell=a / 2 * (np.ones((3, 3)) - np.eye(3))) for name, a in LATTICE.items()]
