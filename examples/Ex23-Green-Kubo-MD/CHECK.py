"""
Is the heat current the time derivative of sum_i e_i x_i, as energy conservation asks for? For check.dat of in.check

    python CHECK.py run/check.dat
"""

import sys

import numpy as np

STEP = 0.00025  # [ps], of in.check


def errors(table, step=STEP):

    """
    Root mean square difference between each current and the derivative of the energy moment, over that of the derivative

    :arg
        table: np.ndarray
            Columns of check.dat, shape (n, 7)
    :returns
        errors: {name of the current: value along x and y [unit-less]}
    """

    derivative = (table[2:, 1:3] - table[:-2, 1:3])/(2*step)
    size = np.sqrt(np.mean(derivative**2, axis=0))
    return {name: np.sqrt(np.mean((table[1:-1, columns] - derivative)**2, axis=0))/size
            for name, columns in (("heat/current/sw", [3, 4]), ("heat/flux", [5, 6]))}


if __name__ == "__main__":
    for name, (x, y) in errors(np.loadtxt(sys.argv[1])).items():
        print(f"{name:16} differs from the derivative by {100*x:.1f} % along x and {100*y:.1f} % along y")
