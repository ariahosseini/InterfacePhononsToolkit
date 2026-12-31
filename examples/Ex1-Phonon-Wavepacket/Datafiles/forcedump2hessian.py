"""Convert the force dump of in.hessian to the mass weighted hessian [1/s^2]: forcedump2hessian.py <dump> <output>"""

import sys

import numpy as np

from interfacephonons.lammps_io import hessian_from_force_dump

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    np.savetxt(sys.argv[2], hessian_from_force_dump(sys.argv[1]), fmt='%.10e')
