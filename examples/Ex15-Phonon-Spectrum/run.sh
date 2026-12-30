#!/bin/bash
# From an interatomic potential to the heat between pores: LAMMPS, phono3py and the ray tracing, in ./run
# usage: ./run.sh [mesh]      31 wave vectors along each axis take about 20 minutes on 4 cores, 11 about a minute
# It needs LAMMPS with the MANYBODY package, and Python 3.11 or later: pip install lammps mpich phono3py
# For another crystal, change in.relax, in.force and the potential.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
mesh=${1:-31}
mkdir -p "$here/run"
cd "$here/run"
rm -f supercell* forces.* FORCES_FC3 fc2.hdf5 fc3.hdf5 phono3py*.yaml
cp "$here"/in.* "$here"/Si.sw .

# [1] The relaxed crystal, and supercells in which one or two atoms are displaced
lmp -in in.relax > /dev/null
phono3py-init --lammps -c unitcell.lammps -d --dim 2 2 2 > supercells.log

# [2] The forces in each of them
for cell in supercell-*; do
    lmp -in in.force -var s "$cell" -log none > /dev/null
done
phono3py-init --cf3 forces.supercell-* > forces.log

# [3] Force constants, frequencies, group velocities and lifetimes
phono3py --mesh "$mesh" "$mesh" "$mesh" --br --isotope --ts 300 > phono3py.log

# [4] The ray tracing, as in molecular dynamics: every mode has the heat capacity k_B, and all atoms the same mass
python "$here/SPECTRUM.py" --file "kappa-m$mesh$mesh$mesh.hdf5" --classical --no-isotopes
