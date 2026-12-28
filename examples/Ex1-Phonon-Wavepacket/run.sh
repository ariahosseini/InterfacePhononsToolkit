#!/bin/bash
# Run Example 1 from the hessian to the kinetic energy map, in ./run
# usage: ./run.sh [cells]    cells x cells is the cross section, 1 to 10 (default 10, 160000 atoms)
# LMP is the LAMMPS command, for example LMP="mpirun -np 8 lmp". It needs the MANYBODY package.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
cells=${1:-10}
LMP=${LMP:-lmp}

mkdir -p "$here/run"
cd "$here/run"
cp "$here"/Datafiles/{in.*,data.Si,SiCGe.tersoff,forcedump2hessian.py} .

# Hessian of Si. WAVEPACKET.py reads the copies in Datafiles, so this only checks that they can be made again
$LMP -in in.Si-hessian > hessian.out

python "$here/STRUCTURE.py" "$cells"
$LMP -in in.relax > relax.out
python "$here/WAVEPACKET.py" data.relaxed data.wp
$LMP -in in.Si > md.out
python "$here/KINETIC_ENERGY.py" pad.d kinetic_energy.png
