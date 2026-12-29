#!/bin/bash
# Participation ratio of the modes of a Si/Ge and a Si/SiC interface, in ./run
# LMP is the LAMMPS command, for example LMP="mpirun -np 4 lmp". It needs the MANYBODY and PHONON packages.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
LMP=${LMP:-lmp}

mkdir -p "$here/run"
cd "$here/run"
cp "$here"/{in.relax,../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff} .

python "$here/STRUCTURE.py" ge data.ge
$LMP -in in.relax -var s ge -var element Ge -var anneal 0 -log log.ge > /dev/null
python "$here/STRUCTURE.py" sic data.sic
$LMP -in in.relax -var s sic -var element C -var anneal 20000 -log log.sic > /dev/null

python "$here/PARTICIPATION.py" participation_ratio.png
