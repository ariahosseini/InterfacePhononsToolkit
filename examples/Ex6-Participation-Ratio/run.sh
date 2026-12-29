#!/bin/bash
# Participation ratio of the modes of a Si/Ge and a Si/SiC interface, in ./run
# usage: ./run.sh          from the relaxed structures in Datafiles, about 7 minutes on one core
#        ./run.sh relax    build and relax the structures first, about 20 minutes on one core
# LMP is the LAMMPS command, for example LMP="mpirun -np 4 lmp". It needs the MANYBODY and PHONON packages.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
LMP=${LMP:-lmp}

mkdir -p "$here/run"
cd "$here/run"
cp "$here"/{in.relax,in.hessian,Datafiles/data.*-relaxed,../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff} .

while read -r name element anneal; do
    if [ "${1:-}" = relax ]; then
        python "$here/STRUCTURE.py" "$name" "data.$name"
        $LMP -in in.relax -var s "$name" -var element "$element" -var anneal "$anneal" -log "relax.$name" \
            > /dev/null < /dev/null
    fi
    $LMP -in in.hessian -var s "$name" -var element "$element" -log "log.$name" > /dev/null < /dev/null
done << END
ge Ge 0
sic C 20000
END

python "$here/PARTICIPATION.py"
python "$here/PLOT.py" . participation_ratio.png
