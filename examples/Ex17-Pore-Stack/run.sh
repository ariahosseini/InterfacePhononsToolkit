#!/bin/bash
# Packets between rows of pores in silicon and the heat current autocorrelation of the same crystals, in ./run
# usage: ./run.sh      about an hour on 4 cores and 6 GB of memory
# Needs LAMMPS with the MANYBODY and PHONON packages for the force constants and for one packet to compare with.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
row="$here/../Ex14-Pore-Row"
mkdir -p "$here/run"
cd "$here/run"
cp "$row"/in.* "$here/../Ex8-Interface-Resistance/in.hessian" "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .
force_constants() {  # name, number of atoms
    lmp -in in.hessian -var s "$1" -var n "$2" -var elements "Si(D)" -log "log.hessian.$1" > /dev/null
}

for case in small narrow; do
    python "$row/STRUCTURE.py" row "$case"
    lmp -in in.relax -var s "$case" -log "log.$case" > /dev/null
    python "$row/STRUCTURE.py" copies "$case"
    [[ -f hessian.crystal ]] || force_constants crystal 192
    force_constants "$case-region" "$(awk 'NR == 3 {print $1}' "data.$case-region")"
    python "$row/TABLE.py" "$case"
done
python "$here/STACK.py" write
lmp -in in.packet -var p stack -var time 5 -log log.stack > /dev/null
python "$here/STACK.py" compare
python "$here/STACK.py" packets
python "$here/STACK.py" maps
python "$here/STACK.py" correlation
python "$here/PLOT.py" . pore_stack.png
