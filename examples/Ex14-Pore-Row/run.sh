#!/bin/bash
# Rows of pores in silicon that scatter phonons as waves, in ./run
# usage: ./run.sh [cases]      small, narrow, large. All of them and the packets take about an hour and a half on 4 cores,
#                              and 6 GB of memory
# LMP is the LAMMPS command for the packets, "lmp" by default. It needs the MANYBODY and PHONON packages.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
LMP=${LMP:-lmp}

mkdir -p "$here/run"
cd "$here/run"
cp "$here"/in.* "$here/../Ex8-Interface-Resistance/in.hessian" "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .
force_constants() {  # name, number of atoms
    lmp -in in.hessian -var s "$1" -var n "$2" -var elements "Si(D)" -log "log.hessian.$1" > /dev/null
}

[[ $# -gt 0 ]] || set -- small narrow large
for case in "$@"; do
    python "$here/STRUCTURE.py" row "$case"
    lmp -in in.relax -var s "$case" -log "log.$case" > /dev/null
    python "$here/STRUCTURE.py" copies "$case"
    [[ -f hessian.crystal ]] || force_constants crystal 192
    force_constants "$case-region" "$(awk 'NR == 3 {print $1}' "data.$case-region")"
    python "$here/TABLE.py" "$case"
    python "$here/CONDUCTIVITY.py" "$case"
done
[[ -f hessian.small-region && -f hessian.narrow-region ]] || exit 0
for packet in L Tx Ty L-row T-row T-pore L-narrow; do
    python "$here/PACKET.py" write "$packet"
    $LMP -in in.packet -var p "$packet" -log "log.packet.$packet" > /dev/null < /dev/null
    python "$here/PACKET.py" analyse "$packet"
done
[[ -f conductivity.large.csv ]] && python "$here/PLOT.py" . pore_row.png
