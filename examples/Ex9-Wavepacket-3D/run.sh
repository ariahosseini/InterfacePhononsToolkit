#!/bin/bash
# Packets that are localized in all three directions, in silicon and at a Si/Ge interface, in ./run
# usage: ./run.sh [names]      for example ./run.sh ge-L35. PACKET.py lists the names. All of them take about 40 minutes
#                              on 4 cores, and 3 GB of memory
# LMP is the LAMMPS command, "mpirun -n 4 lmp" by default. It needs the MANYBODY and PHONON packages.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/../Ex8-Interface-Resistance${PYTHONPATH:+:$PYTHONPATH}"
LMP=${LMP:-mpirun -n 4 lmp}
box=ge-001-cold

mkdir -p "$here/run/tables"
cd "$here/run"
cp "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .
lammps() {  # script, name for the output, variables
    local script=$1 name=$2; shift 2
    $LMP -in "$script" "$@" -log "log.$name" > "out.$name" < /dev/null
}

if [[ ! -f hessian.$box-0-region ]]; then  # The relaxed interface and its force constants, as in Example 8
    other="$here/../Ex8-Interface-Resistance"
    python "$other/CRYSTALS.py" ge 001 "data.$box-start"
    LMP=${SERIAL:-lmp} lammps "$other/in.relax" $box -var start $box-start -var s $box -var elements "Si(D) Ge" \
        -var hot 1800 -var steps 0 -var seed 1 -var plane "couple xy"
    python "$other/INTERFACE.py" $box 0 | while read -r name number free; do
        LMP=${SERIAL:-lmp} lammps "$other/in.hessian" "$name" -var s "$name" -var n "$number" -var free "$free" \
            -var elements "Si(D) Ge"
    done
fi

for name in ${1:-bulk-L bulk-T111 ge-L0 ge-L35 ge-T0 ge-T35}; do
    time=$(python "$here/PACKET.py" "$name")
    lammps "$here/in.packet" "$name" -var p "$name" -var time "$time"
    python "$here/PACKET.py" "$name" tables
    rm "frames.$name" "data.$name"  # 200 MB
done
python "$here/PLOT.py" tables .
