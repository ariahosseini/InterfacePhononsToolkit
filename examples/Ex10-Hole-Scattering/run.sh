#!/bin/bash
# Packets that are localized in all three directions at cylindrical holes in 3C-SiC, in ./run
# usage: ./run.sh [cases]      for example ./run.sh large2-L. SCATTER.py explains the names. All of them take about 2
#                              hours on 4 cores, 2 GB of memory and 300 MB of disk
# LMP is the LAMMPS command, "mpirun -n 4 lmp" by default. It needs the MANYBODY and PHONON packages.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
LMP=${LMP:-mpirun -n 4 lmp}

mkdir -p "$here/run/tables"
cd "$here/run"
cp "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .
lammps() {  # script, name for the output, variables
    local script=$1 name=$2; shift 2
    $LMP -in "$script" "$@" -log "log.$name" > "out.$name" < /dev/null
}

if [[ ! -f hessian.crystal ]]; then
    python "$here/SCATTER.py" crystal
    LMP=${SERIAL:-lmp} lammps "$here/../Ex8-Interface-Resistance/in.hessian" crystal -var s crystal -var n 512 \
        -var elements "Si(D) C"
fi

[[ $# -gt 0 ]] || set -- {none,small,large,small2,large2}-{L,T} {none,small2,large2}-L-gap
for case in "$@"; do
    structure=${case%%-*}
    for slab in "${structure%2}" "$structure"; do  # Two holes start from the relaxed single one
        if [[ $slab != none && ! -f dump.$slab ]]; then
            python "$here/SCATTER.py" holes "$slab"
            lammps "$here/in.relax" "$slab" -var s "$slab"
        fi
    done
    read -ra settings <<< "$(python "$here/SCATTER.py" packet "$case")"
    lammps "$here/in.packet" "$case" -var p "$case" "${settings[@]}"
    python "$here/SCATTER.py" analyse "$case" tables
    rm "frames.$case" "data.$case"  # 300 MB
done
if [[ $(ls tables/*-time.csv | wc -l) == 13 ]]; then  # The figures need all cases
    python "$here/PLOT.py" tables .
fi
