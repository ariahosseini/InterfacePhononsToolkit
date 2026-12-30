#!/bin/bash
# Transmission of every phonon against its angle at Si/Ge and annealed Si/3C-SiC interfaces, in ./run
# usage: ./run.sh [cases]      for example ./run.sh ge-001-cold. JOBS processes run at the same time, 4 by default
# LMP is the LAMMPS command. It needs the MANYBODY and PHONON packages.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
ex8="$here/../Ex8-Interface-Resistance"
export here ex8 LMP=${LMP:-lmp} OMP_NUM_THREADS=1 PYTHONPATH="$here:$ex8${PYTHONPATH:+:$PYTHONPATH}"
CASES=${1:-ge-001-cold sic-001-1 sic-111-1}  # System, direction, and "cold" or the seed of the annealing

mkdir -p "$here/run"
cd "$here/run"
cp "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .

lammps() {  # script, name for the output, variables
    local script=$1 name=$2; shift 2
    $LMP -in "$ex8/$script" "$@" -log "log.$name" > "out.$name" < /dev/null
}
structure() {  # Relax or anneal the box of a case as Example 8 does, and write the force constants of interface 0
    local system direction seed elements="Si(D) Ge" steps=0
    IFS=- read -r system direction seed <<< "$1"
    [[ $system == ge ]] || elements="Si(D) C"
    [[ $seed == cold ]] || steps=100000
    [[ -e dump.$1 ]] || {
        python "$ex8/CRYSTALS.py" "$system" "$direction" "data.$1-start"
        lammps in.relax "$1" -var start "$1-start" -var s "$1" -var elements "$elements" -var hot 1800 \
            -var steps $steps -var seed "${seed/cold/1}" -var plane "couple $([[ $direction == 110 ]] && echo none || echo xy)"
    }
    python "$ex8/INTERFACE.py" "$1" 0 | while read -r name number free; do
        lammps in.hessian "$name" -var s "$name" -var n "$number" -var free "$free" -var elements "$elements"
    done
}
export -f lammps structure

echo $CASES | xargs -n 1 -P "${JOBS:-4}" bash -c 'structure "$@"' _
for case in $CASES; do
    python "$here/MAP.py" "$case" "${JOBS:-4}"
done
