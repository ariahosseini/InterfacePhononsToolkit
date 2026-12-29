#!/bin/bash
# Transmission and thermal resistance of Si/Ge and Si/3C-SiC interfaces along [001], [110] and [111], in ./run
# usage: ./run.sh [systems] [directions]      for example ./run.sh ge 001, a few minutes. Everything takes about a day on
#                                             one core. JOBS cases run at the same time, 4 by default
# LMP is the LAMMPS command. It needs the MANYBODY and PHONON packages, and uses OPENMP styles if "-sf omp" is in it.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
export here LMP=${LMP:-lmp} OMP_NUM_THREADS=1 PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
JOBS=${JOBS:-4}
SYSTEMS=${1:-ge sic}
DIRECTIONS=${2:-001 110 111}
SAMPLES="1 2 3"  # Annealed Si/SiC samples. The random velocities of the start are different

mkdir -p "$here/run"
cd "$here/run"
cp "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .

elements() { [[ $1 == ge* ]] && echo "Si(D) Ge" || echo "Si(D) C"; }
lammps() {  # script, name for the output, variables
    local script=$1 name=$2; shift 2
    $LMP -in "$here/$script" "$@" -log "log.$name" > "out.$name" < /dev/null
}
sample() {  # Relax or anneal one box and compute its transmission: system-direction, sample
    local plane="couple xy" steps=0 which
    [[ $1 == *110 ]] && plane="couple none"
    [[ $2 == cold ]] || steps=100000
    python "$here/CRYSTALS.py" "${1%-*}" "${1#*-}" "data.$1-$2-start"
    lammps in.relax "$1-$2" -var start "$1-$2-start" -var s "$1-$2" -var elements "$(elements "$1")" \
        -var hot 1800 -var steps $steps -var seed "${2/cold/1}" -var plane "$plane"
    for which in 0 1; do
        [[ $1 == ge* && $which == 1 ]] && continue
        python "$here/INTERFACE.py" "$1-$2" $which | while read -r name number free; do
            lammps in.hessian "$name" -var s "$name" -var n "$number" -var free "$free" -var elements "$(elements "$1")"
        done
        python "$here/GREEN.py" "$1-$2" $which
    done
}
long() {  # Lengthen one box and write its packets to jobs.<case>: case, thickness of both crystals
    python "$here/LENGTHEN.py" "$@"
    lammps in.long "$1-long" -var s "$1" -var elements "$(elements "$1")"
    python "$here/PACKETS.py" "$1" > "jobs.$1"
}
rest() {  # Propagate the same structure without a packet, for Si/SiC, where small forces are left: case, ...
    [[ $1 == sic* ]] || return 0
    sort -k 2n "jobs.$1" > "rest.jobs.$1"
    lammps in.rest "$1-rest" -var s "$1" -var dt 0.0005 -var elements "$(elements "$1")" \
        -var packets $(cut -d ' ' -f 1 "rest.jobs.$1") -var times $(cut -d ' ' -f 2 "rest.jobs.$1")
}
packet() {  # Propagate one packet and analyse it: name, time
    local step=0.001 rest=${1%-*}
    [[ $1 == sic* ]] && step=0.0005  # With 1 fs, the stiff bonds at the Si/SiC interface make energy
    lammps in.packet "$1" -var p "$1" -var time "$2" -var dt $step -var elements "$(elements "$1")"
    python "$here/SPECTRA.py" "${rest%-*}" "${rest##*-}" "${1##*-}"
}
export -f elements lammps sample long rest packet

for system in $SYSTEMS; do for direction in $DIRECTIONS; do
    echo "$system-$direction cold"
    if [[ $system == sic ]]; then for n in $SAMPLES; do echo "$system-$direction $n"; done; fi
done; done | xargs -P "$JOBS" -L 1 bash -c 'sample "$@"' _

for system in $SYSTEMS; do for direction in $DIRECTIONS; do
    [[ $system == ge ]] && echo "ge-$direction-cold 1600 1600" || echo "sic-$direction-1 700 1000"
done; done | tee long.jobs | xargs -P "$JOBS" -L 1 bash -c 'long "$@"' _
xargs -P "$JOBS" -L 1 bash -c 'rest "$@"' _ < long.jobs
while read -r case _; do cat "jobs.$case"; done < long.jobs | xargs -P "$JOBS" -L 1 bash -c 'packet "$@"' _

python "$here/COLLECT.py" . tables
python "$here/PLOT.py" tables .
