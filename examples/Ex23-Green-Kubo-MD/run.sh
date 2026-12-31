#!/bin/bash
# Green-Kubo molecular dynamics of silicon with a lattice of pores, to test the ray tracing, in ./run
#
#   ./run.sh test                    everything with tiny cells, to see that it works: a few minutes, the numbers mean nothing
#   ./run.sh small                   the crystal, aligned and staggered pores 27 nm apart, 5 runs of 10 ns each
#   ./run.sh small aligned 3         only the third run of the aligned pores, for a cluster
#   ./run.sh paper                   the same with the pores of the 2024 paper, 54 nm apart
#
# CORES=8 ./run.sh small             processes for each run, default 4
# TOTAL=20000 ./run.sh small         length of each run [ps]
#
# Stop it at any time and start it again: each run goes on from its last complete 500 ps.
# It needs LAMMPS with the MANYBODY and PLUGIN packages and a C++ compiler (pip install lammps mpich works). For your own
# LAMMPS, LMP is the command and LAMMPS_HEADERS its folder src.
set -euo pipefail

size=${1:?"usage: ./run.sh test|small|paper [none|aligned|staggered SEED]"}
here=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1
short=1 part=500 lag=60 runs="1 2 3 4 5"
case $size in
    test) nx=24 ny=6 nz=3 r=2.4 short=0.1 part=10 lag=15 total=${TOTAL:-40} runs="1 2" ;;
    small) nx=50 ny=12 nz=6 r=5 total=${TOTAL:-10000} ;;
    paper) nx=100 ny=24 nz=10 r=10 total=${TOTAL:-10000} ;;
    *) echo "unknown size $size" >&2; exit 1 ;;
esac

mkdir -p "$here/run"
cd "$here/run"
[[ -f Si.sw ]] || cp "$here/../Ex15-Phonon-Spectrum/Si.sw" .

# [1] The heat current, built once for the LAMMPS that runs it, and checked against energy conservation
if [[ ! -f heat_current_sw.so ]]; then
    headers=${LAMMPS_HEADERS:-$(python -c 'import lammps, os; print(os.path.dirname(lammps.__file__))')/include/lammps}
    flags="-shared -fPIC"
    [[ $(uname) == Darwin ]] && flags="$flags -undefined dynamic_lookup"
    # shellcheck disable=SC2086
    mpicxx -O3 -std=c++17 $flags -I"$headers" -o "building.$$.so" "$here/heat_current_sw.cpp"
    mv "building.$$.so" heat_current_sw.so
    ${LMP:-lmp} -in "$here/in.check" -log log.check > /dev/null
    python "$here/CHECK.py" check.dat
fi

# [2] Equilibrium, once, then [3] the current
run_lammps() {  # log file, arguments
    mpirun -n "${CORES:-4}" "${LMP:-lmp}" -log "$@" > /dev/null || { tail -n 5 "$1" >&2; echo "LAMMPS stopped, see run/$1" >&2; exit 1; }
}
simulate() {  # layout, seed
    local name="$size-$1.$2" pore=$r shift=0
    [[ $1 == none ]] && pore=0
    [[ $1 == staggered ]] && shift=$((nx/2))
    if [[ ! -f state.$name ]]; then
        run_lammps "log.equilibrate.$name" -in "$here/in.equilibrate" -var name "$name" -var seed "$2" -var nx $nx -var ny $ny \
            -var nz $nz -var r "$pore" -var shift $shift -var short $short
    fi
    run_lammps "log.current.$name" -in "$here/in.current" -var name "$name" -var part $part -var total "$total"
    echo "$(date '+%F %T') $name done"
}

if [[ $# -ge 3 ]]; then
    simulate "$2" "$3"
else
    for seed in $runs; do
        for layout in ${2:-aligned none staggered}; do simulate "$layout" "$seed"; done
    done
    # [4] Against the ray tracing
    python "$here/COMPARE.py" "$size" --max-time $lag
    python "$here/PLOT.py" "$size"
fi
